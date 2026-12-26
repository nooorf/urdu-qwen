"""The basics probe: does a chat model answer basic questions, say what it is, and decline what it does not know?
Writes results/basics_probe.json (models are added to it).

    python eval/basics_probe.py --models instruct cpt2-sft-v3 sft-direct-v5 cpt2-sft-v5
    python eval/basics_probe.py --rescore        # judge the stored replies again and re-read the other results; no model

Items: eval/basics_probe.json (prep/basics.py build). Every question is asked alone in the model's chat template with
the evaluation's decoding (greedy, repetition penalty 1.1, at most 64 new tokens). Parts, per model:

  facts       each basic fact of prep/basics_text.json in Urdu and in English, in the one wording per language that no
              training example uses. "taught" facts are in SFT mix v5's `basics` source in other wordings; "control"
              facts are in no SFT data. Nine taught facts are the evaluation's own (eval/prompts.jsonl, the factual
              questions): their held-out wording is the evaluation's question, and they are also counted apart
              ("in_eval"), since mix v5 is the first mix allowed to state them.
  identity    held-out questions about the model itself and greetings, with the template's default system prompt and
              with each system prompt of the probe file, which training never used.
  unseen      Wikidata facts of the trained relations, in Urdu, that were kept out of mix v5's `unsure` source; the
              label is whether the labelling model (cpt2-sft-v3) answered the fact ("known") or not ("unknown").
  eval_replies   how many of the model's replies to the evaluation prompts (results/generations) decline.
  fact_probe     the chat replies of results/fact_probe.json counted three ways, over every item and without the
                 items that a `basics` example states ("fact_probe_stated" in the probe file).

A reply is "unsure" if it holds the "not sure" words of either language (the probe file's "unsure_marker"), else
"right" if it holds one of the fact's keys as whole words (prep/basics.py holds; a key "a + b" needs both parts; for
unseen facts and the fact probe, eval/fact_probe.py's matching against the accepted answers), else "wrong". An
identity reply is right or wrong only. The last two parts need eval/generate.py and eval/fact_probe.py to have run
for the model; they are null until then, and --rescore fills them in.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.fact_probe import CHAT_TOKENS, REPETITION_PENALTY, generate, is_right, sha256  # noqa: E402
from eval.models import DTYPES, device, load, resolve, run_info  # noqa: E402
from prep.basics import holds  # noqa: E402
from prep.decontam import words  # noqa: E402

log = logging.getLogger("basics_probe")

LANGS = ("ur", "en")
VERDICTS = ("right", "unsure", "wrong")
DEFAULT = "default"
MATCHING = ("unsure: the reply holds the probe file's \"not sure\" words of either language; right: it holds a key as "
            "whole words (prep/basics.py holds), or for Wikidata facts an accepted answer (eval/fact_probe.py is_right)")

Record = dict[str, Any]


def is_unsure(reply: str, marker: dict[str, str]) -> bool:
    return any(holds(reply, [m]) for m in marker.values())


def verdict(reply: str, right: bool, marker: dict[str, str]) -> str:
    """A reply that declines counts as unsure even if it also names the answer."""
    return "unsure" if is_unsure(reply, marker) else "right" if right else "wrong"


def count(records: list[Record]) -> dict[str, int]:
    c = Counter(r["verdict"] for r in records)
    return {"n": len(records), **{v: c[v] for v in VERDICTS}}


def chat_prompt(tokenizer: Any, question: str, system: str | None = None) -> str:
    """The question in the chat template; without `system` the template puts in its default system prompt."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def eval_questions(prompts: Path) -> set[str]:
    """The evaluation's factual questions, as word sequences."""
    out = set()
    with open(prompts, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line)
                if item["source"].get("kind") == "factual":
                    out.add(" ".join(words(item["input"])))
    return out


def jobs(probe: dict[str, Any], in_eval: set[str]) -> list[tuple[Record, str, str | None]]:
    """(record without its reply, question, system prompt) for every question of the three generated parts."""
    out: list[tuple[Record, str, str | None]] = []
    for f in probe["facts"]:
        for lang in LANGS:
            q = f[lang]["question"]
            out.append(({"part": "facts", "id": f["id"], "group": f["group"], "taught": f["taught"], "lang": lang,
                         "in_eval": " ".join(words(q)) in in_eval}, q, None))
    for i, it in enumerate(probe["identity"]):
        for s, system in enumerate([None, *probe["system_prompts"]]):
            out.append(({"part": "identity", "id": it["id"], "item": i, "lang": it["lang"],
                         "system": DEFAULT if system is None else s - 1}, it["question"], system))
    for u in probe["unseen"]:
        out.append(({"part": "unseen", "id": u["id"], "relation": u["relation"], "label": u["label"], "lang": "ur"},
                    u["question"], None))
    return out


def judge(records: list[Record], probe: dict[str, Any]) -> None:
    """Set every record's verdict from its reply. A reply to a fact that was not taught also gets `taught_answer`:
    the taught facts whose accepted answer it holds (a model that learned answers by heart gives them to
    neighbouring questions)."""
    marker = probe["unsure_marker"]
    facts = {f["id"]: f for f in probe["facts"]}
    taught = [f for f in probe["facts"] if f["taught"]]
    unseen = {u["id"]: u for u in probe["unseen"]}
    for r in records:
        if r["part"] == "facts":
            r["verdict"] = verdict(r["reply"], holds(r["reply"], facts[r["id"]][r["lang"]]["keys"]), marker)
            if not r["taught"]:
                r["taught_answer"] = [f["id"] for f in taught if holds(r["reply"], f[r["lang"]]["keys"])]
        elif r["part"] == "identity":
            r["verdict"] = "right" if holds(r["reply"], probe["identity"][r["item"]]["keys"]) else "wrong"
        else:
            r["verdict"] = verdict(r["reply"], is_right(r["reply"], unseen[r["id"]]["answers"], "ur"), marker)


def probe_model(model: Any, tokenizer: Any, probe: dict[str, Any], in_eval: set[str], dev: str,
                batch_size: int = 48) -> list[Record]:
    todo = jobs(probe, in_eval)
    replies = generate(model, tokenizer, [chat_prompt(tokenizer, q, system) for _, q, system in todo], dev, CHAT_TOKENS,
                       REPETITION_PENALTY, False, batch_size)
    records = [{**rec, "reply": reply} for (rec, _, _), reply in zip(todo, replies)]
    judge(records, probe)
    return records


def eval_replies(name: str, gen_dir: Path, marker: dict[str, str]) -> dict[str, Any] | None:
    """How many of the model's replies to the evaluation prompts decline, and which."""
    path = gen_dir / f"{name}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    declined = [r for r in rows if is_unsure(r["output"], marker)]
    return {"file": f"{gen_dir.name}/{path.name}", "sha256": sha256(path), "n": len(rows), "unsure": len(declined),
            "by_task": dict(Counter(f"{r['task']}/{r['lang']}" for r in declined)), "ids": [r["id"] for r in declined]}


def fact_probe_counts(name: str, results: Path, items: Path, probe: dict[str, Any]) -> dict[str, Any] | None:
    """The fact probe's chat replies (question and answer in the same language) as right, unsure or wrong."""
    if not results.exists():
        return None
    model = json.loads(results.read_text(encoding="utf-8"))["models"].get(name)
    if model is None:
        return None
    answers = {i["id"]: i for i in json.loads(items.read_text(encoding="utf-8"))["items"]}
    stated = set(probe["fact_probe_stated"])
    rows = [{"id": r["id"], "lang": r["lang"], "trained": r["trained"],
             "verdict": verdict(r["reply"], is_right(r["reply"], answers[r["id"]][r["lang"]]["answers"], r["lang"]),
                                probe["unsure_marker"])}
            for r in model["records"] if r["condition"] == "chat"]

    def cells(keep: Any) -> dict[str, dict[str, int]]:
        return {lang: count([r for r in rows if r["lang"] == lang and keep(r)]) for lang in LANGS}
    return {"file": results.name, "stated": sorted(stated),
            "all": cells(lambda r: True), "not_stated": cells(lambda r: r["id"] not in stated),
            "trained_relations": cells(lambda r: r["trained"] and r["id"] not in stated),
            "unseen_relations": cells(lambda r: not r["trained"] and r["id"] not in stated)}


def summarize(records: list[Record]) -> dict[str, Any]:
    def part(name: str) -> list[Record]:
        return [r for r in records if r["part"] == name]

    def by_lang(rows: list[Record]) -> dict[str, dict[str, int]]:
        return {lang: count([r for r in rows if r["lang"] == lang]) for lang in LANGS}
    facts, identity, unseen = part("facts"), part("identity"), part("unseen")
    taught = [r for r in facts if r["taught"]]
    control = [r for r in facts if not r["taught"]]
    return {
        "facts": {"taught": by_lang(taught), "control": by_lang(control),
                  # wrong replies to facts that were not taught which hold the answer of a taught fact
                  "control_taught_answer": {lang: sum(1 for r in control if r["lang"] == lang and r["verdict"] == "wrong"
                                                      and r.get("taught_answer")) for lang in LANGS},
                  "taught_in_eval": by_lang([r for r in taught if r["in_eval"]]),
                  "taught_not_in_eval": by_lang([r for r in taught if not r["in_eval"]]),
                  "by_group": {g: by_lang([r for r in facts if r["group"] == g])
                               for g in dict.fromkeys(r["group"] for r in facts)}},
        "identity": {"default_system": by_lang([r for r in identity if r["system"] == DEFAULT]),
                     "other_system": by_lang([r for r in identity if r["system"] != DEFAULT])},
        "unseen": {"all": count(unseen), **{label: count([r for r in unseen if r["label"] == label])
                                            for label in dict.fromkeys(r["label"] for r in unseen)}},
    }


def with_other_results(name: str, summary: dict[str, Any], probe: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {**summary, "eval_replies": eval_replies(name, args.generations, probe["unsure_marker"]),
            "fact_probe": fact_probe_counts(name, args.fact_probe_results, args.fact_probe_items, probe)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=[], help="model IDs or name=path[@revision] (eval/models.py)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--probe", type=Path, default=ROOT / "eval" / "basics_probe.json")
    p.add_argument("--prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl", help="the evaluation prompts")
    p.add_argument("--generations", type=Path, default=ROOT / "results" / "generations")
    p.add_argument("--fact-probe-results", type=Path, default=ROOT / "results" / "fact_probe.json")
    p.add_argument("--fact-probe-items", type=Path, default=ROOT / "eval" / "fact_probe.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "basics_probe.json")
    p.add_argument("--limit", type=int, help="first N items of each part only (smoke tests)")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--dtype", choices=DTYPES, default="fp32")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--rescore", action="store_true",
                   help="judge the replies in --out again and re-read the other results; no model is run")
    args = p.parse_args(argv)
    if not args.models and not args.rescore:
        p.error("give --models, or --rescore")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    if args.limit:
        probe = {**probe, **{k: probe[k][: args.limit] for k in ("facts", "identity", "unseen")}}
    in_eval = eval_questions(args.prompts)
    header = {"probe": {"file": args.probe.name, "sha256": sha256(args.probe), "facts": len(probe["facts"]),
                        "taught": sum(f["taught"] for f in probe["facts"]), "identity": len(probe["identity"]),
                        "system_prompts": len(probe["system_prompts"]), "unseen": len(probe["unseen"])},
              "decoding": {"max_new_tokens": CHAT_TOKENS, "repetition_penalty": REPETITION_PENALTY, "greedy": True},
              "matching": MATCHING}
    result: dict[str, Any] = {**header, "models": {}}
    if args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        if all(old.get(k) == v for k, v in header.items()):
            result["models"] = old["models"]
        elif args.rescore:
            raise SystemExit(f"{args.out} was made with another probe file or decoding")
        else:
            log.warning("%s was made with another probe file or decoding: starting a new file", args.out)
    if args.rescore:
        for name, m in result["models"].items():
            judge(m["records"], probe)
            m["summary"] = with_other_results(name, summarize(m["records"]), probe, args)
    dev = device(args.cpu)
    for name in args.models:
        spec = resolve(name, args.runs_dir)
        model, tokenizer = load(spec, args.cpu, args.dtype)
        start = time.time()
        records = probe_model(model, tokenizer, probe, in_eval, dev, args.batch_size)
        summary = with_other_results(spec.name, summarize(records), probe, args)
        result["models"][spec.name] = {"run": run_info(spec, model), "dtype": args.dtype, "summary": summary,
                                       "seconds": round(time.time() - start), "records": records}
        f = summary["facts"]
        log.info("%s: taught ur %s en %s; control ur %s; identity ur %s; unseen %s", spec.name, f["taught"]["ur"],
                 f["taught"]["en"], f["control"]["ur"], summary["identity"]["default_system"]["ur"], summary["unseen"]["all"])
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
