"""Held-out facts in Urdu and English: does what a model knows in English reach its Urdu answers? Writes
results/fact_probe.json (models are added to it).

    python eval/fact_probe.py --models base cpt-u75 cpt-sft --dtype fp32
    python eval/fact_probe.py --models cpt-sft-v3 sft-direct-v3 --dtype fp32      # adds models to the file

Items: eval/fact_probe.json (prep/crosslingual.py build), Wikidata facts that the base model answers in English and
that no SFT data holds. "trained" items belong to a relation the cross-lingual SFT data covers (capital, official
language, currency, continent, author, country of birth), with other facts; the rest belong to relations that no
training covers (film director, the country of a mountain or World Heritage Site). Conditions, per language:
  chat        the question alone in the model's chat template; greedy, repetition penalty 1.1 (the evaluation's
              decoding), at most 64 new tokens
  chat_cross  the question, then "Answer in English." (Urdu question) or "Answer in Urdu." (English question): the
              answer is due in the other language; reported under the question's language
  fewshot     plain text, eval/knowledge_probe.json's three solved questions in the item's language, then the
              question; greedy to the end of the line, at most 24 new tokens
  choice      the same few-shot prompt, then each of four options (the right one and three objects of other facts of
              the relation): right if the right option has the highest summed log-probability
A reply is right if it holds an accepted answer (the Wikidata label or an alias) for the language the answer is due in.
English is matched as eval/knowledge_probe.py matches (whole words, case folded). Urdu is matched as whole words too,
not as text with the spaces removed as there: the models restate the question, and some answers are part of another
name in Urdu script (Turki, Turkish, inside Turkiye, Turkey; Roos, Russia, inside Albroos, Elbrus), which made replies
such as "the official language of Turkey is Hindi" right. Words written together count (Islamabad as one word or two),
and a word-final alef and heh count as one letter: foreign names are spelt both ways (Afriqa with alef or heh), and the
cross-lingual SFT data uses Wikidata's spelling, which the matching should not reward. "ur_given_en" is the share of the
items a model answers right in English that it also answers right in Urdu, per condition: the transfer this probe is
about. "chance" is what the same replies would score if each were judged against a random item of the same relation
(the exact expectation over item orders; a quarter for choice): a model that gives every person of the relation the
same country, or the relation's commonest answers, scores near it without knowing any fact. `--rescore` applies the
matching to the replies already in the results file, without running a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.generate import stop_ids  # noqa: E402
from eval.knowledge_probe import fewshot_prompt, has_answer, option_logprobs, read_data  # noqa: E402
from eval.models import DTYPES, device, load, resolve, run_info  # noqa: E402
from prep.decontam import words  # noqa: E402

log = logging.getLogger("fact_probe")

LANGS = ("ur", "en")
OTHER = {"ur": "en", "en": "ur"}
CHAT_TOKENS = 64
FEWSHOT_TOKENS = 24
REPETITION_PENALTY = 1.1
CONDITIONS = ("chat", "chat_cross", "fewshot", "choice")
MATCHING = {"en": "an accepted answer as whole words, case folded (eval/knowledge_probe.py has_answer)",
            "ur": "an accepted answer as whole words, also written together; word-final alef and heh as one letter"}
FINAL_HEH = re.compile("[\u06c1\u06c3\u0629\u06d5\u0647]$")      # heh goal, teh marbuta (goal), ae, heh


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(model: Any, tokenizer: Any, prompts: list[str], dev: str, max_new_tokens: int, repetition_penalty: float,
             first_line: bool, batch_size: int) -> list[str]:
    """Greedy replies to already formatted prompts, in left-padded batches of similar length."""
    import torch
    tokenizer.padding_side = "left"
    extra = {"stop_strings": ["\n"], "tokenizer": tokenizer} if first_line else {}
    out = [""] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids(tokenizer),
                                 top_p=None, top_k=None, temperature=None, **extra)
        for j, i in enumerate(idx):
            reply = tokenizer.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            out[i] = reply.split("\n")[0].strip() if first_line else reply
    return out


def _fold(word: str) -> str:
    return FINAL_HEH.sub("\u0627", word)


def ur_has_answer(reply: str, answers: list[str]) -> bool:
    """Whether the Urdu reply holds an accepted answer as whole words (see the module docstring)."""
    ws = [_fold(w) for w in words(reply)]
    line = " " + " ".join(ws) + " "
    single = set(ws) | {a + b for a, b in zip(ws, ws[1:])}          # a reply's two words written together
    for answer in answers:
        aw = [_fold(w) for w in words(answer)]
        if aw and (" " + " ".join(aw) + " " in line or "".join(aw) in single):
            return True
    return False


def is_right(reply: str, answers: list[str], lang: str) -> bool:
    return ur_has_answer(reply, answers) if lang == "ur" else has_answer(reply, answers)


def add_chance(records: list[dict[str, Any]], items: list[dict[str, Any]]) -> None:
    """Set each record's "chance": the share of the items of its relation whose answer its reply holds (choice: one
    in the number of options). Summed over records it is the expected count right if replies were dealt to items of
    the same relation at random."""
    by_id = {item["id"]: item for item in items}
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["condition"], r["lang"], r["relation"]), []).append(r)
    for (cond, _, _), group in groups.items():
        for r in group:
            if cond == "choice":
                r["chance"] = round(1 / len(by_id[r["id"]][r["answer_lang"]]["options"]), 4)
            else:
                hits = sum(is_right(r["reply"], by_id[o["id"]][o["answer_lang"]]["answers"], o["answer_lang"]) for o in group)
                r["chance"] = round(hits / len(group), 4)


def chat_prompt(tokenizer: Any, text: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def probe_model(model: Any, tokenizer: Any, items: list[dict[str, Any]], shots: dict[str, Any], dev: str,
                batch_size: int = 32) -> list[dict[str, Any]]:
    """One record per item, condition and question language."""
    records: list[dict[str, Any]] = []
    jobs: dict[str, list[tuple[dict[str, Any], str, str, str]]] = {"chat": [], "chat_cross": [], "fewshot": []}
    for item in items:
        for lang in LANGS:
            q = item[lang]["question"]
            jobs["chat"].append((item, lang, lang, chat_prompt(tokenizer, q)))
            ask = shots["answer_in"][OTHER[lang]]
            jobs["chat_cross"].append((item, lang, OTHER[lang], chat_prompt(tokenizer, f"{q} {ask}")))
            jobs["fewshot"].append((item, lang, lang, fewshot_prompt(shots, lang, q)))
    for cond, todo in jobs.items():
        start = time.time()
        fewshot = cond == "fewshot"
        replies = generate(model, tokenizer, [p for *_, p in todo], dev, FEWSHOT_TOKENS if fewshot else CHAT_TOKENS,
                           1.0 if fewshot else REPETITION_PENALTY, fewshot, batch_size)
        for (item, lang, due, _), reply in zip(todo, replies):
            records.append({"id": item["id"], "relation": item["relation"], "trained": item["trained"], "condition": cond,
                            "lang": lang, "answer_lang": due, "reply": reply,
                            "correct": is_right(reply, item[due]["answers"], due)})
        log.info("%s: %d replies in %.0f s", cond, len(todo), time.time() - start)
    start = time.time()
    for item in items:
        for lang in LANGS:
            opts = item[lang]["options"]
            scores = option_logprobs(model, tokenizer, fewshot_prompt(shots, lang, item[lang]["question"]), opts,
                                     shots["stop"][lang], dev)
            best = max(range(len(opts)), key=lambda i: scores[i])
            records.append({"id": item["id"], "relation": item["relation"], "trained": item["trained"],
                            "condition": "choice", "lang": lang, "answer_lang": lang, "reply": opts[best],
                            "correct": best == 0, "margin": scores[0] - max(scores[1:])})
    log.info("choice: %d items in %.0f s", 2 * len(items), time.time() - start)
    add_chance(records, items)
    return records


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy and its chance level per condition, language and trained/untrained relation, counts per relation, and
    Urdu given English, per condition."""
    out: dict[str, Any] = {}
    for cond in CONDITIONS:
        recs = [r for r in records if r["condition"] == cond]
        c: dict[str, Any] = {}
        for lang in LANGS:
            for group, keep in (("all", lambda r: True), ("trained", lambda r: r["trained"]),
                                ("untrained", lambda r: not r["trained"])):
                rs = [r for r in recs if r["lang"] == lang and keep(r)]
                c.setdefault(lang, {})[group] = {"correct": sum(r["correct"] for r in rs), "of": len(rs),
                                                 "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4) if rs else None,
                                                 "chance": round(sum(r.get("chance", 0.0) for r in rs), 2)}
        for rel in sorted({r["relation"] for r in recs}):
            for lang in LANGS:
                rs = [r for r in recs if r["lang"] == lang and r["relation"] == rel]
                c.setdefault("by_relation", {}).setdefault(rel, {})[lang] = {"correct": sum(r["correct"] for r in rs),
                                                                            "of": len(rs),
                                                                            "chance": round(sum(r.get("chance", 0.0) for r in rs), 2)}
        right = {(r["id"], r["lang"]): r["correct"] for r in recs}
        en_right = [i for (i, lang), ok in right.items() if lang == "en" and ok]
        both = sum(right.get((i, "ur"), False) for i in en_right)
        c["ur_given_en"] = {"ur_correct": both, "en_correct": len(en_right),
                            "share": round(both / len(en_right), 4) if en_right else None}
        out[cond] = c
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="model IDs or name=path[@revision] (eval/models.py)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--items", type=Path, default=ROOT / "eval" / "fact_probe.json")
    p.add_argument("--shots", type=Path, default=ROOT / "eval" / "knowledge_probe.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "fact_probe.json")
    p.add_argument("--limit", type=int, help="first N items only (smoke tests)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dtype", choices=DTYPES, default="fp32")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--rescore", action="store_true",
                   help="apply the current matching to the replies in --out and rewrite it; no model is run")
    return p.parse_args(argv)


def rescore(result: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """The results with every generated reply judged again and the summaries redone (choice records stay)."""
    by_id = {item["id"]: item for item in items}
    for model in result["models"].values():
        for r in model["records"]:
            if r["condition"] != "choice":
                r["correct"] = is_right(r["reply"], by_id[r["id"]][r["answer_lang"]]["answers"], r["answer_lang"])
        add_chance(model["records"], items)
        model["summary"] = summarize(model["records"])
    result["matching"] = MATCHING
    return result


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    items = json.loads(args.items.read_text(encoding="utf-8"))["items"][: args.limit]
    shots = read_data(args.shots)
    header = {"items": {"file": args.items.name, "sha256": sha256(args.items), "n": len(items),
                        "trained": sum(i["trained"] for i in items)},
              "shots": {"file": args.shots.name, "sha256": sha256(args.shots)},
              "decoding": {"chat": {"max_new_tokens": CHAT_TOKENS, "repetition_penalty": REPETITION_PENALTY, "greedy": True},
                           "fewshot": {"max_new_tokens": FEWSHOT_TOKENS, "repetition_penalty": 1.0, "greedy": True}},
              "conditions": list(CONDITIONS), "matching": MATCHING}
    if args.rescore:
        old = json.loads(args.out.read_text(encoding="utf-8"))
        if any(old.get(k) != header[k] for k in ("items", "shots", "decoding", "conditions")):
            raise SystemExit(f"{args.out} was made with other items, shots or decoding")
        args.out.write_text(json.dumps(rescore(old, items), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        log.info("rescored %s: %s", args.out, ", ".join(old["models"]))
        return old
    result: dict[str, Any] = {**header, "models": {}}
    if args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        if all(old.get(k) == v for k, v in header.items()):
            result["models"] = old["models"]
        else:
            log.warning("%s was made with other items, shots or decoding: starting a new file", args.out)
    dev = device(args.cpu)
    for name in args.models:
        spec = resolve(name, args.runs_dir)
        model, tokenizer = load(spec, args.cpu, args.dtype)
        start = time.time()
        records = probe_model(model, tokenizer, items, shots, dev, args.batch_size)
        summary = summarize(records)
        result["models"][spec.name] = {"run": run_info(spec, model), "dtype": args.dtype, "summary": summary,
                                       "seconds": round(time.time() - start), "records": records}
        log.info("%s: %s", spec.name, {c: (summary[c]["ur"]["all"]["correct"], summary[c]["en"]["all"]["correct"],
                                           summary[c]["ur_given_en"]["share"]) for c in CONDITIONS})
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
