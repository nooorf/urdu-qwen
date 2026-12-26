"""Basic facts, identity and "not sure" for SFT mix v5: four local SFT sources and the probe that tests them.

    python prep/basics.py label    # which untrained Wikidata facts the labelling model answers in Urdu (GPU, about a minute)
    python prep/basics.py build    # data/basics/*.jsonl, eval/basics_probe.json, results/basics.json

Why (docs/decisions.md, "SFT v5"): the chat models answer by the kind of question, not by its subject, until a fact
has been seen many times: of the Wikidata facts SFT v3 states three times in Urdu, cpt2-sft-v3 answers a third, and it
answers 9 of 47 basic questions (Pakistan's capital: Lahore). A pilot showed that repeats fix the taught facts (45 of
47 in a wording never trained on) and that nothing carries over to facts that were not taught, which it answers wrongly
with the same confidence. The sources, each a file of conversations for prep/build_sft_data.py:

  basics        hand-written facts (prep/basics_text.json: Pakistan, days and numbers, the world, science, religion,
                Urdu literature). Each taught fact has three Urdu and two English training questions and a short and a
                full answer; each (question, answer) pair is written UR_REPEATS times in Urdu and EN_REPEATS times in
                English, so a fact is seen 36 times in Urdu and 8 in English. One more wording per language is kept
                out for the probe. The eval's 9 facts are taught here, in wordings other than the eval's (mix v5 lets
                this source state them; the eval's own questions are still removed by the n-gram check).
  identity      who the model is, what it can do, greetings and thanks: for each intent, Urdu and English questions
                with two answers, each pair IDENTITY_UR times in Urdu and IDENTITY_EN times in English.
  facts_repeat  REPEAT_URDU more Urdu question-answer pairs for every fact of the cross-lingual source (mix v3), from
                the same templates: v3 states each fact about three times in Urdu, too few to be learned.
  unsure        Wikidata facts of the trained relations that are in neither the cross-lingual source nor the fact
                probe, asked in Urdu. `label` asks the labelling model (cpt2-sft-v3) every Urdu wording: a fact it
                gets wrong every time is answered "not sure" here, a fact it gets right every time keeps its answer,
                and the others are left out (R-Tuning: train a model to decline what it cannot answer). A third of
                these facts (hash) is kept out of training for the probe. The relations the fact probe keeps unseen
                (director, place_country) are not used, so the probe still has kinds of question no training saw.

The probe, eval/basics_probe.json, read by eval/basics_probe.py: the held-out wording of every taught fact; control
facts that are never taught; the held-out identity questions, also under system prompts that training never used; the
kept-out Wikidata facts with the labelling model's verdict; and the fact-probe items that a `basics` example states by
naming their subject and answer (Jinnah, Iqbal and K2 with Pakistan), which v5's fact-probe numbers leave out.
facts_repeat examples that would state a probe item (a cross-lingual fact can imply one: "the capital of Morocco is
Rabat" and the probe's "In which country is Rabat?") are dropped by the builder's fact-probe rule and listed in the
summary.
Urdu text is normalize()d here: the builder does not normalize a source of group "x".
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402
from prep.crosslingual import BY_NAME, all_facts, answer, answers, question, sha256, templates, write_json  # noqa: E402
from prep.decontam import words  # noqa: E402
from prep.english_replay import hash_unit  # noqa: E402
from prep.eval_facts import FactIndex, probe_facts  # noqa: E402

log = logging.getLogger("basics")

TEXT_FILE = Path(__file__).with_name("basics_text.json")
DATA_DIR = ROOT / "data" / "basics"
FACTS_FILE = ROOT / "data" / "crosslingual" / "facts.json"
CROSSLINGUAL_SFT = ROOT / "data" / "crosslingual" / "sft.jsonl"
FACT_PROBE = ROOT / "eval" / "fact_probe.json"
PROBE_FILE = ROOT / "eval" / "basics_probe.json"
SUMMARY_FILE = ROOT / "results" / "basics.json"
SOURCES = ("basics", "identity", "facts_repeat", "unsure")
LANGS = ("ur", "en")
UR_REPEATS, EN_REPEATS = 6, 2          # basics: copies of each (question, answer) pair
IDENTITY_UR, IDENTITY_EN = 3, 2        # identity: the same
REPEAT_URDU = 16                       # facts_repeat: Urdu pairs added per cross-lingual fact
TEST_SHARE = 1 / 3                     # unsure: share of the candidate facts kept out for the probe
LABEL_MODEL = "cpt2-sft-v3"
LABEL_TOKENS = 48
ALL_OF = " + "                         # in a key: every part must be in the reply

Fact = dict[str, Any]
Example = dict[str, Any]


@lru_cache(maxsize=1)
def text() -> dict[str, Any]:
    """prep/basics_text.json: facts, identity, system prompts and the "not sure" replies (Urdu as \\u escapes)."""
    return json.loads(TEXT_FILE.read_text(encoding="ascii"))


def system_prompts(part: str = "train") -> list[str]:
    """The system prompts mix v5 puts on a share of the training examples ("train"), or the ones kept for the probe."""
    return [normalize(p) if _is_urdu(p) else p for p in text()["system_prompts"][part]]


def _is_urdu(s: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in s)


def norm(s: str) -> str:
    """normalize() for text with Urdu in it; English is left as written."""
    return normalize(s) if _is_urdu(s) else s


# ---------------------------------------------------------------- matching

def holds(reply: str, keys: list[str]) -> bool:
    """Whether the reply holds one of the keys, as whole words (the fact probe's Urdu matching, used here for both
    languages: punctuation and case do not count, so "Monday, Tuesday" holds "Monday Tuesday"). A key written
    "a + b" needs both parts."""
    from eval.fact_probe import ur_has_answer
    return any(all(ur_has_answer(reply, [part]) for part in key.split(ALL_OF)) for key in keys)


def is_unsure(reply: str) -> bool:
    """Whether the reply is a "not sure": it holds the marker words of either language."""
    return any(holds(reply, [m]) for m in text()["unsure"]["marker"].values())


def verdict(reply: str, keys: list[str]) -> str:
    """right, unsure or wrong. A reply that declines counts as unsure even if it also names the answer."""
    return "unsure" if is_unsure(reply) else "right" if holds(reply, keys) else "wrong"


# ---------------------------------------------------------------- examples

def example(id_: str, task: str, lang: str, q: str, a: str) -> Example:
    return {"id": id_, "task": task, "reply_langs": [lang],
            "messages": [{"role": "user", "content": norm(q)}, {"role": "assistant", "content": norm(a)}]}


def basics_examples(facts: list[Fact] | None = None) -> list[Example]:
    """Every (training question, answer form) pair of every taught fact, repeated."""
    out = []
    for f in (text()["facts"] if facts is None else facts):
        if not f["taught"]:
            continue
        for lang, repeats in (("ur", UR_REPEATS), ("en", EN_REPEATS)):
            d = f[lang]
            for i, q in enumerate(d["train"]):
                for j, a in enumerate((d["short"], d["full"])):
                    out += [example(f"{f['id']}:{lang}:{i}{j}:{r}", f"basics {f['group']}", lang, q, a) for r in range(repeats)]
    return out


def identity_examples(intents: list[dict[str, Any]] | None = None) -> list[Example]:
    out = []
    for it in (text()["identity"] if intents is None else intents):
        for lang, repeats in (("ur", IDENTITY_UR), ("en", IDENTITY_EN)):
            d = it[lang]
            for i, q in enumerate(d["train"]):
                for j, a in enumerate(d["answers"]):
                    out += [example(f"{it['id']}:{lang}:{i}{j}:{r}", "identity", lang, q, a) for r in range(repeats)]
    return out


def repeat_examples(facts: list[Fact], n: int = REPEAT_URDU) -> list[Example]:
    """n more Urdu pairs per fact: question wording i mod its count, answer form moving on once per round of the
    questions, so the pairs differ before any repeats."""
    out = []
    for f in facts:
        nq, na = len(templates(f, "ur", "q")), len(templates(f, "ur", "a"))
        out += [example(f"{f['id']}:{i}", f"repeat {f['relation']}", "ur", question(f, "ur", i % nq),
                        answer(f, "ur", (i // nq) % na)) for i in range(n)]
    return out


def trained_ids(path: Path = CROSSLINGUAL_SFT) -> list[str]:
    """The facts of the cross-lingual SFT source, in file order."""
    with open(path, encoding="utf-8") as fh:
        return list(dict.fromkeys(json.loads(line)["fact"] for line in fh if line.strip()))


def candidates(facts: list[Fact], trained: set[str], probe: set[str]) -> list[Fact]:
    """Facts of the trained relations that neither the cross-lingual source nor the fact probe uses."""
    return [f for f in facts if BY_NAME[f["relation"]].trained and f["id"] not in trained and f["id"] not in probe]


def label_of(rights: list[bool]) -> str:
    return "known" if all(rights) else "unknown" if not any(rights) else "mixed"


def in_test(fact_id: str) -> bool:
    return hash_unit("unsure-test:" + fact_id) < TEST_SHARE


def unsure_examples(cands: list[Fact], labels: dict[str, list[bool]]) -> list[Example]:
    """One Urdu conversation per candidate fact outside the test third: "not sure" for a fact the labelling model got
    wrong with every wording, the answer for one it got right with every wording. Wording and reply by hash."""
    replies = text()["unsure"]["ur"]
    out = []
    for f in cands:
        label = label_of(labels[f["id"]])
        if in_test(f["id"]) or label == "mixed":
            continue
        k = int(hash_unit("unsure-q:" + f["id"]) * len(templates(f, "ur", "q")))
        a = (answer(f, "ur", k % len(templates(f, "ur", "a"))) if label == "known"
             else replies[int(hash_unit("unsure-a:" + f["id"]) * len(replies))])
        out.append(example(f["id"], f"unsure {label}", "ur", question(f, "ur", k), a))
    return out


# ---------------------------------------------------------------- label

def label_main(args: argparse.Namespace) -> None:
    from eval.fact_probe import chat_prompt, generate, is_right
    from eval.models import device, load, resolve, run_info

    facts = all_facts(json.loads(args.facts.read_text(encoding="utf-8")))
    probe = {i["id"] for i in json.loads(args.fact_probe.read_text(encoding="utf-8"))["items"]}
    cands = candidates(facts, set(trained_ids(args.crosslingual)), probe)
    jobs = [(f, k) for f in cands for k in range(len(templates(f, "ur", "q")))]
    spec = resolve(args.model, args.runs_dir)
    model, tokenizer = load(spec, args.cpu, args.dtype)
    start = time.time()
    replies = generate(model, tokenizer, [chat_prompt(tokenizer, question(f, "ur", k)) for f, k in jobs], device(args.cpu),
                       LABEL_TOKENS, 1.1, False, args.batch_size)
    out: dict[str, Any] = {"model": run_info(spec, model), "dtype": args.dtype, "facts_sha256": sha256(args.facts),
                           "decoding": {"max_new_tokens": LABEL_TOKENS, "repetition_penalty": 1.1, "greedy": True},
                           "question": "every Urdu template of the fact's relation, in the model's chat template",
                           "facts": {}}
    for (f, k), reply in zip(jobs, replies):
        out["facts"].setdefault(f["id"], []).append({"reply": reply, "right": is_right(reply, answers(f, "ur"), "ur")})
    write_json(args.data_dir / "labels.json", out)
    counts = Counter(label_of([r["right"] for r in rs]) for rs in out["facts"].values())
    log.info("%s: %d facts, %s (%.0f s)", spec.name, len(cands), dict(counts), time.time() - start)
    print(f"wrote {args.data_dir / 'labels.json'}: {dict(counts)}")


# ---------------------------------------------------------------- build

def probe_file(facts: list[Fact], cands: list[Fact], labels: dict[str, list[bool]], stated: list[str]) -> dict[str, Any]:
    t = text()
    items = [{"id": f["id"], "group": f["group"], "taught": f["taught"],
              **{lang: {"question": norm(f[lang]["test"]), "keys": f[lang]["keys"]} for lang in LANGS}} for f in facts]
    identity = [{"id": it["id"], "lang": lang, "question": norm(q), "keys": it[lang]["keys"]}
                for it in t["identity"] for lang in LANGS for q in it[lang]["test"]]
    unseen = [{"id": f["id"], "relation": f["relation"], "label": label_of(labels[f["id"]]),
               "question": question(f, "ur"), "answers": answers(f, "ur")} for f in cands if in_test(f["id"])]
    return {"note": "The probe of SFT v5's basic facts, made by prep/basics.py build. facts: the wording of each taught "
                    "fact that no training example uses, and control facts that are never taught. identity: the held-out "
                    "questions. system_prompts: prompts that training never used. unseen: Wikidata facts kept out of the "
                    "\"unsure\" source, with the labelling model's verdict. fact_probe_stated: fact-probe items that a "
                    "basics example states.",
            "facts": items, "identity": identity, "system_prompts": system_prompts("test"), "unseen": unseen,
            "unsure_marker": t["unsure"]["marker"], "fact_probe_stated": stated}


def stated_probe_items(examples: list[Example], fact_probe: Path, facts_file: Path) -> list[str]:
    """The ids of the fact-probe items whose subject and answer some example names together."""
    items = probe_facts(fact_probe, facts_file)
    index = FactIndex(items)
    hit: set[int] = set()
    for e in examples:
        hit.update(index.stated(words(m["content"]) for m in e["messages"]))
    return sorted(i["id"] for i in items if i["pair"] in hit)


def build_main(args: argparse.Namespace) -> None:
    facts = all_facts(json.loads(args.facts.read_text(encoding="utf-8")))
    by_id = {f["id"]: f for f in facts}
    trained = trained_ids(args.crosslingual)
    probe = {i["id"] for i in json.loads(args.fact_probe.read_text(encoding="utf-8"))["items"]}
    cands = candidates(facts, set(trained), probe)
    labels_path = args.data_dir / "labels.json"
    if not labels_path.exists():
        raise SystemExit(f"{labels_path} is missing: run `label` first")
    labels_file = json.loads(labels_path.read_text(encoding="utf-8"))
    if labels_file["facts_sha256"] != sha256(args.facts):
        raise SystemExit(f"{labels_path} was made from another facts.json: run `label` again")
    labels = {fid: [r["right"] for r in rs] for fid, rs in labels_file["facts"].items()}
    if missing := [f["id"] for f in cands if f["id"] not in labels]:
        raise SystemExit(f"{labels_path} lacks {len(missing)} candidate facts: run `label` again")

    sets = {"basics": basics_examples(), "identity": identity_examples(),
            "facts_repeat": repeat_examples([by_id[i] for i in trained]), "unsure": unsure_examples(cands, labels)}
    args.data_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in sets.items():
        path = args.data_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for e in rows:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        files[name] = {"file": f"data/basics/{name}.jsonl", "sha256": sha256(path), "examples": len(rows),
                       "by_lang": dict(Counter(e["reply_langs"][0] for e in rows)),
                       "tasks": dict(Counter(e["task"] for e in rows).most_common())}
    t = text()
    stated = stated_probe_items(sets["basics"] + sets["identity"], args.fact_probe, args.facts)
    # A cross-lingual fact can imply a probe item ("the capital of Morocco is Rabat" and "In which country is Rabat?"):
    # mix v5 applies the fact-probe rule to facts_repeat and unsure, so the builder drops those examples.
    others = stated_probe_items(sets["facts_repeat"] + sets["unsure"], args.fact_probe, args.facts)
    write_json(args.probe, probe_file(t["facts"], cands, labels, stated))
    taught = [f for f in t["facts"] if f["taught"]]
    test = [f for f in cands if in_test(f["id"])]
    summary = {
        "text": {"file": "prep/basics_text.json", "sha256": sha256(TEXT_FILE)},
        "facts": {"taught": len(taught), "controls": len(t["facts"]) - len(taught),
                  "by_group": dict(Counter(f["group"] for f in t["facts"])),
                  "urdu_exposures": UR_REPEATS * 2 * len(taught[0]["ur"]["train"]),
                  "english_exposures": EN_REPEATS * 2 * len(taught[0]["en"]["train"])},
        "identity": {"intents": len(t["identity"]),
                     "urdu_questions": sum(len(i["ur"]["train"]) for i in t["identity"]),
                     "english_questions": sum(len(i["en"]["train"]) for i in t["identity"]),
                     "held_out_questions": sum(len(i[lang]["test"]) for i in t["identity"] for lang in LANGS)},
        "facts_repeat": {"facts": len(trained), "urdu_pairs_added": REPEAT_URDU},
        "unsure": {"labels": {"file": "data/basics/labels.json", "sha256": sha256(labels_path), "model": labels_file["model"]},
                   "candidates": len(cands), "by_relation": dict(Counter(f["relation"] for f in cands)),
                   "labels_all": dict(Counter(label_of(labels[f["id"]]) for f in cands)),
                   "test": {"facts": len(test), **Counter(label_of(labels[f["id"]]) for f in test)},
                   "train": dict(Counter(e["task"] for e in sets["unsure"])), "test_share": TEST_SHARE},
        "system_prompts": {k: len(v) for k, v in t["system_prompts"].items()},
        "sources": files,
        "probe": {"file": str(args.probe.relative_to(ROOT)) if args.probe.is_relative_to(ROOT) else str(args.probe),
                  "sha256": sha256(args.probe), "fact_probe_stated": stated,
                  "fact_probe_stated_by_repeats": others},
    }
    write_json(args.summary, summary)
    print(", ".join(f"{n} {v['examples']:,}" for n, v in files.items()) + f" -> {args.data_dir}; probe -> {args.probe}")
    print(f"  taught facts {len(taught)}, controls {summary['facts']['controls']}; unsure candidates {len(cands)}: "
          f"{summary['unsure']['labels_all']}, kept out {len(test)}; fact-probe items stated by basics: {stated}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["label", "build"])
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--facts", type=Path, default=FACTS_FILE, help="prep/crosslingual.py fetch's Wikidata facts")
    p.add_argument("--crosslingual", type=Path, default=CROSSLINGUAL_SFT, help="the cross-lingual SFT source (its facts)")
    p.add_argument("--fact-probe", type=Path, default=FACT_PROBE)
    p.add_argument("--probe", type=Path, default=PROBE_FILE, help="build: where the basics probe is written")
    p.add_argument("--summary", type=Path, default=SUMMARY_FILE)
    p.add_argument("--model", default=LABEL_MODEL, help="label: the model whose Urdu answers decide known and unknown")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--dtype", default="fp32")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"label": label_main, "build": build_main}[args.command](args)


if __name__ == "__main__":
    main()
