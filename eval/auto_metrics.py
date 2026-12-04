"""Step 9: the metrics that need no judge, computed from the generation files on the laptop.

    python eval/auto_metrics.py                          # every results/generations/*.jsonl -> results/auto_metrics.json

Per model, overall and per task, language and task x language:
  - language consistency: is the reply in the prompt's language? Script share as in Step 6: Arabic-script letters /
    (Arabic-script + Latin letters). Urdu if the share is at least 0.5, English if at most 0.1.
  - script buckets, to show code-switching: ur (share >= 0.8), mostly_ur (0.5-0.8), mixed (0.1-0.5), en (<= 0.1),
    none (no letters, e.g. an empty reply). The human Urdu translations have shares from 0.825 (names stay in Latin
    script) to 1.0, and every other reference is 1.0 or 0.0; the "reference" entry shows the references' own buckets.
  - finish: replies that hit the token limit (usually a loop or a rambling continuation) and empty replies.
  - chrF++ (sacrebleu, corpus level) against the references, for translation and summarization. Urdu replies are put
    in normalize() form first, as the references are. For summarization the reference is XL-Sum's (the article's
    first sentence, see decisions Step 8), so chrF++ there is only a rough signal; the judge scores faithfulness.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402
from prep.build_sft_data import urdu_share  # noqa: E402

UR_MIN, EN_MAX, UR_PURE = 0.5, 0.1, 0.8
BUCKETS = ("ur", "mostly_ur", "mixed", "en", "none")
CHRF_TASKS = ("translation", "summarization")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generations", type=Path, default=ROOT / "results" / "generations")
    p.add_argument("--prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "auto_metrics.json")
    return p.parse_args(argv)


def bucket(share: float | None) -> str:
    if share is None:
        return "none"
    if share >= UR_PURE:
        return "ur"
    if share >= UR_MIN:
        return "mostly_ur"
    if share > EN_MAX:
        return "mixed"
    return "en"


def in_language(text: str, lang: str) -> bool:
    share = urdu_share(text)
    if share is None:
        return False
    return share >= UR_MIN if lang == "ur" else share <= EN_MAX


def cells(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The same rows grouped: all, per task, per language, per task x language."""
    out: dict[str, list[dict[str, Any]]] = {"all": rows}
    for r in rows:
        for key in (r["task"], r["lang"], f"{r['task']}/{r['lang']}"):
            out.setdefault(key, []).append(r)
    return out


def language_stats(rows: list[dict[str, Any]], text: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
    n = len(rows)
    buckets = {b: 0 for b in BUCKETS}
    for r in rows:
        buckets[bucket(urdu_share(text(r)))] += 1
    consistent = sum(in_language(text(r), r["lang"]) for r in rows)
    return {"n": n, "in_language": consistent, "in_language_rate": round(consistent / n, 4) if n else None,
            "buckets": buckets}


def chrf(hyps: Iterable[str], refs: Iterable[str]) -> float:
    from sacrebleu.metrics import CHRF
    return round(CHRF(word_order=2).corpus_score(list(hyps), [list(refs)]).score, 2)


def model_metrics(gens: list[dict[str, Any]], prompts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    missing = [g["id"] for g in gens if g["id"] not in prompts]
    if missing:
        raise SystemExit(f"generations for unknown prompt ids (stale prompts.jsonl?): {missing[:3]}")
    out: dict[str, Any] = {"n": len(gens), "language": {}, "finish": {}, "chrf": {}}
    for key, rows in cells(gens).items():
        out["language"][key] = language_stats(rows, lambda r: r["output"])
        out["finish"][key] = {"length": sum(r["finish"] == "length" for r in rows),
                              "empty": sum(not r["output"].strip() for r in rows), "n": len(rows)}
    for task in CHRF_TASKS:
        for lang in ("ur", "en"):
            rows = [g for g in gens if g["task"] == task and g["lang"] == lang]
            if rows:
                hyps = [normalize(g["output"]) if lang == "ur" else g["output"] for g in rows]
                out["chrf"][f"{task}/{lang}"] = {"chrf++": chrf(hyps, [prompts[g["id"]]["reference"] for g in rows]),
                                                 "n": len(rows)}
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    from train.runinfo import write_json
    prompts = {p["id"]: p for p in map(json.loads, args.prompts.read_text(encoding="utf-8").splitlines())}
    files = sorted(args.generations.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no generation files in {args.generations}")
    result: dict[str, Any] = {"thresholds": {"ur_min": UR_MIN, "en_max": EN_MAX, "ur_pure": UR_PURE},
                              "reference": {k: language_stats(v, lambda r: r["reference"])
                                            for k, v in cells(list(prompts.values())).items()},
                              "models": {}}
    for path in files:
        gens = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        result["models"][path.stem] = model_metrics(gens, prompts)
    write_json(args.out, result)
    for name, m in result["models"].items():
        lang = m["language"]["all"]
        print(f"{name}: in language {lang['in_language']}/{lang['n']}, buckets {lang['buckets']}, "
              f"hit limit {m['finish']['all']['length']}, chrF++ {({k: v['chrf++'] for k, v in m['chrf'].items()})}")
    return result


if __name__ == "__main__":
    main()
