"""Step 5: the Q1 answer (does more Urdu help Urdu at the cost of English?) and the CPT checkpoint for cpt-sft.

    python eval/q1.py                       # results/ppl/*.json + runs/cpt-u*/ -> results/q1.json

Reads the fp32 test perplexities of base, Instruct and the CPT runs (eval/perplexity.py) and each run's
config.json, metrics.json and log.jsonl (train/cpt.py, fetched from Kaggle). Writes results/q1.json:
    runs        per mix: Urdu share, test PPL per language and its change against base, tokens, time
    curves      per mix: train loss and val PPL by step (val PPL from the trainer, under fp16 autocast)
    control     the config arguments that differ between the runs: must be the mix and its paths only (CLAUDE.md
                rule 3); the script stops otherwise
    choice      the checkpoint for cpt-sft and the rule that picked it

Selection rule: among the mixes whose English test PPL is at most --en-tolerance above base (relative), the one with
the lowest Urdu test PPL. English PPL is the forgetting measure, so the rule keeps the base model's English and takes
as much Urdu as that allows.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("q1")

MIXES = ("u50", "u75", "u100")
URDU_SHARE = {"u50": 0.50, "u75": 0.75, "u100": 1.00}
# Arguments that must differ between Q1 runs; anything else differing breaks the controlled comparison.
VARYING = {"mix", "train_bin", "run_name"}
LANGS = ("ur", "en")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ppl-dir", type=Path, default=ROOT / "results" / "ppl")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--en-tolerance", type=float, default=0.02,
                   help="largest allowed relative rise in English test PPL over base (0.02 = 2%%)")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "q1.json")
    return p.parse_args(argv)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def ppl(ppl_dir: Path, name: str) -> dict[str, float]:
    langs = read_json(ppl_dir / f"{name}.json")["languages"]
    return {lang: langs[lang]["ppl"] for lang in LANGS}


def curves(log_path: Path) -> list[dict[str, Any]]:
    """One row per logged step: train loss where logged, val PPL where evaluated (the trainer logs Urdu and English
    evaluations as separate lines of the same step)."""
    by_step: dict[int, dict[str, Any]] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        row = by_step.setdefault(int(r["step"]), {"step": int(r["step"])})
        if "loss" in r:
            row["train_loss"] = float(r["loss"])
        for lang in LANGS:
            if f"eval_{lang}_ppl" in r:
                row[f"val_{lang}_ppl"] = float(r[f"eval_{lang}_ppl"])
    return [by_step[s] for s in sorted(by_step)]


def config_differences(configs: dict[str, dict[str, Any]]) -> list[str]:
    keys = sorted({k for c in configs.values() for k in c["args"]})
    return [k for k in keys if len({json.dumps(c["args"].get(k)) for c in configs.values()}) > 1]


def choose(runs: dict[str, dict[str, Any]], tolerance: float) -> dict[str, Any]:
    allowed = [m for m, r in runs.items() if r["test_ppl_change"]["en"] <= tolerance]
    if not allowed:
        raise SystemExit(f"no mix keeps English PPL within {tolerance:.0%} of base")
    pick = min(allowed, key=lambda m: runs[m]["test_ppl"]["ur"])
    return {"checkpoint": f"cpt-{pick}", "mix": pick, "en_tolerance": tolerance, "eligible": allowed,
            "rule": f"lowest Urdu test PPL among mixes whose English test PPL is at most {tolerance:.0%} above base"}


def build(ppl_dir: Path, runs_dir: Path, tolerance: float) -> dict[str, Any]:
    base, instruct = ppl(ppl_dir, "base"), ppl(ppl_dir, "instruct")
    configs, runs, run_curves = {}, {}, {}
    for mix in MIXES:
        name = f"cpt-{mix}"
        configs[mix] = read_json(runs_dir / name / "config.json")
        metrics = read_json(runs_dir / name / "metrics.json")
        test = ppl(ppl_dir, name)
        runs[mix] = {
            "run": name, "urdu_share": URDU_SHARE[mix], "test_ppl": test,
            "test_ppl_change": {lang: test[lang] / base[lang] - 1 for lang in LANGS},
            "train_tokens": metrics["train_tokens"], "steps": metrics["steps"],
            "train_loss_mean": metrics["train_loss_mean"], "final_val_ppl": {
                lang: metrics["final_eval"][f"eval_{lang}_ppl"] for lang in LANGS},
            "train_tokens_per_second": metrics["train_tokens_per_second"],
            "runtime_hours": metrics["runtime_seconds"] / 3600,
            "precision": configs[mix]["derived"]["precision"],
        }
        run_curves[mix] = curves(runs_dir / name / "log.jsonl")
    differing = config_differences(configs)
    if set(differing) - VARYING:
        raise SystemExit(f"Q1 runs differ in more than the mix: {sorted(set(differing) - VARYING)}")
    tokens = {r["train_tokens"] for r in runs.values()}
    if len(tokens) != 1:
        raise SystemExit(f"Q1 runs saw different token counts: {sorted(tokens)}")
    fixed = {k: v for k, v in configs["u75"]["args"].items() if k not in VARYING and k not in (
        "data_dir", "val_ur", "val_en", "out_dir")}
    return {
        "question": "Q1: does more Urdu in CPT help Urdu at the cost of English?",
        "measure": "fp32 perplexity on the held-out test streams (A1 test.txt; FineWeb test), eval/perplexity.py",
        "reference": {"base": base, "instruct": instruct},
        "runs": runs,
        "control": {"differing_args": differing, "fixed_args": fixed},
        "choice": choose(runs, tolerance),
        "curves": run_curves,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from train.runinfo import write_json
    result = build(args.ppl_dir, args.runs_dir, args.en_tolerance)
    write_json(args.out, result)
    b = result["reference"]["base"]
    log.info("base: Urdu %.2f, English %.2f", b["ur"], b["en"])
    for mix, r in result["runs"].items():
        log.info("%s: Urdu %.2f (%+.1f%%), English %.2f (%+.1f%%)", mix, r["test_ppl"]["ur"],
                 100 * r["test_ppl_change"]["ur"], r["test_ppl"]["en"], 100 * r["test_ppl_change"]["en"])
    log.info("choice: %s (%s)", result["choice"]["checkpoint"], result["choice"]["rule"])
    return result


if __name__ == "__main__":
    main()
