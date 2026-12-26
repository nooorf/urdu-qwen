"""CPT2: the larger, full fine-tuning CPT run (Section 4.5), summarized for the report.

    python eval/cpt2.py         # runs/cpt2-u75/ + results/ppl_rebuild/ + data summaries -> results/cpt2.json

Reads, all written by scripts:
    runs/<run>/config.json, metrics.json, log.jsonl     the CPT2 run (train/cpt.py --mode full)
    results/ppl_rebuild/<model>.json                    fp32 test perplexity on the held-out streams of the rebuilt
                                                        A1 corpus (eval/perplexity.py --data-dir data/cpt2)
    results/cpt2_data.json                              its data (prep/build_cpt_data.py)
    results/a1_rebuild.json, results/heldout_overlap.json   the rebuilt corpus and the held-out documents left out

Writes results/cpt2.json:
    run         settings, tokens, time, final validation PPL, and the largest rise of English validation PPL over the
                start (forgetting at its worst) with its step
    test_ppl    base, Instruct, cpt-u75 (LoRA, 30M tokens) and CPT2 on the rebuilt test streams, and their change
                against base; the script stops if the models were scored on different text
    data        the mix, the Urdu sample, the corpus it was drawn from and the held-out rule
    curves      train loss and validation PPL by step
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

from eval.q1 import curves  # noqa: E402

log = logging.getLogger("cpt2")

RUN = "cpt2-u75"
MODELS = ("base", "instruct", "cpt-u75", RUN)
LANGS = ("ur", "en")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--run", default=RUN)
    p.add_argument("--ppl-dir", type=Path, help="default <results>/ppl_rebuild")
    p.add_argument("--out", type=Path, help="default <results>/cpt2.json")
    return p.parse_args(argv)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_ppl(ppl_dir: Path, models: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, str]]:
    """Per model, test PPL and its change against base; stops if the models were scored on different text."""
    files = {m: read_json(ppl_dir / f"{m}.json") for m in models}
    sha: dict[str, str] = {}
    for m, f in files.items():
        if f.get("split") != "test":
            raise SystemExit(f"{ppl_dir / m}.json: split {f.get('split')}, expected test")
        for lang in LANGS:
            s = f["languages"][lang]["sha256"]
            if sha.setdefault(lang, s) != s:
                raise SystemExit(f"{m}'s {lang} perplexity was measured on different text from {models[0]}'s")
    base = {lang: files["base"]["languages"][lang]["ppl"] for lang in LANGS}
    out = {}
    for m, f in files.items():
        p = {lang: f["languages"][lang]["ppl"] for lang in LANGS}
        out[m] = {"test_ppl": p, "test_ppl_change": {lang: p[lang] / base[lang] - 1 for lang in LANGS}}
    return out, sha


def build(results: Path, runs_dir: Path, run: str = RUN, ppl_dir: Path | None = None) -> dict[str, Any]:
    ppl_dir = ppl_dir or results / "ppl_rebuild"
    config = read_json(runs_dir / run / "config.json")
    metrics = read_json(runs_dir / run / "metrics.json")
    curve = curves(runs_dir / run / "log.jsonl")
    evals = [row for row in curve if "val_en_ppl" in row and "val_ur_ppl" in row]
    if not evals or evals[0]["step"] != 0:
        raise SystemExit(f"{run}/log.jsonl has no evaluation at step 0 (the start model)")
    start = evals[0]
    worst = max(evals, key=lambda row: row["val_en_ppl"])
    args, derived = config["args"], config["derived"]
    data = read_json(results / "cpt2_data.json")
    mix = data["mixes"][args["mix"]]
    rebuild, overlap = read_json(results / "a1_rebuild.json"), read_json(results / "heldout_overlap.json")
    models = (*MODELS[:-1], run)
    ppl, sha = test_ppl(ppl_dir, models)
    for lang in LANGS:
        want = data["heldout"][f"test_{lang}"]["sha256"]
        if sha[lang] != want:
            raise SystemExit(f"the {lang} perplexities were not measured on the test stream of results/cpt2_data.json")
    return {
        "what": "CPT2: full fine-tuning on a larger sample of the rebuilt A1 corpus with the same 25% English replay",
        "run": {
            "name": run, "start_model": args["model"], "revision": args["revision"], "mode": args["mode"],
            "lr": args["lr"], "schedule": "cosine", "warmup_steps": derived["warmup_steps"],
            "weight_decay": args["weight_decay"], "global_batch_tokens": args["global_batch_tokens"],
            "seq_len": args["seq_len"], "seed": args["seed"], "precision": derived["precision"],
            "steps": metrics["steps"], "train_tokens": metrics["train_tokens"],
            "trainable_parameters": derived["parameters"]["trainable"],
            "runtime_hours": metrics["runtime_seconds"] / 3600,
            "train_tokens_per_second": metrics["train_tokens_per_second"],
            "peak_gpu_memory_gb": metrics["peak_gpu_memory_gb"],
            "val_ppl_start": {lang: start[f"val_{lang}_ppl"] for lang in LANGS},
            "val_ppl_final": {lang: metrics["final_eval"][f"eval_{lang}_ppl"] for lang in LANGS},
            "val_en_worst": {"step": worst["step"], "ppl": worst["val_en_ppl"],
                             "change": worst["val_en_ppl"] / start["val_en_ppl"] - 1},
        },
        "test_ppl": ppl,
        "control": {"ppl_dir": ppl_dir.name, "ppl_test_sha256": sha},
        "data": {
            "mix": args["mix"], "urdu_share": mix["urdu_share"], "tokens": mix["tokens"],
            "urdu": {"tokens": round(mix["urdu_share"] * data["budget"]), "docs": mix["urdu"]["docs"],
                     "sample_keep_below": data["urdu_sample"]["keep_below"]},
            "english": {"tokens": data["budget"] - round(mix["urdu_share"] * data["budget"]),
                        "docs": mix["english"]["docs"]},
            "a1_train_docs": data["urdu_sample"]["read"],
            "corpus": {"exact_sources": rebuild["exact_sources"], "differing_sources": rebuild["differing_sources"],
                       "missing_sources": list(rebuild["missing_sources"]),
                       "splits": {s: v["docs"] for s, v in rebuild["splits"].items()}},
            "heldout": {"excluded_docs": data["heldout_rule"]["urdu_exclude_digests"],
                        "overlap_hits": {f: v["hits"] for f, v in overlap["files"].items()},
                        "test_ur_docs": data["heldout"]["test_ur"]["docs"],
                        "urdu_min_order": data["heldout_rule"]["urdu_min_order"]},
        },
        "curves": curve,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = build(args.results, args.runs_dir, args.run, args.ppl_dir)
    out = args.out or args.results / "cpt2.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    r, p = result["run"], result["test_ppl"]
    log.info("%s: %d steps, %.1f h; test PPL Urdu %.2f (base %.2f, cpt-u75 %.2f), English %.2f (base %.2f); "
             "English val PPL at worst %+.1f%% (step %d)", r["name"], r["steps"], r["runtime_hours"],
             p[args.run]["test_ppl"]["ur"], p["base"]["test_ppl"]["ur"], p["cpt-u75"]["test_ppl"]["ur"],
             p[args.run]["test_ppl"]["en"], p["base"]["test_ppl"]["en"], 100 * r["val_en_worst"]["change"],
             r["val_en_worst"]["step"])
    log.info("wrote %s", out)
    return result


if __name__ == "__main__":
    main()
