"""Step 10: the Q2 answer (does CPT then SFT beat SFT alone?) and the final table of every model.

    python eval/q2.py                       # results/ + runs/cpt-sft, runs/sft-direct -> results/q2.json

Reads, all written by scripts:
    results/ppl/<model>.json          fp32 test perplexity, Urdu (A1 test.txt) and English (held-out FineWeb)
    results/judge/*.jsonl             the judge's judgments; results/judge_scores.json must be their current summary
    results/auto_metrics.json         language consistency, script buckets, replies that hit the limit, chrF++
    results/generations/*.meta.json   how the replies were made
    runs/<run>/config.json, metrics.json, log.jsonl   the two SFT runs (train/sft.py, fetched from Kaggle)

Writes results/q2.json:
    models      per model (base, instruct, cpt-u75, cpt-sft, sft-direct): test PPL and its change against base, the
                judge's scores per cell, hallucination rate with and without translation, language consistency,
                replies that hit the token limit, chrF++
    comparison  cpt-sft against sft-direct: PPL change, the judge's paired per-item difference in overall score
                (mean, 95% bootstrap interval, items better/worse, sign test), the judge's pairwise verdicts,
                language consistency and chrF++ differences
    sft         per run: steps, tokens, losses, time, and the loss curves
    control     what differs between the two runs and between the four models' replies; the script stops if the
                runs differ in more than the start model (CLAUDE.md rule 3), if the replies were made differently,
                if the perplexities were measured on different text, or if judge_scores.json is stale

The hallucination rate is also given without translation: the judge flagged every translation reply of every
model (decisions, "Kaggle session5"), and its flag was not checked against human ratings.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import judge  # noqa: E402

log = logging.getLogger("q2")

FIRST, SECOND = "cpt-sft", "sft-direct"          # Q2: CPT then SFT, against SFT alone
RUNS = (FIRST, SECOND)
CPT = "cpt-u75"                                  # the CPT checkpoint cpt-sft starts from (results/q1.json)
REFERENCES = ("base", "instruct")
CHAT_MODELS = (*REFERENCES, *RUNS)               # the models with replies and judgments
PPL_MODELS = (*REFERENCES, CPT, *RUNS)
LANGS = ("ur", "en")
# Arguments that may differ between the two SFT runs: the start model and the run's name.
VARYING = {"model", "revision", "run_name"}
CELLS = ("all", "ur", "en", "qa", "summarization", "translation", "qa/ur", "qa/en", "summarization/ur",
         "summarization/en", "translation/ur", "translation/en")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "q2.json")
    return p.parse_args(argv)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- perplexity

def perplexities(ppl_dir: Path) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Test PPL per model and language, and the sha256 of each language's test text (the same for every model)."""
    out: dict[str, dict[str, float]] = {}
    shas: dict[str, set[str]] = {lang: set() for lang in LANGS}
    for name in PPL_MODELS:
        data = read_json(ppl_dir / f"{name}.json")
        if data.get("split", "test") != "test":
            raise SystemExit(f"{name}: perplexity on split {data['split']!r}, not test")
        out[name] = {lang: data["languages"][lang]["ppl"] for lang in LANGS}
        for lang in LANGS:
            if "sha256" in data["languages"][lang]:
                shas[lang].add(data["languages"][lang]["sha256"])
    for lang, found in shas.items():
        if len(found) > 1:
            raise SystemExit(f"{lang} perplexities were measured on different text: {sorted(found)}")
    return out, {lang: next(iter(found)) for lang, found in shas.items() if found}


def change(new: float, old: float) -> float:
    return new / old - 1


# ---------------------------------------------------------------- judge

def check_summary(results: Path) -> dict[str, Any]:
    """judge_scores.json, after checking it is the summary of the judgments in results/judge as they are now."""
    stored = read_json(results / "judge_scores.json")
    fresh = json.loads(json.dumps(judge.summary(results / "judge")))
    if stored != fresh:
        raise SystemExit("results/judge_scores.json is not the summary of results/judge/*.jsonl: "
                         "run python eval/judge.py summarize first")
    return stored


def paired(point: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    """Per cell, the items both models have a verdict for: a's overall minus b's, its mean and 95% bootstrap
    interval, how many items each model scored higher, and the sign test of those counts."""
    scores: dict[str, dict[str, dict[str, Any]]] = {a: {}, b: {}}
    for r in point:
        model = r["models"][0]
        if model in scores and r["parsed"] is not None:
            scores[model][r["id"]] = r
    out: dict[str, Any] = {}
    for iid in sorted(set(scores[a]) & set(scores[b])):
        ra = scores[a][iid]
        diff = ra["parsed"]["overall"] - scores[b][iid]["parsed"]["overall"]
        for cell in judge.cell_keys(ra):
            out.setdefault(cell, []).append(diff)
    result: dict[str, Any] = {}
    for cell, diffs in out.items():
        better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        result[cell] = {"n": len(diffs), "mean_difference": round(statistics.fmean(diffs), 4),
                        "ci95": judge.bootstrap_ci(diffs), f"{a}_higher": better, f"{b}_higher": worse,
                        "same": len(diffs) - better - worse, "sign_test_p": judge.sign_test(better, worse)}
    return result


def hallucination(point: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rows = [r["parsed"] for r in point if r["models"][0] == model and r["parsed"] is not None]
    rest = [r["parsed"] for r in point if r["models"][0] == model and r["parsed"] is not None
            and r["task"] != "translation"]

    def rate(xs: list[dict[str, Any]]) -> float | None:
        return round(sum(x["hallucination"] for x in xs) / len(xs), 4) if xs else None

    return {"all": rate(rows), "n": len(rows), "without_translation": rate(rest), "n_without_translation": len(rest)}


# ---------------------------------------------------------------- SFT runs

def curves(log_path: Path) -> list[dict[str, Any]]:
    """One row per logged step: train loss where logged, val loss per language where evaluated."""
    by_step: dict[int, dict[str, Any]] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        row = by_step.setdefault(int(r["step"]), {"step": int(r["step"])})
        if "loss" in r:
            row["train_loss"] = float(r["loss"])
        for lang in LANGS:
            if f"eval_{lang}_loss" in r:
                row[f"val_{lang}_loss"] = float(r[f"eval_{lang}_loss"])
    return [by_step[s] for s in sorted(by_step)]


def sft_runs(runs_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(run summaries, loss curves, control) for the two SFT runs; stops if they differ in more than the start
    model."""
    configs = {run: read_json(runs_dir / run / "config.json") for run in RUNS}
    keys = sorted({k for c in configs.values() for k in c["args"]})
    differing = [k for k in keys if len({json.dumps(c["args"].get(k)) for c in configs.values()}) > 1]
    if set(differing) - VARYING:
        raise SystemExit(f"Q2 runs differ in more than the start model: {sorted(set(differing) - VARYING)}")
    for part in ("data", "tokens", "derived"):
        if len({json.dumps(c.get(part), sort_keys=True) for c in configs.values()}) > 1:
            raise SystemExit(f"Q2 runs differ in their {part} record")
    runs, run_curves = {}, {}
    for run in RUNS:
        m = read_json(runs_dir / run / "metrics.json")
        runs[run] = {
            "start_model": m["start_model"], "steps": m["steps"], "epochs": m["epochs"],
            "train_tokens_seen": m["train_input_tokens_seen"], "train_loss_mean": m["train_loss_mean"],
            "final_val_loss": {lang: m["final_eval"][f"eval_{lang}_loss"] for lang in LANGS},
            "train_tokens_per_second": m["train_tokens_per_second"], "runtime_hours": m["runtime_seconds"] / 3600,
            "precision": configs[run]["derived"]["precision"],
        }
        run_curves[run] = curves(runs_dir / run / "log.jsonl")
    fixed = {k: v for k, v in configs[FIRST]["args"].items() if k not in VARYING and k not in ("data_dir", "out_dir")}
    control = {"differing_args": differing, "start_models": {run: configs[run]["args"]["model"] for run in RUNS},
               "fixed_args": fixed, "same_data_sha256": configs[FIRST]["data"]["sha256"]}
    return runs, run_curves, control


def generation_control(gen_dir: Path) -> dict[str, Any]:
    """The decoding settings and prompt file of the replies; stops if they differ between models. Each model gets
    its own chat template's default system prompt (Instruct's names Qwen), so only the two Q2 models must match."""
    metas = {m: read_json(gen_dir / f"{m}.meta.json") for m in CHAT_MODELS}
    for part in ("decoding", "prompts"):
        if len({json.dumps(meta.get(part), sort_keys=True) for meta in metas.values()}) > 1:
            raise SystemExit(f"the replies were made with different {part}: rerun eval/generate.py")
    if metas[FIRST]["system_prompt"] != metas[SECOND]["system_prompt"]:
        raise SystemExit(f"{FIRST} and {SECOND} replied under different system prompts")
    return {"decoding": metas[FIRST]["decoding"], "prompts": metas[FIRST]["prompts"],
            "system_prompts": {m: meta["system_prompt"] for m, meta in metas.items()}}


# ---------------------------------------------------------------- the table

def build(results: Path, runs_dir: Path) -> dict[str, Any]:
    ppl, ppl_sha = perplexities(results / "ppl")
    scores = check_summary(results)
    point, _, _, _ = judge.load_judgments(results / "judge")
    auto = read_json(results / "auto_metrics.json")
    runs, run_curves, control = sft_runs(runs_dir)
    control["replies"] = generation_control(results / "generations")
    control["ppl_test_sha256"] = ppl_sha
    control["judge"] = {"model": scores["judge"], "prompt_version": scores["prompt_version"]}

    base = ppl["base"]
    models: dict[str, Any] = {}
    for name in PPL_MODELS:
        entry: dict[str, Any] = {"test_ppl": ppl[name],
                                 "test_ppl_change": {lang: change(ppl[name][lang], base[lang]) for lang in LANGS}}
        if name in CHAT_MODELS:
            judged = scores["pointwise"][name]
            am = auto["models"][name]
            entry["judge"] = {cell: judged[cell] for cell in CELLS if cell in judged}
            entry["hallucination"] = hallucination(point, name)
            entry["in_language_rate"] = {cell: am["language"][cell]["in_language_rate"]
                                         for cell in ("all", *LANGS)}
            entry["script_buckets"] = am["language"]["all"]["buckets"]
            entry["hit_token_limit"] = {cell: am["finish"][cell]["length"] for cell in ("all", *LANGS)}
            entry["chrf++"] = {cell: v["chrf++"] for cell, v in am["chrf"].items()}
        models[name] = entry

    a, b = models[FIRST], models[SECOND]
    comparison = {
        "first": FIRST, "second": SECOND,
        "test_ppl_change": {lang: change(a["test_ppl"][lang], b["test_ppl"][lang]) for lang in LANGS},
        "judge_overall_paired": paired(point, FIRST, SECOND),
        "judge_pairwise": scores["pairwise"].get(f"{FIRST} vs {SECOND}", {}).get("cells"),
        "in_language_rate_difference": {cell: round(a["in_language_rate"][cell] - b["in_language_rate"][cell], 4)
                                        for cell in a["in_language_rate"]},
        "chrf++_difference": {cell: round(a["chrf++"][cell] - b["chrf++"][cell], 2) for cell in a["chrf++"]},
    }
    if not comparison["judge_pairwise"]:
        raise SystemExit(f"no pairwise judgments of {FIRST} vs {SECOND} in results/judge")
    return {
        "question": "Q2: does CPT then SFT beat SFT alone?",
        "design": f"{FIRST} (SFT from the CPT checkpoint {CPT}) against {SECOND} (SFT from base): the same SFT data, "
                  "settings and seed; only the start model differs",
        "measures": {
            "ppl": "fp32 perplexity on the held-out test streams (A1 test.txt; FineWeb test), eval/perplexity.py",
            "judge": f"{scores['judge']}, prompt {scores['prompt_version']}: pointwise 1-5 accuracy, fluency and "
                     "instruction following (overall = their mean) and a hallucination flag; pairwise in both "
                     "orders; eval/judge.py, results/judge_scores.json",
            "auto": "language consistency and chrF++ from eval/auto_metrics.py, results/auto_metrics.json",
        },
        "models": models,
        "comparison": comparison,
        "sft": runs,
        "control": control,
        "curves": run_curves,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from train.runinfo import write_json
    result = build(args.results, args.runs_dir)
    write_json(args.out, result)
    for name, m in result["models"].items():
        line = f"{name}: PPL Urdu {m['test_ppl']['ur']:.2f}, English {m['test_ppl']['en']:.2f}"
        if "judge" in m:
            j = m["judge"]
            line += (f"; judge all {j['all']['overall']:.2f}, Urdu {j['ur']['overall']:.2f}, "
                     f"English {j['en']['overall']:.2f}; in language {m['in_language_rate']['all']:.2f}")
        log.info(line)
    c = result["comparison"]
    for cell in ("all", "ur", "en"):
        p = c["judge_overall_paired"][cell]
        w = c["judge_pairwise"][cell]
        log.info("%s vs %s, %s: paired difference %+.3f %s (p %s); pairwise %d-%d-%d (p %s)", FIRST, SECOND, cell,
                 p["mean_difference"], p["ci95"], p["sign_test_p"], w["wins"], w["ties"], w["losses"],
                 w["sign_test_p"])
    return result


if __name__ == "__main__":
    main()
