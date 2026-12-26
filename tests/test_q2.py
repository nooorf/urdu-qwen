"""Tests for eval/q2.py: the Q2 table, the paired judge comparison and the checks that stop it, on fake results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import judge, q2

ARGS = {"model": "x/cpt-u75/merged", "revision": "", "run_name": "cpt-sft", "seed": 1337, "lr": 2e-4,
        "data_dir": "x", "out_dir": "r", "epochs": 2.0}
JUDGE = "fake-judge|4bit|fp32"
ITEMS = [("qa-ur-1", "qa", "ur"), ("qa-en-1", "qa", "en"), ("tr-ur-1", "translation", "ur"),
         ("tr-en-1", "translation", "en")]
# overall score per model and item (every criterion gets the same score, so overall = that score)
SCORES = {"base": [1, 3, 1, 2], "instruct": [1, 4, 1, 3], "cpt-sft": [4, 4, 3, 3], "sft-direct": [3, 4, 2, 4]}


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def pointwise_raw(score: int, hallucination: bool) -> str:
    return (f"Rationale: x\nAccuracy: {score}\nFluency: {score}\nInstructions: {score}\n"
            f"Hallucination: {'yes' if hallucination else 'no'}")


def fake(tmp: Path) -> tuple[Path, Path]:
    results, runs_dir = tmp / "results", tmp / "runs"
    ppl = {"base": (13.2, 20.8), "instruct": (14.2, 22.1), "cpt-u75": (5.1, 20.8), "cpt-sft": (5.8, 23.3),
           "sft-direct": (8.4, 23.6)}
    for name, (ur, en) in ppl.items():
        write(results / "ppl" / f"{name}.json", {"split": "test", "languages": {
            "ur": {"ppl": ur, "sha256": "u"}, "en": {"ppl": en, "sha256": "e"}}})
    point = []
    for model, scores in SCORES.items():
        for (iid, task, lang), score in zip(ITEMS, scores):
            raw = pointwise_raw(score, hallucination=task == "translation" or model == "base")
            point.append({"mode": "pointwise", "models": [model], "id": iid, "task": task, "lang": lang,
                          "judge": JUDGE, "prompt_version": "v1", "time": 1.0, "raw": raw, "parsed": None})
    write_jsonl(results / "judge" / "pointwise.jsonl", point)
    pair = []
    for iid, task, lang in ITEMS:
        for shown, raw in ((["cpt-sft", "sft-direct"], "Winner: Answer A"), (["sft-direct", "cpt-sft"], "Winner: B")):
            pair.append({"mode": "pairwise", "models": shown, "pair": ["cpt-sft", "sft-direct"], "id": iid,
                         "task": task, "lang": lang, "judge": JUDGE, "prompt_version": "v1", "time": 1.0,
                         "raw": raw, "parsed": None})
    write_jsonl(results / "judge" / "pairwise.jsonl", pair)
    judge.main(["summarize", "--out-dir", str(results / "judge"), "--summary", str(results / "judge_scores.json")])
    cells = ("all", "ur", "en")
    auto = {"models": {m: {"language": {c: {"in_language_rate": 1.0 if m in q2.RUNS else 0.5,
                                            "buckets": {"ur": 2, "en": 2}} for c in cells},
                           "finish": {c: {"length": 0 if m in q2.RUNS else 1} for c in cells},
                           "chrf": {"translation/ur": {"chrf++": 15.0 if m == "cpt-sft" else 10.0, "n": 1}}} for m in q2.CHAT_MODELS}}
    write(results / "auto_metrics.json", auto)
    for m in q2.CHAT_MODELS:
        write(results / "generations" / f"{m}.meta.json", {
            "system_prompt": "You are Qwen." if m == "instruct" else "You are a helpful assistant.",
            "decoding": {"do_sample": False, "max_new_tokens": 512}, "prompts": {"sha256": "p", "n": 4}})
    for run in q2.RUNS:
        args = {**ARGS, "run_name": run} | ({"model": "Qwen/Qwen2.5-0.5B", "revision": "abc"}
                                            if run == "sft-direct" else {})
        write(runs_dir / run / "config.json", {"args": args, "derived": {"precision": "fp16"},
                                               "data": {"sha256": {"train.jsonl": "t"}}, "tokens": {"train": 10}})
        write(runs_dir / run / "metrics.json", {
            "start_model": args["model"], "steps": 2, "epochs": 2.0, "train_input_tokens_seen": 100,
            "train_loss_mean": 1.2, "final_eval": {"eval_ur_loss": 1.0, "eval_en_loss": 1.4},
            "train_tokens_per_second": 10.0, "runtime_seconds": 7200})
        lines = [{"step": 0, "eval_ur_loss": 1.8}, {"step": 0, "eval_en_loss": 2.1}, {"step": 1, "loss": 1.5},
                 {"step": 2, "loss": 1.2}, {"step": 2, "eval_ur_loss": 1.0}, {"step": 2, "eval_en_loss": 1.4}]
        write_jsonl(runs_dir / run / "log.jsonl", lines)
    return results, runs_dir


def test_q2_table(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    out = tmp_path / "q2.json"
    result = q2.main(["--results", str(results), "--runs-dir", str(runs_dir), "--out", str(out)])
    assert json.loads(out.read_text()) == json.loads(json.dumps(result))
    models = result["models"]
    assert set(models) == set(q2.PPL_MODELS) and "judge" not in models["cpt-u75"]
    assert models["cpt-sft"]["test_ppl_change"]["ur"] == pytest.approx(5.8 / 13.2 - 1)
    assert models["cpt-sft"]["judge"]["ur"]["overall"] == pytest.approx(3.5)
    # the judge flags every translation: the rate without translation leaves them out
    assert models["cpt-sft"]["hallucination"] == {"all": 0.5, "n": 4, "without_translation": 0.0,
                                                  "n_without_translation": 2}
    assert models["base"]["hallucination"]["without_translation"] == 1.0
    c = result["comparison"]
    assert c["test_ppl_change"]["ur"] == pytest.approx(5.8 / 8.4 - 1)
    paired = c["judge_overall_paired"]
    assert paired["all"]["n"] == 4 and paired["all"]["mean_difference"] == pytest.approx(0.25)
    assert (paired["all"]["cpt-sft_higher"], paired["all"]["sft-direct_higher"], paired["all"]["same"]) == (2, 1, 1)
    assert paired["ur"]["mean_difference"] == pytest.approx(1.0) and paired["ur"]["sign_test_p"] == 0.5
    # "Winner: Answer A" with cpt-sft shown first and "Winner: B" with it second: cpt-sft wins every item
    assert c["judge_pairwise"]["all"]["wins"] == 4 and c["judge_pairwise"]["all"]["incomplete"] == 0
    assert c["chrf++_difference"]["translation/ur"] == 5.0
    assert result["control"]["differing_args"] == ["model", "revision", "run_name"]
    assert "seed" in result["control"]["fixed_args"] and "model" not in result["control"]["fixed_args"]
    assert result["control"]["replies"]["system_prompts"]["instruct"] == "You are Qwen."
    assert result["curves"]["cpt-sft"][-1] == {"step": 2, "train_loss": 1.2, "val_ur_loss": 1.0, "val_en_loss": 1.4}
    assert result["question"] == "Q2: does CPT then SFT beat SFT alone?"
    assert result["sft"]["sft-direct"]["runtime_hours"] == 2.0


def test_runs_that_differ_in_more_than_the_start_model_are_refused(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    cfg = json.loads((runs_dir / "sft-direct" / "config.json").read_text())
    cfg["args"]["seed"] = 7
    write(runs_dir / "sft-direct" / "config.json", cfg)
    with pytest.raises(SystemExit, match="seed"):
        q2.build(results, runs_dir)


def test_runs_on_different_data_are_refused(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    cfg = json.loads((runs_dir / "sft-direct" / "config.json").read_text())
    cfg["data"]["sha256"]["train.jsonl"] = "other"
    write(runs_dir / "sft-direct" / "config.json", cfg)
    with pytest.raises(SystemExit, match="data"):
        q2.build(results, runs_dir)


def data_only(runs_dir: Path) -> None:
    """Make the two fake runs a comparison of two SFT data mixes from one start model."""
    for run, folder, sha, steps in (("cpt-sft", "x", "t", 10), ("sft-direct", "y", "other", 12)):
        cfg = json.loads((runs_dir / run / "config.json").read_text())
        cfg["args"] |= {"model": "x/cpt-u75/merged", "revision": "", "data_dir": folder}
        cfg["data"]["sha256"]["train.jsonl"] = sha
        cfg["tokens"]["train"] = steps * 10
        cfg["derived"] |= {"total_steps": steps, "warmup_steps": 1}
        write(runs_dir / run / "config.json", cfg)


def test_runs_on_different_data_from_one_start_model(tmp_path: Path) -> None:
    """--varies data: the data (and what follows from its size) may differ; the start model and settings may not."""
    results, runs_dir = fake(tmp_path)
    data_only(runs_dir)
    with pytest.raises(SystemExit, match="data_dir"):                          # not allowed in the default Q2 mode
        q2.build(results, runs_dir)
    result = q2.build(results, runs_dir, q2.Setup(varies="data"))
    control = result["control"]
    assert control["varies"] == "data" and control["differing_args"] == ["data_dir", "run_name"]
    assert control["fixed_args"]["model"] == "x/cpt-u75/merged" and "data_dir" not in control["fixed_args"]
    assert control["data_sha256"] == {"cpt-sft": {"train.jsonl": "t"}, "sft-direct": {"train.jsonl": "other"}}
    assert "same_data_sha256" not in control and "only the SFT data differs" in result["design"]
    assert result["comparison"]["judge_overall_paired"]["all"]["mean_difference"] == pytest.approx(0.25)


def test_runs_on_different_data_must_share_the_start_model_and_settings(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    data_only(runs_dir)
    cfg = json.loads((runs_dir / "sft-direct" / "config.json").read_text())
    with pytest.raises(SystemExit, match="model"):
        write(runs_dir / "sft-direct" / "config.json", {**cfg, "args": {**cfg["args"], "model": "Qwen/Qwen2.5-0.5B"}})
        q2.build(results, runs_dir, q2.Setup(varies="data"))
    with pytest.raises(SystemExit, match="derived"):
        write(runs_dir / "sft-direct" / "config.json", {**cfg, "derived": {**cfg["derived"], "precision": "fp32"}})
        q2.build(results, runs_dir, q2.Setup(varies="data"))
    write(runs_dir / "sft-direct" / "config.json", cfg)
    out = tmp_path / "q2_data.json"
    result = q2.main(["--results", str(results), "--runs-dir", str(runs_dir), "--out", str(out), "--varies", "data"])
    assert json.loads(out.read_text())["control"]["varies"] == "data" == result["control"]["varies"]


def test_two_cpt_checkpoints_under_the_same_sft(tmp_path: Path) -> None:
    """The second run may start from another CPT checkpoint: the question then names both start models."""
    results, runs_dir = fake(tmp_path)
    cfg = json.loads((runs_dir / "sft-direct" / "config.json").read_text())
    cfg["args"] |= {"model": "x/cpt-small/merged", "revision": ""}
    write(runs_dir / "sft-direct" / "config.json", cfg)
    result = q2.build(results, runs_dir)
    assert result["question"] == "given the same SFT, does starting from cpt-u75 beat starting from cpt-small?"
    assert result["control"]["differing_args"] == ["model", "run_name"]


def test_a_stale_judge_summary_is_refused(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    path = results / "judge" / "pointwise.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["raw"] = pointwise_raw(5, False)
    write_jsonl(path, rows)
    with pytest.raises(SystemExit, match="judge_scores.json"):
        q2.build(results, runs_dir)


def test_perplexity_on_different_text_is_refused(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    write(results / "ppl" / "sft-direct.json", {"split": "test", "languages": {
        "ur": {"ppl": 8.4, "sha256": "other"}, "en": {"ppl": 23.6, "sha256": "e"}}})
    with pytest.raises(SystemExit, match="different text"):
        q2.build(results, runs_dir)


def test_a_perplexity_not_measured_is_null(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    for name in ("cpt-sft", "sft-direct"):                                       # English only, as for v2/v3 on the VM
        data = json.loads((results / "ppl" / f"{name}.json").read_text())
        del data["languages"]["ur"]
        write(results / "ppl" / f"{name}.json", data)
    result = q2.build(results, runs_dir)
    m = result["models"]["cpt-sft"]
    assert m["test_ppl"]["ur"] is None and m["test_ppl_change"]["ur"] is None
    assert m["test_ppl"]["en"] == 23.3 and m["test_ppl_change"]["en"] == pytest.approx(23.3 / 20.8 - 1)
    assert result["comparison"]["test_ppl_change"]["ur"] is None
    assert result["control"]["ppl_test_sha256"] == {"ur": "u", "en": "e"}       # the models that have Urdu still agree


def test_perplexities_from_another_folder(tmp_path: Path) -> None:
    """--ppl-dir: perplexities measured on other held-out text (the rebuilt A1 corpus) replace results/ppl's."""
    results, runs_dir = fake(tmp_path)
    other = tmp_path / "ppl_rebuild"
    for path in (results / "ppl").glob("*.json"):
        data = json.loads(path.read_text())
        data["languages"]["ur"] = {"ppl": data["languages"]["ur"]["ppl"] * 2, "sha256": "rebuilt"}
        write(other / path.name, data)
    plain, moved = q2.build(results, runs_dir), q2.build(results, runs_dir, ppl_dir=other)
    assert moved["models"]["base"]["test_ppl"]["ur"] == 2 * plain["models"]["base"]["test_ppl"]["ur"]
    assert moved["control"]["ppl_test_sha256"] == {"ur": "rebuilt", "en": "e"} and moved["control"]["ppl_dir"] == "ppl_rebuild"
    assert plain["control"]["ppl_dir"] == "ppl"
    assert moved["comparison"]["test_ppl_change"]["ur"] == pytest.approx(plain["comparison"]["test_ppl_change"]["ur"])


def test_replies_with_different_decoding_are_refused(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    write(results / "generations" / "base.meta.json", {
        "system_prompt": "You are a helpful assistant.", "decoding": {"do_sample": True},
        "prompts": {"sha256": "p", "n": 4}})
    with pytest.raises(SystemExit, match="decoding"):
        q2.build(results, runs_dir)


def test_any_pair_of_runs(tmp_path: Path) -> None:
    results, runs_dir = fake(tmp_path)
    new = {"cpt-sft": "cpt-sft-v2", "sft-direct": "sft-direct-v2"}
    for path in sorted([*results.rglob("*"), *runs_dir.rglob("*")], key=lambda p: -len(p.parts)):
        if path.is_file():
            text = path.read_text()
            for old, name in new.items():
                text = text.replace(f'"{old}"', f'"{name}"')
            path.write_text(text)
        stem = path.name.split(".")[0]
        if stem in new:
            path.rename(path.with_name(path.name.replace(stem, new[stem], 1)))
    judge.main(["summarize", "--out-dir", str(results / "judge"), "--summary", str(results / "judge_scores.json")])
    out = tmp_path / "q2_v2.json"
    result = q2.main(["--results", str(results), "--runs-dir", str(runs_dir), "--out", str(out),
                      "--first", "cpt-sft-v2", "--second", "sft-direct-v2"])
    assert set(result["models"]) == {"base", "instruct", "cpt-u75", "cpt-sft-v2", "sft-direct-v2"}
    c = result["comparison"]
    assert (c["first"], c["second"]) == ("cpt-sft-v2", "sft-direct-v2")
    assert c["judge_overall_paired"]["all"]["mean_difference"] == pytest.approx(0.25)
    assert c["judge_pairwise"]["all"]["wins"] == 4
    with pytest.raises(FileNotFoundError):                                        # the v1 names are gone
        q2.main(["--results", str(results), "--runs-dir", str(runs_dir), "--out", str(out)])
