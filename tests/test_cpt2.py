"""Tests for eval/cpt2.py: the CPT2 summary and the checks that stop it, on fake runs and results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import cpt2


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fake(tmp: Path) -> tuple[Path, Path]:
    results, runs = tmp / "results", tmp / "runs"
    for name, (ur, en) in {"base": (12.0, 20.0), "instruct": (13.0, 21.0), "cpt-u75": (5.0, 20.0),
                           "cpt2-u75": (3.0, 20.5)}.items():
        write(results / "ppl_rebuild" / f"{name}.json", {"split": "test", "languages": {
            "ur": {"ppl": ur, "sha256": "u"}, "en": {"ppl": en, "sha256": "e"}}})
    write(results / "cpt2_data.json", {
        "budget": 1000, "urdu_sample": {"keep_below": 0.5, "read": 100},
        "mixes": {"u75": {"urdu_share": 0.75, "tokens": 1000, "urdu": {"docs": 40}, "english": {"docs": 9}}},
        "heldout": {"test_ur": {"sha256": "u", "docs": 30}, "test_en": {"sha256": "e", "docs": 20}},
        "heldout_rule": {"urdu_exclude_digests": 2, "urdu_min_order": 0.0}})
    write(results / "a1_rebuild.json", {"exact_sources": ["wiki_ur"], "differing_sources": [],
                                        "missing_sources": {"own_scrape": {}}, "splits": {"train": {"docs": 100}}})
    write(results / "heldout_overlap.json", {"files": {"val.txt": {"hits": 1}, "test.txt": {"hits": 1}}})
    run = runs / "cpt2-u75"
    write(run / "config.json", {
        "args": {"model": "Qwen/Qwen2.5-0.5B", "revision": "r", "mode": "full", "lr": 5e-5, "weight_decay": 0.0,
                 "global_batch_tokens": 64, "seq_len": 16, "seed": 1337, "mix": "u75"},
        "derived": {"warmup_steps": 1, "precision": "bf16", "parameters": {"trainable": 10}}})
    write(run / "metrics.json", {"steps": 3, "train_tokens": 192, "runtime_seconds": 7200,
                                 "train_tokens_per_second": 10.0, "peak_gpu_memory_gb": 16.0,
                                 "final_eval": {"eval_ur_ppl": 3.5, "eval_en_ppl": 21.0}})
    lines = [{"step": 0, "eval_ur_ppl": 13.0}, {"step": 0, "eval_en_ppl": 20.0}, {"step": 1, "loss": 2.5},
             {"step": 2, "eval_ur_ppl": 4.0}, {"step": 2, "eval_en_ppl": 22.4}, {"step": 3, "loss": 1.9},
             {"step": 3, "eval_ur_ppl": 3.5}, {"step": 3, "eval_en_ppl": 21.0}]
    (run / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return results, runs


def test_cpt2_summary(tmp_path: Path) -> None:
    results, runs = fake(tmp_path)
    out = tmp_path / "cpt2.json"
    result = cpt2.main(["--results", str(results), "--runs-dir", str(runs), "--out", str(out)])
    assert json.loads(out.read_text()) == json.loads(json.dumps(result))
    r = result["run"]
    assert r["mode"] == "full" and r["runtime_hours"] == 2.0 and r["val_ppl_start"] == {"ur": 13.0, "en": 20.0}
    # English validation PPL at its worst: step 2, 12% over the start, though it ends 5% over
    assert r["val_en_worst"]["step"] == 2 and r["val_en_worst"]["change"] == pytest.approx(0.12)
    p = result["test_ppl"]
    assert p["cpt2-u75"]["test_ppl_change"]["ur"] == pytest.approx(3.0 / 12.0 - 1)
    assert p["cpt-u75"]["test_ppl"]["ur"] == 5.0 and p["base"]["test_ppl_change"]["en"] == 0.0
    d = result["data"]
    assert d["urdu"] == {"tokens": 750, "docs": 40, "sample_keep_below": 0.5} and d["english"]["tokens"] == 250
    assert d["corpus"]["missing_sources"] == ["own_scrape"] and d["heldout"]["excluded_docs"] == 2
    assert result["curves"][-1] == {"step": 3, "train_loss": 1.9, "val_ur_ppl": 3.5, "val_en_ppl": 21.0}


def test_perplexities_on_different_text_are_refused(tmp_path: Path) -> None:
    results, runs = fake(tmp_path)
    write(results / "ppl_rebuild" / "cpt-u75.json", {"split": "test", "languages": {
        "ur": {"ppl": 5.0, "sha256": "other"}, "en": {"ppl": 20.0, "sha256": "e"}}})
    with pytest.raises(SystemExit, match="different text"):
        cpt2.build(results, runs)


def test_perplexities_on_another_stream_than_the_data_are_refused(tmp_path: Path) -> None:
    results, runs = fake(tmp_path)
    data = json.loads((results / "cpt2_data.json").read_text())
    data["heldout"]["test_ur"]["sha256"] = "old"
    write(results / "cpt2_data.json", data)
    with pytest.raises(SystemExit, match="test stream"):
        cpt2.build(results, runs)
