"""Tests for eval/human_check.py: the blind stratified sample, the form, and the agreement statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import human_check as hc

JUDGE = "fake-judge|4bit|fp32"
TASK_IDS = {"qa": "qa", "summarization": "sum", "translation": "tr"}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def raw(score: int, hall: bool) -> str:
    return f"Rationale: x\nAccuracy: {score}\nFluency: {score}\nInstructions: {score}\nHallucination: {'yes' if hall else 'no'}"


def fake(tmp: Path, per_cell_items: int = 3) -> Path:
    """Prompts, replies and judgments for the four models: per_cell_items items per task x language."""
    prompts, point = [], []
    replies: dict[str, list[dict]] = {m: [] for m in hc.MODELS}
    for task, short in TASK_IDS.items():
        for lang in hc.LANGS:
            for i in range(per_cell_items):
                iid = f"{short}-{lang}-{i}"
                prompts.append({"id": iid, "task": task, "lang": lang, "prompt": f"prompt {iid}",
                                "reference": f"reference {iid}"})
                for m in hc.MODELS:
                    replies[m].append({"id": iid, "output": f"reply of {m} to {iid}"})
                    point.append({"mode": "pointwise", "models": [m], "id": iid, "task": task, "lang": lang,
                                  "judge": JUDGE, "prompt_version": "v1", "time": 1.0,
                                  "raw": raw(1 + i % 5, task == "translation"), "parsed": None})
    point[0]["raw"] = "no verdict here"                    # unparsed: never sampled
    write_jsonl(tmp / "prompts.jsonl", prompts)
    write_jsonl(tmp / "judge" / "pointwise.jsonl", point)
    for m, rows in replies.items():
        write_jsonl(tmp / "gen" / f"{m}.jsonl", rows)
    return tmp


def sample(tmp: Path, *extra: str) -> list[dict]:
    return hc.main(["sample", "--judge-dir", str(tmp / "judge"), "--generations", str(tmp / "gen"),
                    "--prompts", str(tmp / "prompts.jsonl"), "--out-dir", str(tmp / "hc"), *extra])


def test_sample_is_stratified_blind_and_reproducible(tmp_path: Path) -> None:
    fake(tmp_path)
    key = sample(tmp_path)
    assert len(key) == 4 * 3 * 2 * 2 and [k["n"] for k in key] == list(range(1, 49))
    cells: dict[tuple, int] = {}
    for k in key:
        cells[(k["model"], k["task"], k["lang"])] = cells.get((k["model"], k["task"], k["lang"]), 0) + 1
        assert k["judge_scores"] is not None and k["judge"] == JUDGE
    assert len(cells) == 24 and set(cells.values()) == {2}
    assert ("base", "qa-ur-0") not in {(k["model"], k["id"]) for k in key}      # the unparsed judgment
    form = (tmp_path / "hc" / "form.html").read_text(encoding="ascii")
    data = json.loads(form.split('id="data">', 1)[1].split("</script>", 1)[0].replace("<\\/", "</"))
    assert data["sample_sha256"] == hc.sha256_file(tmp_path / "hc" / "sample.jsonl")
    for item in data["items"]:                                                   # blind: no model, no verdict
        assert set(item) == {"n", "task", "lang", "prompt", "reference", "answer"}
    for m in hc.MODELS:
        assert f'"{m}"' not in form
    assert "Accuracy" not in json.dumps(data["items"])
    first = (tmp_path / "hc" / "sample.jsonl").read_text()
    with pytest.raises(SystemExit, match="exists"):
        sample(tmp_path)
    sample(tmp_path, "--force")
    assert (tmp_path / "hc" / "sample.jsonl").read_text() == first


def test_sample_needs_enough_judgments(tmp_path: Path) -> None:
    fake(tmp_path, per_cell_items=1)
    with pytest.raises(SystemExit, match="need 2"):
        sample(tmp_path)


def test_html_survives_a_closing_script_tag_in_a_reply(tmp_path: Path) -> None:
    html = hc.form_html([{"n": 1, "task": "qa", "lang": "en", "prompt": "p", "reference": "r",
                          "answer": "</script><b>x"}], "abc")
    assert html.count("</script>") == 2 and "<\\/script><b>x" in html


def test_statistics() -> None:
    assert hc.ranks([3, 1, 3, 2]) == [3.5, 1.0, 3.5, 2.0]
    assert hc.spearman([1, 2, 3], [10, 20, 30]) == 1.0 and hc.spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert hc.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert hc.weighted_kappa([1, 5, 1, 5], [5, 1, 5, 1]) < 0
    # a worked example: kappa = 1 - sum(w*obs)/sum(w*exp) with quadratic weights over 1..3
    assert hc.weighted_kappa([1, 2, 3, 3], [1, 3, 3, 2], categories=(1, 2, 3)) == pytest.approx(1 - 0.125 / 0.34375, abs=1e-4)
    assert hc.cohen_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert hc.cohen_kappa([True, False], [False, True]) == -1.0
    assert hc.cohen_kappa([True, True], [True, True]) is None                     # no variation: undefined


def test_human_scores_validates() -> None:
    ok = {"accuracy": 4, "fluency": 5, "instructions": 3, "hallucination": False}
    assert hc.human_scores(ok)["overall"] == 4.0
    assert hc.human_scores({**ok, "accuracy": 6}) is None
    assert hc.human_scores({**ok, "accuracy": True}) is None
    assert hc.human_scores({k: v for k, v in ok.items() if k != "hallucination"}) is None


def test_score(tmp_path: Path) -> None:
    fake(tmp_path)
    key = sample(tmp_path)
    sha = hc.sha256_file(tmp_path / "hc" / "sample.jsonl")
    ratings = {}
    for k in key[:-2]:                                     # the last two left unrated
        j = k["judge_scores"]
        human = j["accuracy"] if k["lang"] == "en" else max(1, j["accuracy"] - 1)   # agrees on English only
        ratings[str(k["n"])] = {"accuracy": human, "fluency": human, "instructions": human,
                                "hallucination": k["task"] == "translation" and k["lang"] == "en"}
    ratings[str(key[0]["n"])]["note"] = "odd reply"
    path = tmp_path / "hc" / "ratings.json"
    path.write_text(json.dumps({"sample_sha256": sha, "ratings": ratings}))
    out = tmp_path / "agree.json"
    res = hc.main(["score", "--sample", str(tmp_path / "hc" / "sample.jsonl"), "--ratings", str(path),
                   "--out", str(out)])
    assert json.loads(out.read_text()) == json.loads(json.dumps(res))
    assert res["rated"] == 46 and res["sample_size"] == 48 and res["unrated"] == [47, 48]
    en = res["cells"]["en"]
    assert en["accuracy"]["exact"] == 1.0 and en["accuracy"]["weighted_kappa"] == 1.0
    assert en["overall"]["judge_minus_human"] == 0.0
    assert res["cells"]["ur"]["overall"]["judge_minus_human"] > 0              # the judge more lenient on Urdu
    # the judge flags every translation; the human only the English ones
    tr = res["cells"]["translation"]["hallucination"]
    assert tr["judge_yes_rate"] == 1.0 and 0 < tr["human_yes_rate"] < 1
    assert res["cells"]["without_translation"]["hallucination"]["agreement"] == 1.0
    assert res["notes"] == {str(key[0]["n"]): "odd reply"}
    assert set(res["per_model"]) == set(hc.MODELS)


def test_score_refuses_ratings_of_another_sample(tmp_path: Path) -> None:
    fake(tmp_path)
    sample(tmp_path)
    path = tmp_path / "hc" / "ratings.json"
    path.write_text(json.dumps({"sample_sha256": "other", "ratings": {}}))
    with pytest.raises(SystemExit, match="different sample"):
        hc.main(["score", "--sample", str(tmp_path / "hc" / "sample.jsonl"), "--ratings", str(path),
                 "--out", str(tmp_path / "a.json")])
