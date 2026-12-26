"""Tests for hub/upload_cpt2.py: staging and the model card (fake weights, the committed results/), and the push's
refusals (a fake Hub API; nothing is uploaded)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

from hub import upload, upload_cpt2  # noqa: E402

CONFIG = {"args": {"lora_r": 64, "lora_alpha": 128, "lora_dropout": 0.05, "lora_targets": ["q_proj", "v_proj"],
                   "epochs": 1.0, "global_batch": 64, "lr": 0.0002, "max_length": 1024, "seed": 1337}}


def fake_runs(tmp: Path) -> Path:
    runs = tmp / "runs"
    (runs / upload_cpt2.RUN / "merged").mkdir(parents=True)
    (runs / upload_cpt2.RUN / "config.json").write_text(json.dumps(CONFIG))
    for name in upload.MERGED_FILES:
        (runs / upload_cpt2.RUN / "merged" / name).write_text(f"fake {name}")
    return runs


def stage(tmp: Path, results: Path = RESULTS) -> dict:
    return upload_cpt2.main(["stage", "--user", "someone", "--runs-dir", str(fake_runs(tmp)), "--results",
                             str(results), "--out", str(tmp / "hub")])


def test_stage_builds_one_repo_with_the_merged_weights(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    rid = f"someone/{upload_cpt2.REPO}"
    assert list(manifest["repos"]) == [rid] and manifest["run"] == upload_cpt2.RUN
    folder = tmp_path / "hub" / upload_cpt2.REPO
    assert {p.name for p in folder.iterdir()} == {*upload.MERGED_FILES, "README.md"}
    assert (folder / "model.safetensors").read_text() == "fake model.safetensors"


def test_the_published_run_is_the_final_model() -> None:
    assert (upload_cpt2.RUN, upload_cpt2.DIRECT_RUN, upload_cpt2.BEFORE_RUN) == ("cpt2-sft-v5", "sft-direct-v5",
                                                                                 "cpt2-sft-v3")
    assert (upload_cpt2.DATA, upload_cpt2.COMPARISON) == ("sft_data_v5", "q2_v5")
    assert upload_cpt2.ROWS[-1][0] == upload_cpt2.RUN


def test_card_takes_its_numbers_from_results(tmp_path: Path) -> None:
    stage(tmp_path)
    card = (tmp_path / "hub" / upload_cpt2.REPO / "README.md").read_text()
    text = " ".join(card.split())
    run = upload_cpt2.RUN
    ppl = json.loads((RESULTS / "ppl_rebuild" / f"{run}.json").read_text())["languages"]
    judge = json.loads((RESULTS / "judge_scores.json").read_text())["pointwise"][run]
    assert (f"| **this model** | {ppl['ur']['ppl']:.2f} | {ppl['en']['ppl']:.2f} | {judge['ur']['overall']:.2f} / "
            f"{judge['other/ur']['overall']:.2f} | {judge['en']['overall']:.2f} / {judge['other/en']['overall']:.2f} |"
            in card)
    comp = json.loads((RESULTS / f"{upload_cpt2.COMPARISON}.json").read_text())["comparison"]
    assert (comp["first"], comp["second"]) == (run, upload_cpt2.DIRECT_RUN)
    assert f"is {comp['judge_overall_paired']['ur']['mean_difference']:+.2f} on Urdu" in text
    assert f"{comp['judge_overall_paired']['other/ur']['mean_difference']:+.2f} on the Urdu prompts that are not" in text
    fact = json.loads((RESULTS / "fact_probe.json").read_text())["models"][run]
    cell = fact["summary"]["chat"]["ur"]["all"]
    assert f"| {cell['correct']} ({cell['chance']:.0f}) |" in card
    assert "research use only" in card and "not checked against human ratings" in card
    assert f"someone/{upload.REPOS['chat']}" in card          # links the first chat model
    assert "{" not in card.split("```")[0]                   # no unfilled template field before the code
    assert "{" not in card.split("```")[-1]                  # nor after it


def test_card_says_what_was_taught_and_what_it_bought(tmp_path: Path) -> None:
    """The SFT data states the eval's nine facts in other wordings: the card says so, and gives the probe's counts
    for the taught facts beside the ones that were not taught."""
    stage(tmp_path)
    text = " ".join((tmp_path / "hub" / upload_cpt2.REPO / "README.md").read_text().split())
    assert "state, in other wordings, the nine facts that 18 of our 72 evaluation prompts ask for" in text
    probe = json.loads((RESULTS / "basics_probe.json").read_text())["models"]
    now, before = (probe[m]["summary"] for m in (upload_cpt2.RUN, upload_cpt2.BEFORE_RUN))
    taught = now["facts"]["taught"]
    assert (f"the model answers {taught['ur']['right']} in Urdu and {taught['en']['right']} in English (the same "
            f"CPT model without these examples: {before['facts']['taught']['ur']['right']} and "
            f"{before['facts']['taught']['en']['right']})") in text
    control = now["facts"]["control"]["ur"]
    assert f"it declined {control['unsure']} and answered {control['wrong']} wrongly" in text
    assert f"{now['facts']['control_taught_answer']['ur']} of those wrong answers repeat the answer" in text
    known = now["unseen"]["known"]
    assert f"of {known['n']} kept-out facts the model before it always answered right, it declined {known['unsure']}" in text
    basics = json.loads((RESULTS / "basics.json").read_text())["facts"]
    assert f"sees it {basics['urdu_exposures']} times in Urdu" in text
    for name in ("basics", "identity", "facts_repeat", "unsure"):                  # every source is in the table
        source = json.loads((RESULTS / "sft_data_v5.json").read_text())["sources"][name]
        assert source["made_by"] in text


def copy_results(tmp: Path) -> Path:
    results = tmp / "results"
    shutil.copytree(RESULTS, results, ignore=shutil.ignore_patterns("generations", "judge"))
    return results


def test_stage_refuses_perplexity_on_other_text(tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    path = results / "ppl_rebuild" / "base.json"
    record = json.loads(path.read_text())
    record["languages"]["ur"]["sha256"] = "old"
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="other text"):
        stage(tmp_path, results)


def test_p_text() -> None:
    assert upload_cpt2.p_text(1e-05) == "< 0.001" and upload_cpt2.p_text(0.0312) == "= 0.031"


def test_stage_refuses_a_probe_that_was_not_rescored(tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    path = results / "basics_probe.json"
    record = json.loads(path.read_text())
    record["models"][upload_cpt2.RUN]["summary"]["eval_replies"] = None
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="not rescored"):
        stage(tmp_path, results)


def test_stage_needs_the_weights(tmp_path: Path) -> None:
    runs = fake_runs(tmp_path)
    (runs / upload_cpt2.RUN / "merged" / "model.safetensors").unlink()
    with pytest.raises(SystemExit, match="model.safetensors is missing"):
        upload_cpt2.main(["stage", "--user", "someone", "--runs-dir", str(runs), "--results", str(RESULTS), "--out",
                          str(tmp_path / "hub")])


class FakeApi:
    def __init__(self, name: str) -> None:
        self.name, self.calls = name, []

    def whoami(self) -> dict[str, Any]:
        return {"name": self.name, "orgs": []}

    def create_repo(self, *args: Any, **kw: Any) -> None:
        self.calls.append(("create_repo", args, kw))

    def upload_folder(self, **kw: Any) -> str:
        self.calls.append(("upload_folder", (), kw))
        return "ok"


def test_push_checks_who_is_logged_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    stage(tmp_path)
    api = FakeApi("someone-else")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    with pytest.raises(SystemExit, match="logged in as someone-else"):
        upload_cpt2.main(["push", "--user", "someone", "--stage", str(tmp_path / "hub")])
    with pytest.raises(SystemExit, match="staged for someone"):
        upload_cpt2.main(["push", "--user", "someone-else", "--stage", str(tmp_path / "hub")])
    assert api.calls == []
    api.name = "someone"
    url = upload_cpt2.main(["push", "--user", "someone", "--stage", str(tmp_path / "hub")])
    assert url == f"https://huggingface.co/someone/{upload_cpt2.REPO}"
    create, put = api.calls
    assert create[1] == (f"someone/{upload_cpt2.REPO}",) and create[2]["private"] is False
    assert put[2]["folder_path"] == str(tmp_path / "hub" / upload_cpt2.REPO)
