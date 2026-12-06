"""Tests for report/build.py: formatting helpers, the script counts, and a full HTML build (no PDF) from the
committed results/ into a temporary folder."""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from report import build  # noqa: E402

URDU = chr(0x0627) + chr(0x0631) + chr(0x062F) + chr(0x0648)            # "Urdu" in Urdu script
GURMUKHI = chr(0x0A2A) + chr(0x0A70) + chr(0x0A1C) + chr(0x0A3E) + chr(0x0A2C) + chr(0x0A40)


def test_pct_never_prints_negative_zero() -> None:
    assert build.pct(-0.00004, 1, sign=True) == "0.0%"
    assert build.pct(-0.00004, 1) == "0.0%"
    assert build.pct(0.137, 1, sign=True) == "+13.7%"
    assert build.pct(-0.589, 1, sign=True) == "-58.9%"
    assert build.pct(0.5) == "50%"


def test_pval() -> None:
    assert build.pval(None) == "-" and build.pval(0.0168) == "0.02"


def test_script_counts_uses_the_main_script_of_urdu_prompted_replies() -> None:
    replies = {"m": {
        "a": {"lang": "ur", "output": f"{URDU} {URDU} ok"},
        "b": {"lang": "ur", "output": f"{GURMUKHI} {GURMUKHI} {URDU}"},
        "c": {"lang": "ur", "output": "The answer is English."},
        "d": {"lang": "ur", "output": "123 ..."},
        "e": {"lang": "en", "output": GURMUKHI},                   # English prompts are not counted
    }}
    assert build.script_counts(replies)["m"] == {"arabic": 1, "latin": 1, "gurmukhi": 1, "devanagari": 0,
                                                 "none": 1}


def test_instruct_phrase_matches_the_counts() -> None:
    def am(total: int, tr: int) -> dict:
        return {"models": {"instruct": {"language": {"ur": {"buckets": {"en": total}},
                                                     "translation/ur": {"buckets": {"en": tr}}}}}}
    assert build.instruct_en_on_tr_ur(am(6, 6)).startswith("all of them")
    assert build.instruct_en_on_tr_ur(am(7, 5)).startswith("5 of them")


def test_render_refuses_a_missing_value(tmp_path: Path) -> None:
    template = tmp_path / "t.html"
    template.write_text("<p>$known and $unknown</p>")
    with pytest.raises(KeyError, match="unknown"):
        build.render(template, {"known": "1"})


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Builds the HTML from a mirror of results/, so the build's results/report_extras.json lands in the mirror."""
    tmp = tmp_path_factory.mktemp("report")
    results = tmp / "results"
    results.mkdir()
    for entry in (ROOT / "results").iterdir():
        if entry.name != "report_extras.json":
            (results / entry.name).symlink_to(entry)
    out = tmp / "out"
    build.main(["--results", str(results), "--out-dir", str(out), "--no-pdf"])
    return out, (out / "report.html").read_text(encoding="utf-8")


def test_build_writes_the_figures_and_the_extras(built: tuple[Path, str]) -> None:
    out, _ = built
    for name in ("cpt_curves", "sft_curves", "judge_scores"):
        svg = (out / "figures" / f"{name}.svg").read_text()
        assert svg.lstrip().startswith("<?xml") and "<svg" in svg
    extras = json.loads((out.parent / "results" / "report_extras.json").read_text())
    counts = extras["urdu_prompt_replies_by_script"]
    assert all(sum(c.values()) == 36 for c in counts.values())   # 36 Urdu prompts per model


def test_report_numbers_come_from_results(built: tuple[Path, str]) -> None:
    _, page = built
    q1 = json.loads((ROOT / "results" / "q1.json").read_text())
    q2 = json.loads((ROOT / "results" / "q2.json").read_text())
    js = json.loads((ROOT / "results" / "judge_scores.json").read_text())
    for model in ("base", "instruct", "sft-direct", "cpt-sft"):
        assert f"{q2['models'][model]['test_ppl']['ur']:.2f}" in page
        assert f"{js['pointwise'][model]['ur']['overall']:.2f}" in page
    for mix in q1["runs"].values():
        assert f"{mix['test_ppl']['ur']:.2f}" in page
    paired = q2["comparison"]["judge_overall_paired"]["ur"]
    assert f"{paired['mean_difference']:+.2f}" in page and f"{paired['ci95'][0]:+.2f}" in page


def test_report_is_complete_and_honest(built: tuple[Path, str]) -> None:
    _, page = built
    assert not re.search(r"\$[a-z_]+", page)                     # every placeholder filled
    assert "-0.0%" not in page and "/kaggle/" not in page
    assert "not checked against human ratings" in page
    for n in range(1, 8):
        assert f"<b>Table {n}.</b>" in page
    for n in range(1, 4):
        assert f"<b>Figure {n}.</b>" in page and f"figures/" in page


def test_examples_quote_the_generations(built: tuple[Path, str]) -> None:
    _, page = built
    for iid, models in build.EXAMPLES.values():
        for m in models:
            gen = json.loads(next(line for line in (ROOT / "results" / "generations" / f"{m}.jsonl")
                                  .read_text(encoding="utf-8").splitlines() if json.loads(line)["id"] == iid))
            start = gen["output"].strip().replace("\n", " ")[:40]
            assert html.escape(start) in page, (iid, m)
