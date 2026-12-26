"""Tests for report/build.py: formatting helpers, the script counts, and a full HTML build (no PDF) from the
committed results/ into a temporary folder."""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from report import build  # noqa: E402

RESULTS = ROOT / "results"
URDU = chr(0x0627) + chr(0x0631) + chr(0x062F) + chr(0x0648)            # "Urdu" in Urdu script
GURMUKHI = chr(0x0A2A) + chr(0x0A70) + chr(0x0A1C) + chr(0x0A3E) + chr(0x0A2C) + chr(0x0A40)


def result(name: str) -> Any:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def test_pct_never_prints_negative_zero() -> None:
    assert build.pct(-0.00004, 1, sign=True) == "0.0%"
    assert build.pct(-0.00004, 1) == "0.0%"
    assert build.pct(0.137, 1, sign=True) == "+13.7%"
    assert build.pct(-0.589, 1, sign=True) == "-58.9%"
    assert build.pct(0.5) == "50%"


def test_pval() -> None:
    assert build.pval(None) == "-" and build.pval(0.0168) == "0.02"
    assert build.pval(0.0001) == "<0.01" and build.pval(0.0051) == "0.01"      # never "0.00"
    assert build.peq(0.0001) == "< 0.01" and build.peq(0.0168) == "= 0.02" and build.peq(None) == "not defined"


def test_rsw_is_right_unsure_wrong() -> None:
    assert build.rsw({"n": 9, "right": 4, "unsure": 3, "wrong": 2}) == "4 / 3 / 2"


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


def test_the_final_models_are_the_v5_pair() -> None:
    assert (build.MAIN, build.DIRECT, build.CPT, build.BEFORE) == ("cpt2-sft-v5", "sft-direct-v5", "cpt2-u75",
                                                                   "cpt2-sft-v3")
    assert build.HISTORY[-1][0] == build.MAIN and build.HISTORY[-1][2] == "q2_v5"
    assert build.FIX_PAIRS["v5"] == ("q2_pairs_v5", build.MAIN, build.BEFORE)
    assert build.MAIN in build.FACT_MODELS and build.MAIN in build.BASICS_MODELS


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Builds the HTML from a mirror of results/, so the build's results/report_extras.json lands in the mirror."""
    tmp = tmp_path_factory.mktemp("report")
    results = tmp / "results"
    results.mkdir()
    for entry in RESULTS.iterdir():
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
    assert set(counts) == set(build.CHAT_MODELS)
    assert all(sum(c.values()) == 36 for c in counts.values())   # 36 Urdu prompts per model


def test_report_numbers_come_from_results(built: tuple[Path, str]) -> None:
    _, page = built
    q1, q2, js = result("q1"), result("q2_v5"), result("judge_scores")
    assert (q2["comparison"]["first"], q2["comparison"]["second"]) == (build.MAIN, build.DIRECT)
    for model in ("base", "instruct", build.CPT, build.DIRECT, build.MAIN):          # Table 5
        p = q2["models"][model]["test_ppl"]
        assert f"<td>{p['ur']:.2f}</td><td>{p['en']:.2f}</td>" in page
    for model in build.CHAT_MODELS:
        pw = js["pointwise"][model]
        for lang in ("ur", "en"):                 # the score over all prompts beside the one without the taught facts
            assert f"<td>{pw[lang]['overall']:.2f} / {pw[f'other/{lang}']['overall']:.2f}</td>" in page
            assert f"<td>{pw[lang]['accuracy']:.2f}</td>" in page
    for mix in q1["runs"].values():
        assert f"{mix['test_ppl']['ur']:.2f}" in page
    paired = q2["comparison"]["judge_overall_paired"]
    for cell in ("all", "ur", "en", "other", "other/ur", "factual"):                # Table 7
        d = paired[cell]
        assert (f"<td>{d['mean_difference']:+.2f}</td><td>[{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]</td>"
                in page), cell
    fp = result("fact_probe")
    for model in build.FACT_MODELS:                                                 # Table 10
        s = fp["models"][model]["summary"]
        for (cond, lang), _ in build.FACT_CELLS:
            cell = s[cond][lang]["all"]
            assert f"<td>{cell['correct']} ({cell['chance']:.0f})</td>" in page


def test_the_factual_prompts_are_reported_apart(built: tuple[Path, str]) -> None:
    """Mix v5 states the eval's nine facts in other wordings: the report says so and gives the scores without them."""
    _, page = built
    js = result("judge_scores")
    n = {cell: js["pointwise"][build.MAIN][cell]["n"] for cell in ("factual", "other", "other/ur", "ur")}
    assert (n["factual"], n["other"], n["other/ur"], n["ur"]) == (18, 54, 27, 36)
    text = " ".join(page.split())
    assert "in wordings other than the prompts'" in text
    assert f"on the other {n['other']} prompts" in text
    assert "The model learned their answers by heart" in text          # the limit of the taught facts is stated


def test_the_history_table_comes_from_its_results(built: tuple[Path, str]) -> None:
    _, page = built
    js, fp = result("judge_scores")["pointwise"], result("fact_probe")["models"]
    want = result("q2_v5")["control"]["ppl_test_sha256"]
    for model, _, key in build.HISTORY:                                             # Table 9
        ppl = json.loads((RESULTS / "ppl_rebuild" / f"{model}.json").read_text())["languages"]
        assert {lang: ppl[lang]["sha256"] for lang in ("ur", "en")} == want
        assert f"<td>{ppl['ur']['ppl']:.2f} / {ppl['en']['ppl']:.2f}</td>" in page
        assert f"<td>{js[model]['ur']['overall']:.2f} / {js[model]['en']['overall']:.2f}</td>" in page
        x = fp[model]["summary"]["chat"]["ur"]["all"]
        assert f"<td>{x['correct']} ({x['chance']:.0f})</td>" in page
        if key:
            comp = result(key)["comparison"]
            assert comp["first"] == model
            d = comp["judge_overall_paired"]["ur"]
            assert f"{d['mean_difference']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" in page


def test_the_paired_comparisons_are_between_the_named_runs() -> None:
    for key, a, b in build.FIX_PAIRS.values():
        comp = result(key)["comparison"]
        assert (comp["first"], comp["second"]) == (a, b)


def test_the_basics_table_comes_from_the_probe(built: tuple[Path, str]) -> None:
    _, page = built
    bp = result("basics_probe")["models"]
    for model in build.BASICS_MODELS:                                               # Table 8
        s = bp[model]["summary"]
        taught = s["facts"]["taught"]
        assert f"<td>{taught['ur']['right']} / {taught['en']['right']}</td>" in page
        for cell in (s["facts"]["control"]["ur"], s["unseen"]["all"], s["fact_probe"]["not_stated"]["ur"],
                     s["fact_probe"]["not_stated"]["en"]):
            assert cell["right"] + cell["unsure"] + cell["wrong"] == cell["n"]
            assert f"<td>{build.rsw(cell)}</td>" in page
        assert f"<td>{s['facts']['control_taught_answer']['ur']}</td>" in page
        assert s["eval_replies"] is not None            # the probe was rescored after the replies were generated


def test_the_quoted_probe_replies_are_checked() -> None:
    """Section 4.4 quotes, in English, what the final model answers to four facts it was not taught."""
    r = build.load(RESULTS)
    build.check_control_quotes(r)
    recs = r["basics_probe"]["models"][build.MAIN]["records"]
    quoted = next(x for x in recs if x["part"] == "facts" and (x["id"], x["lang"]) == ("c_nile", "ur"))
    assert not quoted["taught"] and build.CONTROL_QUOTES["c_nile"] in quoted["reply"]
    quoted["reply"] = "\u062f\u0631\u06cc\u0627\u0626\u06d2 \u0646\u06cc\u0644\u06d4"      # "The Nile."
    with pytest.raises(SystemExit, match="c_nile is no longer the one the report quotes"):
        build.check_control_quotes(r)


def test_a_claim_the_results_no_longer_support_stops_the_build() -> None:
    r = build.load(RESULTS)
    build.check_claims(r)
    r["q2_pairs_v5"]["comparison"]["judge_overall_paired"]["other"]["ci95"] = [-0.4, -0.1]
    r["judge_scores"]["pointwise"][build.MAIN]["other/en"]["overall"] = 4.9
    with pytest.raises(SystemExit) as err:
        build.check_claims(r)
    assert "unchanged on the other prompts" in str(err.value) and "behind Instruct on English" in str(err.value)
    assert "strongest on Urdu" not in str(err.value)


def test_history_refuses_perplexities_on_other_text() -> None:
    r = build.load(RESULTS)
    r["ppl"][build.BEFORE]["languages"]["ur"]["sha256"] = "old"
    with pytest.raises(SystemExit, match="different perplexity text"):
        build.t_history(r)


def test_q2_table_refuses_another_pair() -> None:
    r = build.load(RESULTS)
    r["main"]["comparison"]["second"] = "sft-direct-v3"
    with pytest.raises(SystemExit, match="not cpt2-sft-v5 with sft-direct-v5"):
        build.t_q2(r)


def test_a_setting_the_mixes_do_not_share_is_refused() -> None:
    r = build.load(RESULTS)
    r["q2_v3"]["sft"]["cpt-sft-v3"]["precision"] = "fp32"            # the text states one precision for v2 and v3
    with pytest.raises(SystemExit, match="differ in precision"):
        build.version_values(r)


def test_report_is_complete_and_honest(built: tuple[Path, str]) -> None:
    _, page = built
    assert not re.search(r"\$[a-z_]+", page)                     # every placeholder filled
    assert "-0.0%" not in page and "/kaggle/" not in page
    assert "not checked against human ratings" in page
    for n in range(1, 11):
        assert page.count(f"<b>Table {n}.</b>") == 1
    for n in range(1, 4):
        assert page.count(f"<b>Figure {n}.</b>") == 1 and "figures/" in page


def test_examples_quote_the_generations(built: tuple[Path, str]) -> None:
    _, page = built
    for iid, models in build.EXAMPLES.values():
        for m in models:
            gen = json.loads(next(line for line in (RESULTS / "generations" / f"{m}.jsonl")
                                  .read_text(encoding="utf-8").splitlines() if json.loads(line)["id"] == iid))
            start = gen["output"].strip().replace("\n", " ")[:40]
            assert html.escape(start) in page, (iid, m)
            assert (iid, m) in build.GLOSS and (iid, "prompt") in build.GLOSS
