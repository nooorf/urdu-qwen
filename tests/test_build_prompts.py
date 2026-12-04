"""Tests for eval/build_prompts.py and the committed eval set (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from eval.build_prompts import (EVAL_DIR, LANGS, TASKS, check, load_instructions, make_item, pick_summaries,
                                pick_translations, qa_items, review_sheet, wmt_candidates)
from normalize import normalize

URDU_WORD = "".join(chr(c) for c in (0x0627, 0x0631, 0x062F, 0x0648))
ARABIC_YEH = chr(0x064A)


def wmt_row(doc: str, seg: int, words: int = 20, domain: str = "news", bad: bool = False) -> dict:
    return {"lp": "en-ur_PK", "domain": domain, "document_id": doc, "segment_id": seg, "is_bad_source": bad,
            "source": " ".join(["word"] * words), "target": " ".join([URDU_WORD] * words), "original_target": ""}


def test_instructions_are_ascii_escaped_and_normalized() -> None:
    assert (EVAL_DIR / "instructions.json").read_bytes().isascii()
    ins = load_instructions()
    for task in ("summarization", "translation"):
        assert set(ins[task]) == set(LANGS)
        assert normalize(ins[task]["ur"]) == ins[task]["ur"]


def test_hand_written_qa_pairs() -> None:
    rows = [json.loads(line) for line in (EVAL_DIR / "qa_items.jsonl").open(encoding="utf-8") if line.strip()]
    assert [r["pair"] for r in rows] == list(range(1, len(rows) + 1)) and len(rows) >= 12
    for r in rows:
        assert r["kind"] in ("factual", "explanatory")
        for k in ("question", "reference"):
            assert r["en"][k].strip() and r["ur"][k].strip()
            assert normalize(r["ur"][k]) == r["ur"][k], (r["pair"], k)
    items = qa_items()
    assert len(items) == 2 * len(rows) and {i["lang"] for i in items} == set(LANGS)
    assert all(i["prompt"] == i["input"] and i["instruction"] == "" for i in items)


def test_make_item_cleans_the_input_in_its_own_language() -> None:
    to_ur = make_item("t", "translation", "ur", "I", "  two   words ", URDU_WORD + ARABIC_YEH, {})
    assert to_ur["input"] == "two words" and to_ur["prompt"] == "I\n\ntwo words"
    assert to_ur["reference"] == normalize(URDU_WORD + ARABIC_YEH)
    to_en = make_item("t", "translation", "en", "I", URDU_WORD + ARABIC_YEH, " a  b ", {})
    assert to_en["input"] == normalize(URDU_WORD + ARABIC_YEH) and to_en["reference"] == "a b"


def test_wmt_candidates_filter_and_cap_per_document() -> None:
    rows = [wmt_row("d1", i) for i in range(5)] + [wmt_row("d2", 0), wmt_row("canary", 0), wmt_row("d3", 0, domain="social"),
            wmt_row("d4", 0, bad=True), wmt_row("d5", 0, words=5), wmt_row("d6", 0, words=80)]
    got = wmt_candidates(rows, 12, 45, per_doc=2)
    assert sorted((r["document_id"] for r in got)) == ["d1", "d1", "d2"]
    assert [r["_key"] for r in got] == sorted(r["_key"] for r in got)


def test_translation_directions_are_stable_under_exclusion() -> None:
    cands = wmt_candidates([wmt_row(f"d{i}", j) for i in range(40) for j in range(2)], 12, 45)
    ins = {"ur": "to urdu", "en": "to english"}
    items = pick_translations(cands, 8, ins, {})
    assert sum(i["lang"] == "ur" for i in items) == 8 and sum(i["lang"] == "en" for i in items) == 8
    segs = [(i["source"]["document_id"], i["source"]["segment_id"]) for i in items]
    assert len(segs) == len(set(segs))
    for i in items:
        assert i["instruction"] == ins[i["lang"]]
        assert (URDU_WORD in i["reference"]) == (i["lang"] == "ur")
    dropped = items[3]["id"]
    again = pick_translations(cands, 8, ins, {dropped: "test"})
    before, after = {i["id"] for i in items}, {i["id"] for i in again}
    assert before - after == {dropped} and len(after - before) == 1


def test_pick_summaries_respects_length_and_exclusions() -> None:
    rows = [{"id": str(i), "url": "u", "summary": "S.", "text": "w " * (i * 10)} for i in range(1, 30)]
    n_tokens = lambda t: len(t.split())  # noqa: E731
    got = pick_summaries(rows, "en", 5, n_tokens, 50, 150, "Summarize.", {}, "rev")
    assert len(got) == 5 and all(50 <= n_tokens(i["input"]) <= 150 for i in got)
    assert all(i["prompt"].startswith("Summarize.\n\n") and i["reference"] == "S." for i in got)
    again = pick_summaries(rows, "en", 5, n_tokens, 50, 150, "Summarize.", {got[0]["id"]: "x"}, "rev")
    assert got[0]["id"] not in {i["id"] for i in again} and len(again) == 5


def test_check_finds_problems() -> None:
    items = [make_item(f"{t}-{lang}-{k}", t, lang, "", "in", "ref", {}) for t in TASKS for lang in LANGS for k in range(2)]
    assert check(items, 2) == []
    assert "qa/ur: 1 items, expected 2" in check(items[1:], 2)
    bad = items + [dict(items[0])]
    assert "duplicate ids" in check(bad, 2)
    broken = [dict(i) for i in items]
    broken[0]["reference"] = " "
    assert any("empty reference" in p for p in check(broken, 2))


def test_the_committed_eval_set() -> None:
    path = EVAL_DIR / "prompts.jsonl"
    items = [json.loads(line) for line in path.open(encoding="utf-8")]
    assert check(items, 12) == []
    excluded = json.loads((EVAL_DIR / "excluded.json").read_text(encoding="utf-8"))
    assert not {i["id"] for i in items} & set(excluded)
    for i in items:
        assert i["prompt"] == (f"{i['instruction']}\n\n{i['input']}" if i["instruction"] else i["input"])
        if i["task"] == "translation":
            assert i["source"]["document_id"] != "canary" and i["source"]["domain"] in ("news", "literary")
    sheet = review_sheet(items)
    assert all(i["id"] in sheet for i in items)


def test_results_summary_matches_the_file() -> None:
    root = Path(__file__).resolve().parents[1]
    meta = json.loads((root / "results" / "eval_prompts.json").read_text(encoding="utf-8"))
    from prep.a1_corpus import sha256_file
    assert meta["file"]["sha256"] == sha256_file(EVAL_DIR / "prompts.jsonl")
    assert meta["items"] == 72 and all(c["items"] == 12 for c in meta["cells"].values())
