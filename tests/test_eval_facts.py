"""Tests for prep/eval_facts.py: which eval facts a text states."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from normalize import normalize
from prep.decontam import words
from prep.eval_facts import FACTS_FILE, FactIndex, eval_facts, probe_facts

ROOT = Path(__file__).resolve().parents[1]
ZWNJ = "\u200c"
ISLAMABAD = "\u0627\u0633\u0644\u0627\u0645 \u0622\u0628\u0627\u062f"
PAKISTAN = "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"
CAPITAL = "\u062f\u0627\u0631\u0627\u0644\u062d\u06a9\u0648\u0645\u062a"
K2 = "\u06a9\u06d2 \u0679\u0648"
TOKYO = "\u0679\u0648\u06a9\u06cc\u0648"
TALL = "\u0628\u0644\u0646\u062f"
RED, PLANET = "\u0633\u0631\u062e", "\u0633\u06cc\u0627\u0631\u06c1"
MARS = "\u0645\u0631\u06cc\u062e"
INDEX = FactIndex()


def test_the_file_is_ascii_and_its_urdu_is_normalized() -> None:
    FACTS_FILE.read_bytes().decode("ascii")
    facts = eval_facts()
    assert [f["pair"] for f in facts] == list(range(1, 10))
    for fact in facts:
        assert len(fact["all_of"]) >= 2 and all(fact["all_of"])
        for cue in (c for group in fact["all_of"] for c in group):
            assert normalize(cue) == cue, (fact["pair"], cue)


def test_every_eval_question_with_its_answer_states_its_fact_and_no_wrong_option_does() -> None:
    qa = {d["pair"]: d for d in map(json.loads, (ROOT / "eval" / "qa_items.jsonl").open(encoding="utf-8"))}
    probe = {d["pair"]: d for d in json.loads((ROOT / "eval" / "knowledge_probe.json").read_text(encoding="utf-8"))["items"]}
    for pair in range(1, 10):
        for lang in ("en", "ur"):
            question = qa[pair][lang]["question"]
            assert INDEX.stated_in([question, qa[pair][lang]["reference"]]) == [pair], (pair, lang)
            assert INDEX.stated_in([question, probe[pair][lang]["options"][0]]) == [pair], (pair, lang)
            for wrong in probe[pair][lang]["options"][1:]:
                assert INDEX.stated_in([question, wrong]) == [], (pair, lang, wrong)
            assert INDEX.stated_in([question]) == [], (pair, lang)      # the question alone gives no answer


def test_words_written_together_or_with_a_zwnj_still_match() -> None:
    for islamabad in (ISLAMABAD, ISLAMABAD.replace(" ", ""), ISLAMABAD.replace(" ", ZWNJ)):
        assert INDEX.stated_in([f"{PAKISTAN} {CAPITAL} {islamabad}"]) == [1]
    assert INDEX.stated_in(["Bang e Dra is by Iqbal."]) == INDEX.stated_in(["Bang-e-Dra is by Iqbal."]) == [3]
    assert INDEX.stated_in(["Plants use CO2 in PHOTOSYNTHESIS."]) == [8]


def test_a_cue_never_matches_inside_a_longer_word_or_across_turns() -> None:
    assert INDEX.stated_in([f"{K2} {TALL}"]) == [5]
    assert INDEX.stated_in([f"{K2[:-2]} {TOKYO} {TALL}"]) == []     # the K2 cue is the start of "of Tokyo"
    assert INDEX.stated_in(["Lahore's Badshahi Mosque"]) == [6]
    assert INDEX.stated_in(["Lahore's Badshahi Mosquerade"]) == []
    assert INDEX.stated_in([f"{RED} {PLANET} {MARS}"]) == [7]
    assert INDEX.stated_in([f"x {RED}", f"{PLANET} {MARS}"]) == []   # "red" ends one turn, "planet" starts the next
    assert INDEX.stated_in(["What is the capital of Pakistan?", "Islamabad."]) == [1]   # the groups may be in different turns


def test_probe_facts_name_the_subject_and_an_answer_in_either_language(tmp_path: Path) -> None:
    ur = lambda *cps: "".join(map(chr, cps))  # noqa: E731
    cameroon, yaounde = ur(0x06A9, 0x06CC, 0x0645, 0x0631, 0x0648, 0x0646), ur(0x06CC, 0x0627, 0x0624, 0x0646, 0x062F, 0x06D2)
    probe = {"items": [{"id": "capital:Q1009", "en": {"question": "What is the capital city of Cameroon?",
                                                       "answers": ["Yaound\u00e9", "Yaounde"]},
                        "ur": {"question": "...", "answers": [yaounde]}}]}
    source = {"relations": {"capital": {"facts": [{"id": "capital:Q1009", "s_en": "Cameroon", "s_ur": cameroon}]}}}
    (tmp_path / "probe.json").write_text(json.dumps(probe))
    (tmp_path / "facts.json").write_text(json.dumps(source))
    facts = probe_facts(tmp_path / "probe.json", tmp_path / "facts.json")
    assert facts[0]["pair"] == 0 and facts[0]["all_of"][0] == ["Cameroon", cameroon]
    index = FactIndex(facts)
    stated = lambda *texts: index.stated([words(t) for t in texts])  # noqa: E731
    assert stated("Yaounde is the capital of Cameroon.") == [0]
    assert stated(f"{cameroon} {yaounde}") == [0] and stated("Cameroon", yaounde) == [0]     # across languages and turns
    assert stated("Cameroon has many cities.") == [] and stated("Yaounde is large.") == []
    (tmp_path / "facts.json").write_text(json.dumps({"relations": {}}))
    with pytest.raises(SystemExit, match="capital:Q1009"):
        probe_facts(tmp_path / "probe.json", tmp_path / "facts.json")


def test_the_real_probe_facts_load() -> None:
    from prep.eval_facts import PROBE_SOURCE
    if not PROBE_SOURCE.exists():
        pytest.skip("data/crosslingual/facts.json is not on this machine")
    facts = probe_facts()
    assert len(facts) == len(json.loads((ROOT / "eval" / "fact_probe.json").read_text())["items"])
    assert all(len(f["all_of"]) == 2 and all(f["all_of"]) for f in facts)
