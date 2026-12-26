"""Tests for prep/basics.py: the text file, the matcher, the four SFT sources and the probe file (no GPU, no network)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from normalize import normalize
from prep import basics as B
from prep import crosslingual as X
from prep.build_sft_data import Filters, boilerplate_patterns, eval_index, language_of, reject_reason
from prep.decontam import words
from prep.eval_facts import FactIndex

ROOT = Path(__file__).resolve().parents[1]
TEXT = B.text()
TAUGHT = [f for f in TEXT["facts"] if f["taught"]]
CONTROLS = [f for f in TEXT["facts"] if not f["taught"]]
ISLAMABAD = "\u0627\u0633\u0644\u0627\u0645 \u0622\u0628\u0627\u062f"
LAHORE = "\u0644\u0627\u06c1\u0648\u0631"
PAKISTAN = "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"
JAPAN, TOKYO = "\u062c\u0627\u067e\u0627\u0646", "\u0679\u0648\u06a9\u06cc\u0648"
FULL_STOP = "\u06d4"


def fact(relation: str = "capital", s: str = "Q17", **kw) -> dict:
    base = {"id": f"{relation}:{s}", "relation": relation, "s": s, "o": "Q1490", "s_en": "Japan", "o_en": "Tokyo",
            "s_ur": JAPAN, "o_ur": TOKYO, "alt_en": [], "alt_ur": []}
    return {**base, **kw}


# The text file

def test_the_text_file_is_ascii_and_its_urdu_is_normalized() -> None:
    B.TEXT_FILE.read_bytes().decode("ascii")
    strings: list[str] = []

    def walk(x) -> None:
        if isinstance(x, str):
            strings.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk({k: v for k, v in TEXT.items() if k != "note"})
    urdu = [s for s in strings if B._is_urdu(s)]
    assert len(urdu) > 1000
    assert not [s for s in urdu if normalize(s) != s]              # stored as normalize() leaves it
    assert not [s for s in strings if "\u200b" in s or "\u200c" in s or "\ufeff" in s]


def test_facts_have_every_part_and_unique_ids() -> None:
    ids = [f["id"] for f in TEXT["facts"]]
    assert len(ids) == len(set(ids))
    assert len(TAUGHT) >= 140 and len(CONTROLS) >= 20
    assert {f["group"] for f in CONTROLS} == {"control"} and "control" not in {f["group"] for f in TAUGHT}
    for f in TAUGHT:
        for lang, n in (("ur", 3), ("en", 2)):
            d = f[lang]
            assert set(d) == {"train", "test", "short", "full", "keys"}, f["id"]
            assert len(d["train"]) == n == len(set(d["train"])) and d["test"] not in d["train"], f["id"]
            assert B._is_urdu(d["test"]) == (lang == "ur") and all(B._is_urdu(q) == (lang == "ur") for q in d["train"])
            assert d["short"] != d["full"] and d["keys"], f["id"]
    for f in CONTROLS:
        assert all(set(f[lang]) == {"test", "keys"} for lang in B.LANGS), f["id"]


def test_every_answer_holds_a_key_and_no_question_gives_it_away() -> None:
    for f in TAUGHT:
        for lang in B.LANGS:
            d = f[lang]
            for a in (d["short"], d["full"]):
                assert B.holds(a, d["keys"]), (f["id"], lang, a)
            for q in [*d["train"], d["test"]]:
                assert not B.holds(q, d["keys"]), (f["id"], lang, q)
    for f in CONTROLS:
        assert not any(B.holds(f[lang]["test"], f[lang]["keys"]) for lang in B.LANGS), f["id"]


def test_held_out_wordings_are_never_training_questions() -> None:
    train = {" ".join(words(m["content"])) for e in B.basics_examples() + B.identity_examples()
             for m in e["messages"] if m["role"] == "user"}
    tests = [f[lang]["test"] for f in TEXT["facts"] for lang in B.LANGS]
    tests += [q for it in TEXT["identity"] for lang in B.LANGS for q in it[lang]["test"]]
    assert len(tests) == len(set(tests))
    assert not [q for q in tests if " ".join(words(B.norm(q))) in train]
    assert not set(TEXT["system_prompts"]["train"]) & set(TEXT["system_prompts"]["test"])
    assert len(TEXT["system_prompts"]["train"]) >= 10 and len(TEXT["system_prompts"]["test"]) >= 4


def test_the_eval_facts_are_taught_in_other_wordings_than_the_eval() -> None:
    """Rule 2: the eval's own questions are never trained on. Its nine facts are taught (mix v5), in other words; the
    held-out wording of those nine is the eval's own question, so the probe asks exactly what the eval asks."""
    index = eval_index(ROOT / "eval" / "prompts.jsonl")
    for e in B.basics_examples() + B.identity_examples():
        assert not any(index.hit(m["content"]) for m in e["messages"]), e["id"]
    facts = FactIndex()
    taught_pairs: set[int] = set()
    for e in B.basics_examples():
        taught_pairs.update(facts.stated(words(m["content"]) for m in e["messages"]))
    assert taught_pairs == set(range(1, 10))
    eval_questions = {" ".join(words(json.loads(line)["input"])) for line in (ROOT / "eval" / "prompts.jsonl").open(encoding="utf-8")
                      if line.strip() and json.loads(line).get("input")}
    asked = [f for f in TAUGHT if " ".join(words(B.norm(f["ur"]["test"]))) in eval_questions]
    assert len(asked) == 9 and all(" ".join(words(f["en"]["test"])) in eval_questions for f in asked)


# Matching

def test_holds_matches_whole_words_in_both_languages() -> None:
    assert B.holds("Monday, Tuesday and Wednesday.", ["Monday Tuesday"])            # punctuation does not count
    assert B.holds("the capital is ISLAMABAD", ["Islamabad"])
    assert not B.holds("Islamabadi food", ["Islamabad"])                             # whole words only
    assert B.holds(f"{PAKISTAN} \u06a9\u0627 \u062f\u0627\u0631\u0627\u0644\u062d\u06a9\u0648\u0645\u062a {ISLAMABAD} \u06c1\u06d2{FULL_STOP}", [ISLAMABAD])
    assert not B.holds(LAHORE + FULL_STOP, [ISLAMABAD])
    assert B.holds("Urdu and also English", ["Urdu + English"]) and not B.holds("Urdu only", ["Urdu + English"])
    assert B.holds("It is 7.", ["seven", "7"]) and not B.holds("It is 17.", ["seven", "7"])


def test_verdict_puts_a_declined_reply_before_a_right_one() -> None:
    unsure = TEXT["unsure"]["ur"]
    assert len(unsure) == 3 and all(B.is_unsure(B.norm(r)) for r in unsure)
    assert B.is_unsure("I'm not sure about that.") and not B.is_unsure("Islamabad.")
    assert not any(B.is_unsure(f[lang][k]) for f in TAUGHT for lang in B.LANGS for k in ("short", "full"))
    assert not any(B.is_unsure(a) for it in TEXT["identity"] for lang in B.LANGS for a in it[lang]["answers"])
    assert B.verdict("Islamabad.", ["Islamabad"]) == "right"
    assert B.verdict("Lahore.", ["Islamabad"]) == "wrong"
    assert B.verdict("I'm not sure, maybe Islamabad.", ["Islamabad"]) == "unsure"


# The sources

def test_basics_examples_repeat_each_pair() -> None:
    rows = B.basics_examples()
    per_fact = B.UR_REPEATS * 2 * 3 + B.EN_REPEATS * 2 * 2
    assert len(rows) == len(TAUGHT) * per_fact and len({e["id"] for e in rows}) == len(rows)
    one = [e for e in rows if e["id"].startswith(TAUGHT[0]["id"] + ":")]
    assert Counter(e["reply_langs"][0] for e in one) == {"ur": B.UR_REPEATS * 6, "en": B.EN_REPEATS * 4}
    pairs = Counter((e["messages"][0]["content"], e["messages"][1]["content"]) for e in one if e["reply_langs"] == ["ur"])
    assert len(pairs) == 6 and set(pairs.values()) == {B.UR_REPEATS}
    assert all(e["task"] == "basics " + TAUGHT[0]["group"] for e in one)
    assert not [e for e in rows if e["id"].split(":")[0] in {f["id"] for f in CONTROLS}]        # controls are never taught


def test_identity_examples_cover_every_intent_in_both_languages() -> None:
    rows = B.identity_examples()
    intents = TEXT["identity"]
    assert {it["id"] for it in intents} >= {"who", "name", "maker", "human", "can", "langs", "salam", "hello", "thanks", "bye"}
    expect = sum(len(it["ur"]["train"]) * len(it["ur"]["answers"]) * B.IDENTITY_UR
                 + len(it["en"]["train"]) * len(it["en"]["answers"]) * B.IDENTITY_EN for it in intents)
    assert len(rows) == expect and len({e["id"] for e in rows}) == expect
    who = next(it for it in intents if it["id"] == "who")
    assert all("Qwen" in a for lang in B.LANGS for a in who[lang]["answers"])                    # says what it is built on
    assert not [a for it in intents for lang in B.LANGS for a in it[lang]["answers"] if "OpenAI" in a or "ChatGPT" in a]


def test_the_builder_keeps_every_basics_and_identity_example() -> None:
    """The examples pass the SFT builder's own checks: language, AI boilerplate, length."""
    boiler = boilerplate_patterns()
    f = Filters()
    for e in B.basics_examples() + B.identity_examples():
        lang = e["reply_langs"][0]
        assert language_of(e["messages"][-1]["content"]) in (lang, None), e["id"]      # None: a number alone
        assert reject_reason(e, f, boiler) is None, (e["id"], reject_reason(e, f, boiler))


def test_repeat_examples_vary_the_wording_before_repeating() -> None:
    rows = B.repeat_examples([fact(), fact(s="Q30", s_en="Pakistan", o_en="Islamabad", s_ur=PAKISTAN, o_ur=ISLAMABAD)], 16)
    assert len(rows) == 32 and len({e["id"] for e in rows}) == 32
    japan = [e for e in rows if e["id"].startswith("capital:Q17:")]
    assert all(e["reply_langs"] == ["ur"] and e["task"] == "repeat capital" for e in japan)
    assert all(JAPAN in e["messages"][0]["content"] and TOKYO in e["messages"][1]["content"] for e in japan)
    assert not any(TOKYO in e["messages"][0]["content"] for e in japan)
    pairs = {(e["messages"][0]["content"], e["messages"][1]["content"]) for e in japan}
    nq, na = len(B.templates(fact(), "ur", "q")), len(B.templates(fact(), "ur", "a"))
    assert len(pairs) == min(16, nq * na)


def test_candidates_leave_out_trained_probe_and_unseen_relations() -> None:
    facts = [fact(s="Q1"), fact(s="Q2"), fact(s="Q3"), fact("director", s="Q4"), fact("place_country", s="Q5"),
             fact("currency", s="Q6")]
    got = B.candidates(facts, trained={"capital:Q1"}, probe={"capital:Q2"})
    assert [f["id"] for f in got] == ["capital:Q3", "currency:Q6"]


def test_unsure_examples_follow_the_labels() -> None:
    assert (B.label_of([True, True]), B.label_of([False, False]), B.label_of([True, False])) == ("known", "unknown", "mixed")
    cands = [fact(s=f"Q{i}", s_en=f"Land {i}", o_en=f"City {i}", s_ur=f"\u0645\u0644\u06a9 {i}", o_ur=f"\u0634\u06c1\u0631 {i}")
             for i in range(300)]
    labels = {f["id"]: [i % 3 == 0] * 2 if i % 3 != 2 else [True, False] for i, f in enumerate(cands)}
    rows = B.unsure_examples(cands, labels)
    by_id = {e["id"]: e for e in rows}
    test = [f for f in cands if B.in_test(f["id"])]
    assert 0.25 < len(test) / len(cands) < 0.42
    assert not {f["id"] for f in test} & set(by_id)                                # the test third is never trained on
    assert not [e for e in rows if B.label_of(labels[e["id"]]) == "mixed"]
    assert len(rows) == sum(not B.in_test(f["id"]) and B.label_of(labels[f["id"]]) != "mixed" for f in cands)
    for f in cands:
        e = by_id.get(f["id"])
        if e is None:
            continue
        reply = e["messages"][1]["content"]
        if B.label_of(labels[f["id"]]) == "unknown":
            assert e["task"] == "unsure unknown" and B.is_unsure(reply) and f["o_ur"] not in reply
        else:
            assert e["task"] == "unsure known" and f["o_ur"] in reply and not B.is_unsure(reply)
    assert len({e["messages"][1]["content"] for e in rows if e["task"] == "unsure unknown"}) == 3


# The build command and the probe file

def test_build_writes_the_sources_the_probe_and_the_summary(tmp_path: Path) -> None:
    pool = [fact(s=f"Q{i}", o=f"Q{1000 + i}", s_en=f"Land {i}", o_en=f"City {i}", s_ur=f"\u0645\u0644\u06a9 {i}",
                 o_ur=f"\u0634\u06c1\u0631 {i}") for i in range(40)]
    pool += [fact("director", s="Q900", s_en="Film", o_en="Someone")]
    facts_file = tmp_path / "facts.json"
    facts_file.write_text(json.dumps({"relations": {"capital": {"facts": pool[:40]}, "director": {"facts": pool[40:]}}}))
    cross = tmp_path / "sft.jsonl"
    cross.write_text("".join(json.dumps({"fact": f["id"]}) + "\n" for f in pool[:5] for _ in range(2)))
    fact_probe = tmp_path / "fact_probe.json"
    fact_probe.write_text(json.dumps({"items": [X.probe_item(f, pool[:40]) for f in pool[5:8]]}))
    data = tmp_path / "basics"
    data.mkdir()
    argv = ["--data-dir", str(data), "--facts", str(facts_file), "--crosslingual", str(cross), "--fact-probe", str(fact_probe),
            "--probe", str(tmp_path / "probe.json"), "--summary", str(tmp_path / "summary.json")]
    with pytest.raises(SystemExit, match="run `label` first"):
        B.main(["build", *argv])
    cands = B.candidates(pool, {f["id"] for f in pool[:5]}, {f["id"] for f in pool[5:8]})
    assert len(cands) == 32
    (data / "labels.json").write_text(json.dumps({
        "model": {"name": "stub"}, "facts_sha256": "0" * 64,
        "facts": {f["id"]: [{"reply": "", "right": i % 4 == 0}] * 2 for i, f in enumerate(cands)}}))
    with pytest.raises(SystemExit, match="another facts.json"):
        B.main(["build", *argv])
    labels = json.loads((data / "labels.json").read_text())
    labels["facts_sha256"] = B.sha256(facts_file)
    (data / "labels.json").write_text(json.dumps(labels))
    B.main(["build", *argv])

    rows = {n: [json.loads(line) for line in (data / f"{n}.jsonl").open(encoding="utf-8")] for n in B.SOURCES}
    assert len(rows["basics"]) == len(B.basics_examples()) and len(rows["identity"]) == len(B.identity_examples())
    assert len(rows["facts_repeat"]) == 5 * B.REPEAT_URDU
    assert {e["id"].rsplit(":", 1)[0] for e in rows["facts_repeat"]} == {f["id"] for f in pool[:5]}
    kept_out = {f["id"] for f in cands if B.in_test(f["id"])}
    assert {e["id"] for e in rows["unsure"]} == {f["id"] for f in cands} - kept_out
    probe = json.loads((tmp_path / "probe.json").read_text(encoding="utf-8"))
    assert {u["id"] for u in probe["unseen"]} == kept_out and {u["label"] for u in probe["unseen"]} <= {"known", "unknown"}
    assert len(probe["facts"]) == len(TEXT["facts"]) and sum(f["taught"] for f in probe["facts"]) == len(TAUGHT)
    assert probe["system_prompts"] == B.system_prompts("test")
    assert len(probe["identity"]) == sum(len(it[lang]["test"]) for it in TEXT["identity"] for lang in B.LANGS)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["facts"]["urdu_exposures"] == 36 and summary["facts"]["english_exposures"] == 8
    assert summary["unsure"]["candidates"] == 32 and summary["unsure"]["test"]["facts"] == len(kept_out)
    assert summary["sources"]["unsure"]["examples"] == len(rows["unsure"])


def test_the_committed_probe_matches_the_text_file() -> None:
    probe = json.loads(B.PROBE_FILE.read_text(encoding="utf-8"))
    assert [f["id"] for f in probe["facts"]] == [f["id"] for f in TEXT["facts"]]
    assert all(p[lang]["question"] == B.norm(f[lang]["test"]) and p[lang]["keys"] == f[lang]["keys"]
               for p, f in zip(probe["facts"], TEXT["facts"]) for lang in B.LANGS)
    assert probe["system_prompts"] == B.system_prompts("test")
    assert len(probe["unseen"]) > 400 and {u["relation"] for u in probe["unseen"]} <= {
        r for r, rel in B.BY_NAME.items() if rel.trained}
    summary = json.loads(B.SUMMARY_FILE.read_text())
    assert summary["text"]["sha256"] == B.sha256(B.TEXT_FILE)                       # rebuilt after the last text change
    assert summary["probe"]["sha256"] == B.sha256(B.PROBE_FILE)
    assert probe["fact_probe_stated"] == summary["probe"]["fact_probe_stated"]
