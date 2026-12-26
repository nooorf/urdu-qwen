"""Tests for prep/crosslingual.py: labels, facts from Wikidata rows, the SFT conversations, the probe items, and the
SFT builder's view of them (synthetic data, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from normalize import normalize
from prep import crosslingual as X
from prep.build_sft_data import Filters, boilerplate_patterns, language_of, reject_reason
from prep.eval_facts import FactIndex

ROOT = Path(__file__).resolve().parents[1]
PAKISTAN, ISLAMABAD = "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646", "\u0627\u0633\u0644\u0627\u0645 \u0622\u0628\u0627\u062f"
JAPAN, TOKYO, YEN = "\u062c\u0627\u067e\u0627\u0646", "\u0679\u0648\u06a9\u06cc\u0648", "\u062c\u0627\u067e\u0627\u0646\u06cc \u06cc\u06cc\u0646"
ARABIC_YEH, URDU_YEH = "\u064a", "\u06cc"
WD = "http://www.wikidata.org/entity/"


def row(s: str, o: str, s_en: str, o_en: str, s_ur: str, o_ur: str, **kw: str) -> dict[str, str]:
    return {"s": WD + s, "o": WD + o, "sEn": s_en, "oEn": o_en, "sUr": s_ur, "oUr": o_ur, **kw}


def fact(relation: str = "capital", s: str = "Q17", o: str = "Q1490", **kw) -> dict:
    base = {"id": f"{relation}:{s}", "relation": relation, "s": s, "o": o, "s_en": "Japan", "o_en": "Tokyo",
            "s_ur": JAPAN, "o_ur": TOKYO, "alt_en": [], "alt_ur": []}
    return {**base, **kw}


def test_templates_are_ascii_normalized_parallel_and_avoid_the_eval_frames() -> None:
    X.TEXT_FILE.read_bytes().decode("ascii")
    t = X.text()
    assert set(t["relations"]) == set(X.BY_NAME)

    def strings(x):
        if isinstance(x, str):
            yield x
        else:
            for y in (x.values() if isinstance(x, dict) else x):
                yield from strings(y)

    for s in strings(t):
        assert normalize(s) == s, s
    for name, r in t["relations"].items():
        for g in ("m", "f") if isinstance(r["ur_a"], dict) else (None,):
            assert len(r["en_a"]) == len(r["ur_a"][g] if g else r["ur_a"]), name   # the same answer form in both
    eval_questions = {d[lang]["question"] for d in map(json.loads, (ROOT / "eval" / "qa_items.jsonl").open(encoding="utf-8"))
                      for lang in ("en", "ur")}
    pakistan = fact(s_en="Pakistan", s_ur=PAKISTAN)
    for name in ("capital", "official_language"):
        f = {**pakistan, "relation": name}
        for lang in ("en", "ur"):
            for k in range(len(X.templates(f, lang, "q"))):
                assert X.question(f, lang, k) not in eval_questions


def test_clean_label_and_aliases() -> None:
    assert X.clean_label("Modern Times (film)", "en") == "Modern Times"
    assert X.clean_label(f"{TOKYO} (\u0634\u06c1\u0631)", "ur") == TOKYO
    assert X.clean_label("k" + ARABIC_YEH, "ur") is None                           # Latin in an Urdu label
    assert X.clean_label(TOKYO.replace(URDU_YEH, ARABIC_YEH), "ur") == TOKYO        # normalize()d
    assert X.clean_label(TOKYO, "en") is None
    assert X.aliases("Edo|US|Tokyo|Tokyo City|Edo", "en", "Tokyo") == ["Tokyo City"]  # short ones and the label go
    assert X.aliases("", "en", "Tokyo") == []


def test_assemble_keeps_one_clear_fact_per_subject() -> None:
    rows = [row("Q17", "Q1490", "Japan", "Tokyo", JAPAN, TOKYO, altEn="Tokyo Metropolis|Edo"),
            row("Q17", "Q1490", "Japan", "Tokyo", JAPAN, TOKYO, altEn="Tokio"),
            row("Q96", "Q1489", "Mexico", "Mexico City", "\u0645\u06cc\u06a9\u0633\u06cc\u06a9\u0648",
                "\u0645\u06cc\u06a9\u0633\u06cc\u06a9\u0648 \u0633\u0679\u06cc"),
            row("Q183", "Q64", "Germany", "Berlin", "\u062c\u0631\u0645\u0646\u06cc", "\u0628\u0631\u0644\u0646"),
            row("Q183", "Q2", "Germany", "Bonn", "\u062c\u0631\u0645\u0646\u06cc", "\u0628\u0648\u0646"),
            row("Q142", "Q90", "France", "Paris", "\u0641\u0631\u0627\u0646\u0633", "\u067e\u06cc\u0631\u0633"),
            row("Q843", "Q1362", "Pakistan", "Islamabad", PAKISTAN, ISLAMABAD),
            row("Q31", "Q239", "Belgium", "Brussels", "\u0628\u06cc\u0644\u062c\u06cc\u0645", "Brussels")]
    facts, dropped = X.assemble(X.BY_NAME["capital"], rows, FactIndex())
    assert [f["s_en"] for f in facts] == ["Japan"]
    assert facts[0]["alt_en"] == ["Tokyo Metropolis", "Tokio"]
    assert dropped == {"name_in_name": 1, "several_objects": 1, "fewshot_fact": 1, "eval_fact": 1, "label_script": 1}

    currency = [row("Q17", "Q8146", "Japan", "Japanese yen", JAPAN, YEN)]          # an adjective is not the name
    assert len(X.assemble(X.BY_NAME["currency"], currency, FactIndex())[0]) == 1

    contested = [row("Q801", "Q1218", "Israel", "Jerusalem", "\u0627\u0633\u0631\u0627\u0626\u06cc\u0644",
                     "\u06cc\u0631\u0648\u0634\u0644\u0645"),
                 row("Q865", "Q1867", "Taiwan", "Taipei", "\u062a\u0627\u0626\u06cc\u0648\u0627\u0646",
                     "\u062a\u0627\u0626\u06cc\u067e\u06d2")]
    assert X.assemble(X.BY_NAME["capital"], contested, FactIndex()) == ([], {"contested": 2})

    people = [row("Q1", "Q17", "A B", "Japan", "\u0627\u06d2 \u0628\u06cc", JAPAN, g=WD + "Q6581072"),
              row("Q2", "Q17", "C D", "Japan", "\u0633\u06cc \u0688\u06cc", JAPAN)]
    facts, dropped = X.assemble(X.BY_NAME["birth_country"], people, FactIndex())
    assert [f["gender"] for f in facts] == ["f"] and dropped == {"gender": 1}


def test_examples_ask_each_fact_six_ways_in_the_right_languages() -> None:
    f = fact()
    exs = X.examples(f)
    assert [e["task"] for e in exs] == [f"crosslingual {c}" for c in X.COMBOS]
    assert len({e["id"] for e in exs}) == 6 and exs == X.examples(f)              # deterministic
    boiler = boilerplate_patterns()
    for e in exs:
        msgs = e["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"] * (len(msgs) // 2)
        assert [language_of(m["content"]) for m in msgs if m["role"] == "assistant"] == e["reply_langs"]
        assert reject_reason({**e, "messages": msgs}, Filters(), boiler) is None
        replies = [m["content"] for m in msgs if m["role"] == "assistant"]
        assert all((TOKYO if lang == "ur" else "Tokyo") in r for r, lang in zip(replies, e["reply_langs"]))
    by = {e["task"].split()[1]: e for e in exs}
    assert language_of(by["ur"]["messages"][0]["content"]) == "ur" and language_of(by["en"]["messages"][0]["content"]) == "en"
    assert by["en>ur"]["reply_langs"] == ["ur"] and by["ur>en"]["reply_langs"] == ["en"]
    for combo in ("en+ur", "ur+en"):                                               # the same answer, then translated
        first, second = (m["content"] for m in by[combo]["messages"] if m["role"] == "assistant")
        k = [X.answer(f, combo[:2], i) for i in range(3)].index(first)
        assert second == X.answer(f, combo[3:], k)
    women = fact("birth_country", s_en="A B", o_en="Japan", s_ur="\u0627\u06d2 \u0628\u06cc", o_ur=JAPAN, gender="f")
    assert X.question(women, "ur").endswith("\u06cc\u06ba\u061f")                  # ... paida huin?


def test_probe_items_and_split() -> None:
    pool = [fact(s=f"Q{i}", o=f"Q{100 + i}", s_en=f"Land {i}", o_en=f"City {i}", s_ur=f"\u0645\u0644\u06a9 {i}",
                 o_ur=f"\u0634\u06c1\u0631 {i}") for i in range(6)]
    pool[0]["o_en"] = "Washington, D.C."
    item = X.probe_item(pool[0], pool)
    assert item["en"]["options"][0] == "Washington, D.C." and len(set(item["en"]["options"])) == 4
    assert item["en"]["answers"] == ["Washington, D.C.", "Washington"]
    wrong = [o.split()[-1] for o in item["en"]["options"][1:]]
    assert [o.split()[-1] for o in item["ur"]["options"][1:]] == wrong             # the same objects in both languages
    with pytest.raises(ValueError):
        X.probe_item(pool[0], pool[:3])
    assert X.split_of(fact("director")) == "probe"
    shares = [X.split_of(fact(s=f"Q{i}")) for i in range(2000)]
    assert 0.15 < shares.count("probe") / len(shares) < 0.25


def test_sft_facts_are_known_by_every_start_model_and_capped_per_relation(monkeypatch) -> None:
    monkeypatch.setattr(X, "MAX_SFT_FACTS", 5)
    facts = [fact(relation, s=f"Q{i}") for relation in ("capital", "currency") for i in range(40)]
    train = [f for f in facts if X.split_of(f) == "train"]
    everyone = {f["id"] for f in facts}
    chosen = X.sft_facts(facts, {"base": everyone, "cpt-u75": everyone})
    assert [sum(f["relation"] == r for f in chosen) for r in ("capital", "currency")] == [5, 5]
    assert all(X.split_of(f) == "train" for f in chosen)
    assert chosen == X.sft_facts(list(reversed(facts)), {"base": everyone, "cpt-u75": everyone})   # order-free
    some = {f["id"] for f in train[:3]}
    assert X.sft_facts(facts, {"base": everyone, "cpt-u75": some}) == sorted(train[:3], key=lambda f: f["id"])
