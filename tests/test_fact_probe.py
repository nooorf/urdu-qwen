"""Tests for eval/fact_probe.py: the summary, and a run on a tiny random Qwen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import fact_probe as fp  # noqa: E402
from eval.models import BASE_MODEL, BASE_REVISION  # noqa: E402

TOKYO = "\u0679\u0648\u06a9\u06cc\u0648"


def rec(i: str, cond: str, lang: str, ok: bool, trained: bool = True) -> dict:
    return {"id": i, "relation": "capital", "trained": trained, "condition": cond, "lang": lang, "answer_lang": lang,
            "reply": "", "correct": ok}


def test_summary_counts_and_urdu_given_english() -> None:
    records = [rec("a", "chat", "en", True), rec("a", "chat", "ur", True), rec("b", "chat", "en", True),
               rec("b", "chat", "ur", False), rec("c", "chat", "en", False, trained=False), rec("c", "chat", "ur", True, trained=False)]
    s = fp.summarize(records)["chat"]
    assert s["en"]["all"] == {"correct": 2, "of": 3, "accuracy": 0.6667, "chance": 0.0}    # no chance values set
    assert s["ur"]["trained"]["correct"] == 1 and s["ur"]["untrained"]["correct"] == 1
    assert s["ur_given_en"] == {"ur_correct": 1, "en_correct": 2, "share": 0.5}     # c is right in Urdu only
    assert s["by_relation"] == {"capital": {"ur": {"correct": 2, "of": 3, "chance": 0.0},
                                            "en": {"correct": 2, "of": 3, "chance": 0.0}}}


def test_chance_is_what_the_replies_score_on_random_items_of_their_relation() -> None:
    names = ["France", "Germany", "Italy"]
    items = [{"id": f"birth_country:Q{i}", "relation": "birth_country", "trained": True,
              "en": {"answers": [n], "options": [n, "A", "B", "C"]}, "ur": {"answers": [TOKYO], "options": [TOKYO] * 4}}
             for i, n in enumerate(names)]

    def run(replies: list[str]) -> dict:
        records = [{"id": it["id"], "relation": "birth_country", "trained": True, "condition": "chat", "lang": "en",
                    "answer_lang": "en", "reply": rep, "correct": fp.is_right(rep, it["en"]["answers"], "en")}
                   for it, rep in zip(items, replies)]
        records.append({"id": items[0]["id"], "relation": "birth_country", "trained": True, "condition": "choice",
                        "lang": "en", "answer_lang": "en", "reply": "France", "correct": True, "margin": 1.0})
        fp.add_chance(records, items)
        return fp.summarize(records)

    same = run(["Born in France."] * 3)                       # one default answer: right once, as chance has it
    assert same["chat"]["en"]["all"]["correct"] == 1 and same["chat"]["en"]["all"]["chance"] == 1.0
    known = run([f"Born in {n}." for n in names])            # each right, and each right for its own item only
    assert known["chat"]["en"]["all"]["correct"] == 3 and known["chat"]["en"]["all"]["chance"] == 1.0
    assert known["choice"]["en"]["all"]["chance"] == 0.25     # one option in four
    assert fp.summarize([])["choice"]["ur_given_en"]["share"] is None


TURKEY, TURKISH, HINDI = "\u062a\u0631\u06a9\u06cc\u06c1", "\u062a\u0631\u06a9\u06cc", "\u06c1\u0646\u062f\u06cc"
ELBRUS, RUSSIA = "\u0627\u0644\u0628\u0631\u0648\u0633", "\u0631\u0648\u0633"
ISLAMABAD = "\u0627\u0633\u0644\u0627\u0645 \u0622\u0628\u0627\u062f"
AFRICA_ALEF, AFRICA_HEH = "\u0627\u0641\u0631\u06cc\u0642\u0627", "\u0627\u0641\u0631\u06cc\u0642\u06c1"
OF, OFFICIAL_LANGUAGE, IS, IN, LIES = ("\u06a9\u06cc", "\u0633\u0631\u06a9\u0627\u0631\u06cc \u0632\u0628\u0627\u0646",
                                       "\u06c1\u06d2\u06d4", "\u0645\u06cc\u06ba", "\u0648\u0627\u0642\u0639 \u06c1\u06d2\u06d4")


def test_urdu_answers_are_matched_as_whole_words() -> None:
    restated = f"{TURKEY} {OF} {OFFICIAL_LANGUAGE} {HINDI} {IS}"          # "Turkey's official language is Hindi."
    assert not fp.ur_has_answer(restated, [TURKISH])
    assert fp.ur_has_answer(f"{TURKEY} {OF} {OFFICIAL_LANGUAGE} {TURKISH} {IS}", [TURKISH])
    assert not fp.ur_has_answer(f"{ELBRUS} {IN} {LIES}", [RUSSIA])
    assert fp.ur_has_answer(f"{RUSSIA}\u06d4", [RUSSIA])                     # before the full stop
    joined = ISLAMABAD.replace(" ", "")
    assert fp.ur_has_answer(joined, [ISLAMABAD]) and fp.ur_has_answer(ISLAMABAD, [joined])
    assert fp.ur_has_answer(f"{AFRICA_HEH} {IN}", [AFRICA_ALEF]) and fp.ur_has_answer(AFRICA_ALEF, [AFRICA_HEH])
    assert not fp.ur_has_answer("", [RUSSIA]) and not fp.ur_has_answer(RUSSIA, [])
    assert fp.is_right("It is Tokyo.", ["Tokyo"], "en") and not fp.is_right("Tokyo-ish", ["Tokyo-i"], "ur")


def test_rescore_judges_the_stored_replies_again() -> None:
    item = {"id": "official_language:Q43", "relation": "official_language", "trained": True,
            "en": {"answers": ["Turkish"], "options": ["Turkish", "A", "B", "C"]},
            "ur": {"answers": [TURKISH], "options": [TURKISH, "A", "B", "C"]}}
    records = [{"id": item["id"], "relation": "official_language", "trained": True, "condition": "fewshot",
                "lang": "ur", "answer_lang": "ur", "reply": f"{TURKEY} {OF} {OFFICIAL_LANGUAGE} {HINDI} {IS}", "correct": True},
               {"id": item["id"], "relation": "official_language", "trained": True, "condition": "choice",
                "lang": "ur", "answer_lang": "ur", "reply": TURKEY, "correct": True, "margin": 1.0}]
    result = fp.rescore({"models": {"m": {"records": records, "summary": {}}}}, [item])
    assert [r["correct"] for r in result["models"]["m"]["records"]] == [False, True]   # choice is left as it was
    assert result["models"]["m"]["summary"]["fewshot"]["ur"]["all"]["correct"] == 0
    assert result["matching"] == fp.MATCHING


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    import torch
    import transformers
    try:
        tok = transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")
    path = tmp_path_factory.mktemp("tiny")
    config = transformers.Qwen2Config(vocab_size=151_936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def test_a_run_on_a_tiny_model(tiny: Path, tmp_path: Path) -> None:
    items = [{"id": f"capital:Q{i}", "relation": "capital", "trained": i % 2 == 0,
              "en": {"question": f"What is the capital city of Land {i}?", "answers": [f"City {i}"],
                     "options": [f"City {i}", "City 7", "City 8", "City 9"]},
              "ur": {"question": f"\u0645\u0644\u06a9 {i} \u06a9\u0627 \u062f\u0627\u0631\u0627\u0644\u062d\u06a9\u0648\u0645\u062a \u06a9\u06cc\u0627 \u06c1\u06d2\u061f",
                     "answers": [TOKYO], "options": [TOKYO, "\u0627", "\u0628", "\u067e"]}} for i in range(3)]
    path = tmp_path / "items.json"
    path.write_text(json.dumps({"items": items}, ensure_ascii=False))
    out = tmp_path / "fact_probe.json"
    result = fp.main(["--models", f"tiny={tiny}", "--items", str(path), "--out", str(out), "--cpu", "--batch-size", "2"])
    m = result["models"]["tiny"]
    assert len(m["records"]) == 3 * 2 * len(fp.CONDITIONS)
    assert {r["condition"] for r in m["records"]} == set(fp.CONDITIONS)
    cross = [r for r in m["records"] if r["condition"] == "chat_cross"]
    assert all(r["answer_lang"] != r["lang"] for r in cross)
    assert all("\n" not in r["reply"] for r in m["records"] if r["condition"] == "fewshot")
    assert m["summary"]["chat"]["en"]["trained"]["of"] == 2 and m["summary"]["chat"]["en"]["untrained"]["of"] == 1
    again = fp.main(["--models", f"tiny2={tiny}", "--items", str(path), "--out", str(out), "--cpu", "--limit", "3"])
    assert set(again["models"]) == {"tiny", "tiny2"}                               # added to the same file
    rescored = fp.main(["--models", "unused", "--items", str(path), "--out", str(out), "--rescore"])
    assert set(rescored["models"]) == {"tiny", "tiny2"} and rescored["matching"] == fp.MATCHING
