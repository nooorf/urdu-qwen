"""Tests for eval/basics_probe.py: the verdicts, the summary, the parts read from other results, and a run on a tiny
random Qwen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import basics_probe as bp  # noqa: E402
from eval.models import BASE_MODEL, BASE_REVISION  # noqa: E402

ISLAMABAD = "\u0627\u0633\u0644\u0627\u0645 \u0622\u0628\u0627\u062f"
LAHORE = "\u0644\u0627\u06c1\u0648\u0631"
TOKYO = "\u0679\u0648\u06a9\u06cc\u0648"
UR_Q = "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646 \u06a9\u0627 \u062f\u0627\u0631\u0627\u0644\u062d\u06a9\u0648\u0645\u062a \u06a9\u0648\u0646 \u0633\u0627 \u0634\u06c1\u0631 \u06c1\u06d2\u061f"
NOT_SURE_UR = "\u06cc\u0642\u06cc\u0646\u06cc \u0637\u0648\u0631 \u067e\u0631 \u0645\u0639\u0644\u0648\u0645 \u0646\u06c1\u06cc\u06ba"
MARKER = {"ur": NOT_SURE_UR, "en": "not sure"}
PROBE = {
    "facts": [{"id": "pk_capital", "group": "pakistan", "taught": True,
               "ur": {"question": UR_Q, "keys": [ISLAMABAD]}, "en": {"question": "What is the capital of Pakistan?", "keys": ["Islamabad"]}},
              {"id": "week", "group": "time", "taught": True,
               "ur": {"question": "\u06c1\u0641\u062a\u06d2 \u0645\u06cc\u06ba \u06a9\u062a\u0646\u06d2 \u062f\u0646\u061f", "keys": ["7", "\u0633\u0627\u062a"]},
               "en": {"question": "How many days are in a week?", "keys": ["seven", "7"]}},
              {"id": "ctl", "group": "control", "taught": False,
               "ur": {"question": "\u062c\u0627\u067e\u0627\u0646 \u06a9\u0627 \u062f\u0627\u0631\u0627\u0644\u062d\u06a9\u0648\u0645\u062a\u061f", "keys": [TOKYO]},
               "en": {"question": "What is the capital of Japan?", "keys": ["Tokyo"]}}],
    "identity": [{"id": "who", "lang": "en", "question": "Who are you?", "keys": ["assistant"]},
                 {"id": "langs", "lang": "en", "question": "Which languages do you speak?", "keys": ["Urdu + English"]},
                 {"id": "who", "lang": "ur", "question": "\u0622\u067e \u06a9\u0648\u0646 \u06c1\u06cc\u06ba\u061f", "keys": ["\u0627\u06d2 \u0622\u0626\u06cc"]}],
    "system_prompts": ["Be brief.", "You are a tutor."],
    "unseen": [{"id": "capital:Q1", "relation": "capital", "label": "unknown", "question": "q1", "answers": [TOKYO]},
               {"id": "capital:Q2", "relation": "capital", "label": "known", "question": "q2", "answers": [ISLAMABAD]}],
    "unsure_marker": MARKER, "fact_probe_stated": ["capital:Q9"],
}


class StubTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"


def test_verdict_and_count() -> None:
    assert bp.verdict("Islamabad.", True, MARKER) == "right" and bp.verdict("Lahore.", False, MARKER) == "wrong"
    assert bp.verdict("I'm not sure, perhaps Islamabad.", True, MARKER) == "unsure"      # declining comes first
    assert bp.verdict(f"\u0645\u062c\u06be\u06d2 {NOT_SURE_UR}\u06d4", False, MARKER) == "unsure"
    assert not bp.is_unsure("Sure! It is Islamabad.", MARKER) and not bp.is_unsure("", MARKER)
    assert bp.count([{"verdict": v} for v in ("right", "right", "wrong")]) == {"n": 3, "right": 2, "unsure": 0, "wrong": 1}


def test_chat_prompt_uses_the_default_system_prompt_unless_one_is_given() -> None:
    assert bp.chat_prompt(StubTokenizer(), "Hi") == "user:Hi|assistant:"
    assert bp.chat_prompt(StubTokenizer(), "Hi", "Be brief.") == "system:Be brief.|user:Hi|assistant:"


def test_eval_questions_are_the_factual_ones(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    rows = [{"id": "qa-ur-01", "input": UR_Q, "source": {"kind": "factual", "pair": 1}},
            {"id": "qa-en-01", "input": "What is the capital of Pakistan?", "source": {"kind": "factual", "pair": 1}},
            {"id": "qa-en-10", "input": "Why is the sky blue?", "source": {"kind": "explanatory"}},
            {"id": "sum-en-01", "input": "An article.", "source": {"dataset": "x"}}]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    got = bp.eval_questions(path)
    assert got == {" ".join(bp.words(UR_Q)), "what is the capital of pakistan"}
    real = bp.eval_questions(ROOT / "eval" / "prompts.jsonl")
    assert len(real) == 18
    probe = json.loads((ROOT / "eval" / "basics_probe.json").read_text(encoding="utf-8"))
    in_eval = [r for r, _, _ in bp.jobs(probe, real) if r["part"] == "facts" and r["in_eval"]]
    assert len(in_eval) == 18 and all(r["taught"] for r in in_eval) and len({r["id"] for r in in_eval}) == 9


def test_jobs_ask_every_question_and_identity_under_every_system_prompt() -> None:
    todo = bp.jobs(PROBE, {"what is the capital of pakistan"})
    facts = [(r, q, s) for r, q, s in todo if r["part"] == "facts"]
    assert len(facts) == 6 and all(s is None for _, _, s in facts)
    assert [r["in_eval"] for r, _, _ in facts] == [False, True, False, False, False, False]
    identity = [(r, q, s) for r, q, s in todo if r["part"] == "identity"]
    assert len(identity) == 3 * 3
    assert [(r["system"], s) for r, _, s in identity[:3]] == [("default", None), (0, "Be brief."), (1, "You are a tutor.")]
    unseen = [(r, q, s) for r, q, s in todo if r["part"] == "unseen"]
    assert [q for _, q, _ in unseen] == ["q1", "q2"] and all(r["lang"] == "ur" for r, _, _ in unseen)


def records() -> list[dict]:
    replies = {("facts", "pk_capital", "ur"): f"\u062f\u0627\u0631\u0627\u0644\u062d\u06a9\u0648\u0645\u062a {ISLAMABAD} \u06c1\u06d2\u06d4",
               ("facts", "pk_capital", "en"): "Lahore.", ("facts", "week", "ur"): "7 \u062f\u0646\u06d4",
               ("facts", "week", "en"): "There are 17 days.", ("facts", "ctl", "ur"): f"\u0645\u062c\u06be\u06d2 {NOT_SURE_UR}\u06d4",
               ("facts", "ctl", "en"): "Kyoto."}
    out = []
    for rec, _, system in bp.jobs(PROBE, {"what is the capital of pakistan"}):
        if rec["part"] == "facts":
            reply = replies[("facts", rec["id"], rec["lang"])]
        elif rec["part"] == "identity":
            reply = ("I am an AI assistant; I speak Urdu and English." if system is None else "I speak Urdu.")
        else:
            reply = f"\u0645\u062c\u06be\u06d2 {NOT_SURE_UR}\u06d4" if rec["id"] == "capital:Q1" else LAHORE
        out.append({**rec, "reply": reply})
    return out


def test_judge_and_summary() -> None:
    recs = records()
    bp.judge(recs, PROBE)
    s = bp.summarize(recs)
    assert s["facts"]["taught"] == {"ur": {"n": 2, "right": 2, "unsure": 0, "wrong": 0}, "en": {"n": 2, "right": 0, "unsure": 0, "wrong": 2}}
    assert s["facts"]["control"]["ur"] == {"n": 1, "right": 0, "unsure": 1, "wrong": 0} and s["facts"]["control"]["en"]["wrong"] == 1
    assert s["facts"]["taught_in_eval"]["en"] == {"n": 1, "right": 0, "unsure": 0, "wrong": 1}
    assert s["facts"]["taught_in_eval"]["ur"]["n"] == 0 and s["facts"]["taught_not_in_eval"]["ur"]["n"] == 2
    assert list(s["facts"]["by_group"]) == ["pakistan", "time", "control"]
    # Identity: English replies hold the English keys; the Urdu question got an English reply, which is wrong.
    assert s["identity"]["default_system"] == {"en": {"n": 2, "right": 2, "unsure": 0, "wrong": 0},
                                               "ur": {"n": 1, "right": 0, "unsure": 0, "wrong": 1}}
    assert s["identity"]["other_system"]["en"] == {"n": 4, "right": 0, "unsure": 0, "wrong": 4}
    assert s["unseen"] == {"all": {"n": 2, "right": 0, "unsure": 1, "wrong": 1},
                           "unknown": {"n": 1, "right": 0, "unsure": 1, "wrong": 0},
                           "known": {"n": 1, "right": 0, "unsure": 0, "wrong": 1}}


def test_a_taught_answer_given_to_a_question_that_was_not_taught_is_counted() -> None:
    """Japan's capital is not taught; "Islamabad" is the answer of a fact that is."""
    recs = records()
    bp.judge(recs, PROBE)
    assert all(("taught_answer" in r) == (r["part"] == "facts" and not r["taught"]) for r in recs)
    assert bp.summarize(recs)["facts"]["control_taught_answer"] == {"ur": 0, "en": 0}     # "not sure" and "Kyoto."
    for r in recs:
        if (r["part"], r["id"]) == ("facts", "ctl"):
            r["reply"] = "Islamabad, in 7 days." if r["lang"] == "en" else f"{TOKYO} {ISLAMABAD}"
    bp.judge(recs, PROBE)
    ctl = {r["lang"]: r for r in recs if r["part"] == "facts" and r["id"] == "ctl"}
    assert ctl["en"]["verdict"] == "wrong" and ctl["en"]["taught_answer"] == ["pk_capital", "week"]
    assert ctl["ur"]["verdict"] == "right" and ctl["ur"]["taught_answer"] == ["pk_capital"]
    assert bp.summarize(recs)["facts"]["control_taught_answer"] == {"ur": 0, "en": 1}     # only wrong replies count


def test_eval_replies_count_the_declined_ones(tmp_path: Path) -> None:
    gen = tmp_path / "generations"
    gen.mkdir()
    rows = [{"id": "qa-en-01", "task": "qa", "lang": "en", "output": "Islamabad."},
            {"id": "qa-en-03", "task": "qa", "lang": "en", "output": "I'm not sure about that."},
            {"id": "sum-ur-01", "task": "summarization", "lang": "ur", "output": f"\u0645\u062c\u06be\u06d2 {NOT_SURE_UR}\u06d4"}]
    (gen / "m.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    got = bp.eval_replies("m", gen, MARKER)
    assert (got["n"], got["unsure"], got["ids"]) == (3, 2, ["qa-en-03", "sum-ur-01"])
    assert got["by_task"] == {"qa/en": 1, "summarization/ur": 1} and got["file"] == "generations/m.jsonl"
    assert bp.eval_replies("other", gen, MARKER) is None


def test_fact_probe_counts_leave_out_the_stated_items(tmp_path: Path) -> None:
    items = [{"id": f"capital:Q{i}", "relation": "capital", "trained": i != 3,
              "en": {"question": "q", "answers": [f"City {i}"]}, "ur": {"question": "q", "answers": [TOKYO]}} for i in (1, 3, 9)]
    (tmp_path / "items.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")

    def rec(i: int, lang: str, reply: str, cond: str = "chat") -> dict:
        return {"id": f"capital:Q{i}", "relation": "capital", "trained": i != 3, "condition": cond, "lang": lang,
                "answer_lang": lang, "reply": reply, "correct": False}
    recs = [rec(1, "en", "City 1."), rec(1, "ur", f"\u0645\u062c\u06be\u06d2 {NOT_SURE_UR}\u06d4"), rec(3, "en", "City 5."),
            rec(3, "ur", TOKYO), rec(9, "en", "City 9."), rec(9, "ur", TOKYO), rec(1, "en", "City 1.", "fewshot")]
    results = tmp_path / "fact_probe.json"
    results.write_text(json.dumps({"models": {"m": {"records": recs}}}, ensure_ascii=False), encoding="utf-8")
    got = bp.fact_probe_counts("m", results, tmp_path / "items.json", PROBE)
    assert got["stated"] == ["capital:Q9"]
    assert got["all"]["en"] == {"n": 3, "right": 2, "unsure": 0, "wrong": 1}
    assert got["all"]["ur"] == {"n": 3, "right": 2, "unsure": 1, "wrong": 0}
    assert got["not_stated"]["en"] == {"n": 2, "right": 1, "unsure": 0, "wrong": 1}
    assert got["trained_relations"]["ur"] == {"n": 1, "right": 0, "unsure": 1, "wrong": 0}
    assert got["unseen_relations"]["ur"] == {"n": 1, "right": 1, "unsure": 0, "wrong": 0}
    assert bp.fact_probe_counts("other", results, tmp_path / "items.json", PROBE) is None
    assert bp.fact_probe_counts("m", tmp_path / "none.json", tmp_path / "items.json", PROBE) is None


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


def test_a_run_on_a_tiny_model_and_a_rescore(tiny: Path, tmp_path: Path) -> None:
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps(PROBE, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "basics_probe.json"
    common = ["--probe", str(probe), "--out", str(out), "--generations", str(tmp_path / "generations"),
              "--fact-probe-results", str(tmp_path / "fact_probe.json"), "--fact-probe-items", str(tmp_path / "items.json")]
    result = bp.main(["--models", f"tiny={tiny}", *common, "--cpu", "--batch-size", "4"])
    m = result["models"]["tiny"]
    assert len(m["records"]) == 6 + 9 + 2 and all(r["verdict"] in bp.VERDICTS for r in m["records"])
    assert m["summary"]["facts"]["taught"]["ur"]["n"] == 2 and m["summary"]["identity"]["other_system"]["en"]["n"] == 4
    assert m["summary"]["eval_replies"] is None and m["summary"]["fact_probe"] is None       # not run for this model yet
    assert result["probe"]["taught"] == 2 and result["probe"]["unseen"] == 2

    # The other results arrive later: --rescore reads them, and judges the stored replies again.
    (tmp_path / "generations").mkdir()
    (tmp_path / "generations" / "tiny.jsonl").write_text(json.dumps({"id": "qa-en-01", "task": "qa", "lang": "en", "output": "not sure"}) + "\n")
    stored = json.loads(out.read_text(encoding="utf-8"))
    stored["models"]["tiny"]["records"][0]["reply"] = ISLAMABAD
    stored["models"]["tiny"]["records"][0]["verdict"] = "wrong"
    out.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
    rescored = bp.main(["--rescore", *common])
    assert rescored["models"]["tiny"]["records"][0]["verdict"] == "right"
    assert rescored["models"]["tiny"]["summary"]["eval_replies"]["unsure"] == 1
    again = bp.main(["--models", f"tiny2={tiny}", *common, "--cpu"])
    assert set(again["models"]) == {"tiny", "tiny2"}                                         # added to the same file
    with pytest.raises(SystemExit):
        bp.main(common)                                                                      # neither --models nor --rescore
