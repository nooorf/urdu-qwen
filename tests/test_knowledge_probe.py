"""Tests for eval/knowledge_probe.py: answer matching, the probe data against the eval's QA items, the few-shot
prompt, option log-probabilities, and a run on a tiny random Qwen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import knowledge_probe as kp  # noqa: E402
from eval.models import BASE_MODEL, BASE_REVISION  # noqa: E402
from normalize import normalize  # noqa: E402

ISLAMABAD = "".join(map(chr, (0x627, 0x633, 0x644, 0x627, 0x645, 0x20, 0x622, 0x628, 0x627, 0x62F)))
ZWNJ, ARABIC_KAF, KEHEH = chr(0x200C), chr(0x643), chr(0x6A9)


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


def test_urdu_answers_ignore_spaces_and_character_forms() -> None:
    assert kp.has_answer(f"x {ISLAMABAD} y", [ISLAMABAD])
    assert kp.has_answer(ISLAMABAD.replace(" ", ZWNJ), [ISLAMABAD])          # joined with a ZWNJ
    assert kp.has_answer(ISLAMABAD.replace(" ", ""), [ISLAMABAD])
    word = KEHEH + chr(0x631)                                                  # an Urdu word with keheh
    assert kp.has_answer(ARABIC_KAF + chr(0x631), [word])                     # typed with Arabic kaf
    assert not kp.has_answer("Islamabad", [ISLAMABAD])


def test_latin_answers_are_whole_words_and_case_blind() -> None:
    assert kp.has_answer("It is mars.", ["Mars"])
    assert not kp.has_answer("A marsh.", ["Mars"])
    assert kp.has_answer("CO\u2082 from the air", ["CO2"])                     # NFKC: subscript two
    assert kp.has_answer(f"{ISLAMABAD} K2", ["K2"])                            # a Latin name in an Urdu reply
    assert kp.has_answer("Neil Armstrong (1969)", ["Armstrong"])


def test_probe_data_covers_the_factual_qa_items() -> None:
    data = kp.read_data(kp.DATA)
    qa = {json.loads(line)["pair"]: json.loads(line) for line in (ROOT / "eval" / "qa_items.jsonl").open(encoding="utf-8")}
    assert sorted(data["by_pair"]) == list(kp.PAIRS) == [p for p, r in sorted(qa.items()) if r["kind"] == "factual"]
    for pair, item in data["by_pair"].items():
        for lang in kp.LANGS:
            entry = item[lang]
            assert len(entry["options"]) == 4 and len(set(entry["options"])) == 4
            assert kp.has_answer(entry["options"][0], entry["answers"]), (pair, lang)   # the first option is right
            assert not any(kp.has_answer(o, entry["answers"]) for o in entry["options"][1:]), (pair, lang)
            assert kp.has_answer(qa[pair][lang]["reference"], entry["answers"]), (pair, lang)  # the eval's reference
            if lang == "ur":
                for text in entry["answers"] + entry["options"]:
                    assert normalize(text) == text, (pair, text)


def test_fewshot_examples_are_not_eval_questions() -> None:
    data = kp.read_data(kp.DATA)
    questions = {line["prompt"] for line in map(json.loads, (ROOT / "eval" / "prompts.jsonl").open(encoding="utf-8"))}
    for lang in kp.LANGS:
        assert len(data["fewshot"][lang]) == 3
        for q, a in data["fewshot"][lang]:
            assert q not in questions and a
            if lang == "ur":
                assert normalize(q) == q and normalize(a) == a


def test_fewshot_prompt_ends_with_the_answer_label() -> None:
    data = kp.read_data(kp.DATA)
    prompt = kp.fewshot_prompt(data, "en", "Who?")
    assert prompt.startswith("Question: What is the capital of France?\nAnswer: Paris.\n\n")
    assert prompt.endswith("\n\nQuestion: Who?\nAnswer:")


def test_option_logprobs_match_a_direct_computation(tiny: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    model = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32).eval()
    got = kp.option_logprobs(model, tok, "Question: x?\nAnswer:", ["Mars", "Venus and more"], ".", "cpu")
    for option, lp in zip(["Mars", "Venus and more"], got):
        ctx = tok("Question: x?\nAnswer:", add_special_tokens=False)["input_ids"]
        cont = tok(f" {option}.", add_special_tokens=False)["input_ids"]
        ids = torch.tensor([ctx + cont])
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits.float(), -1)[0]
        want = sum(float(logp[len(ctx) - 1 + i, t]) for i, t in enumerate(cont))
        assert lp == pytest.approx(want, abs=1e-4)


def test_probe_runs_on_a_tiny_model(tiny: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(kp, "DECODING", {"do_sample": False, "repetition_penalty": 1.1, "max_new_tokens": 6})
    monkeypatch.setattr(kp, "SHORT", {"max_new_tokens": 4})
    monkeypatch.setattr(kp, "FEWSHOT_TOKENS", 4)
    gen = tmp_path / "gens"
    gen.mkdir()
    (gen / "tiny.jsonl").write_text(json.dumps({"id": "qa-en-01", "output": "Islamabad"}) + "\n", encoding="utf-8")
    out = tmp_path / "probe.json"
    result = kp.main(["--models", f"tiny={tiny}", "--pairs", "1", "2", "--cpu", "--out", str(out),
                      "--generations", str(gen), "--judge-dir", str(tmp_path / "none")])
    m = result["models"]["tiny"]
    assert set(m["correct"]) == {"chat", "chat_norp", "chat_cross", "fewshot", "choice", "choice_norm"}
    assert all(set(cell) == {"ur", "en"} and all(0 <= v <= 2 for v in cell.values()) for cell in m["correct"].values())
    assert len(m["items"]) == 2 * 2 * 5 and m["same_as_eval_replies"]["compared"] == 1
    assert result["stored_eval_replies"]["tiny"]["en"]["answer_found"] == 1
    # a second model is added to the same file; the first stays
    again = kp.main(["--models", f"tiny2={tiny}", "--pairs", "1", "2", "--cpu", "--out", str(out),
                     "--generations", str(gen), "--judge-dir", str(tmp_path / "none")])
    assert set(again["models"]) == {"tiny", "tiny2"}
    assert again["models"]["tiny2"]["correct"] == m["correct"]                  # deterministic
