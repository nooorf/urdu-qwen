"""Tests for prep/build_sft_data.py and prep/sft_sources.py (synthetic data, no network)."""

from __future__ import annotations

import bz2
import gzip
import io
import json
import random
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from normalize import normalize
from prep import sft_sources as S
from prep.build_sft_data import (Filters, boilerplate_patterns, build, clean, data_card, eval_index, eval_texts, language_of,
                                 language_reason, normalize_paragraphs, reject_reason, select_source,
                                 translation_target, urdu_share)
from prep.decontam import NgramIndex

LETTERS = [chr(c) for c in (0x0627, 0x0628, 0x067E, 0x062A, 0x0679, 0x062C, 0x0686, 0x062D, 0x062F, 0x0631, 0x0633, 0x0634, 0x0641, 0x0642, 0x06A9, 0x06AF, 0x0644, 0x0645, 0x0646, 0x0648)]
ARABIC_YEH, URDU_YEH, FULL_STOP = chr(0x064A), chr(0x06CC), chr(0x06D4)
TEXT = S.urdu_text()
ENGLISH_UR = TEXT["language_names"]["en"][0]["text"]
URDU_UR = TEXT["language_names"]["ur"][0]["text"]
TARJUMA = TEXT["translation_words"][0]["text"]
F = Filters()
BOILER = boilerplate_patterns()


def urdu(n: int = 8, seed: int = 0) -> str:
    rng = random.Random(seed)
    return " ".join("".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 6))) for _ in range(n)) + FULL_STOP


def english(n: int = 8, seed: int = 0) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice("the cat sat on a mat while dog ran far away".split()) for _ in range(n)) + "."


def conv(*turns: str) -> list[dict[str, str]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


def rec(*turns: str, task: str = "general", **kw) -> dict:
    return {"id": "1", "task": task, "messages": conv(*turns), **kw}


class StubTokenizer:
    """One token per whitespace-separated word of the rendered chat."""

    def apply_chat_template(self, messages, tokenize=False):
        return " ".join(f"<{m['role']}> {m['content']}" for m in messages)

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}


# Text helpers

def test_normalize_paragraphs_keeps_paragraph_breaks() -> None:
    a, b = urdu(4, 1), urdu(4, 2)
    text = f"  {a} {ARABIC_YEH}\r\n\r\n\n {b}\n\n\n"
    out = normalize_paragraphs(text)
    assert out == normalize(f"{a} {ARABIC_YEH}") + "\n\n" + normalize(b)
    assert URDU_YEH in out and ARABIC_YEH not in out
    assert normalize_paragraphs(out) == out


def test_clean_normalizes_only_the_urdu_half() -> None:
    msgs = conv(f"x {ARABIC_YEH} ", " y\r\nz ")
    assert clean(msgs, "ur")[0]["content"] == f"x {URDU_YEH}"
    assert clean(msgs, "en") == conv(f"x {ARABIC_YEH}", "y\nz")


def test_urdu_share_and_language() -> None:
    assert urdu_share(urdu()) == 1.0
    assert urdu_share(english()) == 0.0
    assert urdu_share("123 + 4 = 127" + FULL_STOP) is None
    assert language_of(urdu() + " Qwen GPU") == "ur"
    assert language_of(english() + " " + LETTERS[0]) == "en"
    assert language_of("42") is None


def test_translation_target() -> None:
    assert translation_target(f"Translate this Urdu sentence into English: '{urdu()}'") == "en"
    assert translation_target(f"What is the Urdu translation of '{english()}'?") == "ur"
    assert translation_target(f"{urdu(3)} {ENGLISH_UR} {TARJUMA} '{urdu()}'") == "en"
    assert translation_target(f"{urdu(3)} {URDU_UR} {TARJUMA} '{english()}'") == "ur"
    # No language named: opposite to the quoted text.
    assert translation_target(f"Translate: '{english()}'") == "ur"
    assert translation_target(f"{TARJUMA}: {chr(0x201C)}{urdu()}{chr(0x201D)}") == "en"
    assert translation_target("Translate this please") is None


def test_language_reason() -> None:
    assert language_reason(conv(urdu(), urdu(5, 1)), "general", F) is None
    assert language_reason(conv(urdu(), english()), "general", F) == "wrong_language"
    assert language_reason(conv(english(), urdu()), "general", F) == "wrong_language"
    assert language_reason(conv(urdu(), "42"), "general", F) is None
    assert language_reason(conv(urdu(), urdu(4) + " Python numpy pandas"), "general", F) is None
    assert language_reason(conv(f"Translate into English: '{urdu()}'", english()), "translation", F) is None
    assert language_reason(conv(f"Translate into English: '{urdu()}'", urdu(5, 1)), "translation", F) == "wrong_language"
    assert language_reason(conv("Translate this", english()), "translation", F) == "translation_direction"
    # Every assistant turn of a conversation is checked.
    assert language_reason(conv(english(), english(4, 1), english(4, 2), urdu()), "conversation", F) == "wrong_language"


def test_reject_reasons() -> None:
    assert reject_reason(rec(english(), english(5, 1)), F, BOILER) is None
    assert reject_reason(rec(english(), english(), drop="low_quality"), F, BOILER) == "low_quality"
    assert reject_reason({"id": "1", "task": "", "messages": conv(english())}, F, BOILER) == "bad_structure"
    bad = {"id": "1", "task": "", "messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]}
    assert reject_reason(bad, F, BOILER) == "bad_structure"
    assert reject_reason(rec(english(), ""), F, BOILER) == "empty_turn"
    assert reject_reason(rec(english(), english() + chr(0xFFFD)), F, BOILER) == "replacement_char"
    assert reject_reason(rec(english(), english() + chr(7)), F, BOILER) == "control_char"
    assert reject_reason(rec(english() + " <|im_start|>", english()), F, BOILER) == "special_token"
    assert reject_reason(rec(english(), "As an AI language model, I cannot."), F, BOILER) == "ai_boilerplate"
    assert reject_reason(rec(english(), "I was trained by OpenAI."), F, BOILER) == "ai_boilerplate"
    ur_boiler = TEXT["boilerplate_ur"][0]["text"]
    assert reject_reason(rec(urdu(), f"{urdu(3)} {ur_boiler} {urdu(5)}"), F, BOILER) == "ai_boilerplate"
    # Boilerplate in a prompt is fine: only replies are checked.
    assert reject_reason(rec("What is ChatGPT?", english()), F, BOILER) is None
    assert reject_reason(rec(urdu(), english()), F, BOILER) == "wrong_language"


# Sources

def test_sft_text_is_ascii_and_normalized() -> None:
    raw = S.TEXT_FILE.read_bytes()
    assert raw.isascii()
    for t in TEXT["xlsum_templates"]:
        assert t["position"] in ("before", "after") and t["gloss"]
        assert normalize(t["text"]) == t["text"]
    for label in TEXT["reasoning_labels"]:
        assert normalize(label["to"]) == label["to"]


def test_rewrite_labels_only_at_line_start() -> None:
    out = S.rewrite_labels("Reasoning: 25 x 4\nAnswer: 100 (Answer: no)", TEXT["reasoning_labels"])
    explanation, answer = (label["to"] for label in TEXT["reasoning_labels"])
    assert out == f"{explanation} 25 x 4\n{answer} 100 (Answer: no)"


def test_xlsum_prompt_is_stable_and_uses_every_position() -> None:
    article = urdu(30)
    prompts = {S.xlsum_prompt(article, str(i), TEXT["xlsum_templates"]) for i in range(200)}
    assert len(prompts) == len(TEXT["xlsum_templates"])
    assert any(p.startswith(article) for p in prompts) and any(p.endswith(article) for p in prompts)
    assert S.xlsum_prompt(article, "7", TEXT["xlsum_templates"]) == S.xlsum_prompt(article, "7", TEXT["xlsum_templates"])


def test_fold_system() -> None:
    msgs = [{"role": "system", "content": "Summarize."}, {"role": "user", "content": "Text."}, {"role": "assistant", "content": "S."}]
    assert S.fold_system(msgs) == conv("Summarize.\n\nText.", "S.")
    assert S.fold_system(conv("a", "b")) == conv("a", "b")


def write_parquet(path: Path, rows: list[dict]) -> Path:
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_loaders_read_each_format(tmp_path: Path) -> None:
    aya = write_parquet(tmp_path / "aya.parquet", [{"inputs": "q", "targets": "a", "language": "Urdu"},
                                                   {"inputs": "q2", "targets": "a2", "language": "English"}])
    assert [r["messages"] for r in S.load_aya_ur([aya])] == [conv("q", "a")]

    ui = write_parquet(tmp_path / "ui.parquet", [{"instruction": "q", "output": "Reasoning: r\nAnswer: 4", "category": "reasoning"},
                                                 {"instruction": "q", "output": "Answer: x", "category": "qa"}])
    got = list(S.load_urdu_instruct([ui]))
    assert got[0]["task"] == "reasoning" and "Answer:" not in got[0]["messages"][1]["content"]
    assert got[1]["messages"][1]["content"] == "Answer: x"

    bx = tmp_path / "ur.json.gz"
    with gzip.open(bx, "wt", encoding="utf-8") as fh:
        json.dump([{"id": "9-1", "instruction": "do it", "input": "ctx", "output": "done"},
                   {"id": "9-2", "instruction": "do it", "input": "", "output": "done"}], fh)
    got = list(S.load_bactrian([bx]))
    assert got[0]["id"] == "9-1" and got[0]["messages"][0]["content"] == "do it\n\nctx"
    assert got[1]["messages"][0]["content"] == "do it"

    xl = tmp_path / "urdu.tar.bz2"
    data = "\n".join(json.dumps({"id": f"n{i}", "url": "u", "title": "t", "summary": "s", "text": f"article {i}"}) for i in range(3)).encode()
    with tarfile.open(xl, "w:bz2") as tar:
        for name, payload in (("./urdu_train.jsonl", data), ("./urdu_test.jsonl", b'{"id": "never"}\n')):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    got = list(S.load_xlsum_ur([xl]))
    assert [r["id"] for r in got] == ["n0", "n1", "n2"] and all(r["task"] == "summarization" for r in got)
    assert "article 1" in got[1]["messages"][0]["content"]

    dolly = tmp_path / "dolly.jsonl"
    dolly.write_text(json.dumps({"instruction": "i", "context": "c", "response": "r", "category": "closed_qa"}) + "\n")
    assert list(S.load_dolly([dolly])) == [{"id": "0", "task": "closed_qa", "messages": conv("i\n\nc", "r")}]

    mg = write_parquet(tmp_path / "mg.parquet", [
        {"messages": conv("a", "b", "c", "d"), "category": "math", "quality": "good"},
        {"messages": conv("a", "b"), "category": "math", "quality": "poor"}])
    got = list(S.load_magpie([mg]))
    assert got[0]["messages"] == conv("a", "b") and "drop" not in got[0]
    assert got[1]["drop"] == "low_quality"

    ss = write_parquet(tmp_path / "ss.parquet", [{"messages": [{"role": "system", "content": "Sum."}, *conv("t", "s")]}])
    assert list(S.load_smol_summarize([ss]))[0] == {"id": "0", "task": "summarization", "messages": conv("Sum.\n\nt", "s")}
    assert list(S.load_everyday([ss]))[0]["task"] == "conversation"
    ev = write_parquet(tmp_path / "ev.parquet", [{"messages": conv("hi", "hello", "q", "a", "bye")}, {"messages": conv("hi")}])
    got = list(S.load_everyday([ev]))
    assert got[0]["messages"] == conv("hi", "hello", "q", "a")
    assert got[1]["messages"] == conv("hi")  # too short to fix: rejected later as bad_structure


def test_sources_are_pinned_and_licensed() -> None:
    names = [s.name for s in S.SOURCES]
    assert len(names) == len(set(names))
    for s in S.SOURCES:
        assert len(s.revision) == 40 and s.license and s.made_by and s.group in ("ur", "en")
    quota = {g: sum(s.quota or 0 for s in S.SOURCES if s.group == g) for g in ("ur", "en")}
    assert abs(quota["ur"] - quota["en"]) <= 0.1 * sum(quota.values())


# Selection and build

def fake_source(name: str, group: str, quota: int | None) -> S.Source:
    return S.Source(name, group, "org/" + name, "0" * 40, ("f",), "Apache-2.0", "test", quota, lambda paths: iter(()))


def test_select_source_filters_dedups_and_splits() -> None:
    src = fake_source("t", "en", 30)
    records = [{"id": str(i), "task": "general", "messages": conv(f"question {i} " + english(5, i), english(6, i))} for i in range(60)]
    records += [{"id": "dup", "task": "general", "messages": conv("QUESTION 3 " + english(5, 3) + "!!", "other answer")}]
    records += [{"id": "long", "task": "general", "messages": conv("tell me", "word " * 500)}]
    records += [{"id": "evalhit", "task": "general", "messages": conv("Quick one: in which year did the French revolution begin, and why?", "1789.")}]
    records += [{"id": "held", "task": "general", "messages": conv("copy", " ".join(f"w{i}" for i in range(40)))}]
    eval_index = NgramIndex(8).add_all(["In which year did the French Revolution begin and how did it end?"])
    held_index = NgramIndex(13, keep_mod=1).add_all([" ".join(f"w{i}" for i in range(100))])
    seen: set[bytes] = set()
    kept, stats = select_source(src, records, StubTokenizer(), Filters(max_tokens=100), None, seen, eval_index, held_index, 0.2, batch_size=7)
    ids = {k["id"] for k in kept}
    assert stats.rejected == {"duplicate": 1, "too_long": 1, "eval_overlap": 1, "heldout_overlap": 1}
    assert len(kept) == len(records) - 4 and not ids & {"t:long", "t:evalhit", "t:held"}
    # "dup" is the same user turn as record 3 up to case and punctuation: only one of them is kept.
    assert len(ids & {"t:3", "t:dup"}) == 1
    assert stats.examined == len(records)
    assert 0 < stats.kept["val"] < stats.kept["train"]
    assert len(seen) == len(kept)

    # With a quota: the same hash order, cut at the quota; a second source sees the first one's prompts.
    kept_q, stats_q = select_source(src, records, StubTokenizer(), Filters(max_tokens=100), 30, set(), None, None, 0.2, batch_size=7)
    assert len(kept_q) == 30 and stats_q.examined == 30 + sum(stats_q.rejected.values())
    again, _ = select_source(src, list(reversed(records)), StubTokenizer(), Filters(max_tokens=100), 30, set(), None, None, 0.2)
    assert [k["id"] for k in again] == [k["id"] for k in kept_q]
    other = fake_source("u", "en", None)
    kept_u, stats_u = select_source(other, records[:5], StubTokenizer(), Filters(max_tokens=100), None, set(seen), None, None, 0.2)
    assert kept_u == [] and stats_u.rejected["duplicate"] == 5


def test_build_writes_both_halves_and_a_card(tmp_path: Path) -> None:
    ur_records = [{"id": str(i), "task": "qa", "messages": conv(urdu(6, i), urdu(8, 1000 + i))} for i in range(40)]
    en_records = [{"id": str(i), "task": "qa", "messages": conv(english(6, i) + f" {i}", english(8, i))} for i in range(40)]
    src_ur = S.Source("u", "ur", "org/u", "0" * 40, ("f",), "CC-BY-4.0", "test", 20, lambda paths: iter(ur_records))
    src_en = S.Source("e", "en", "org/e", "0" * 40, ("f",), "Apache-2.0", "test", 20, lambda paths: iter(en_records))
    result = build([src_ur, src_en], {"u": 20, "e": 20}, {"u": [], "e": []}, StubTokenizer(), Filters(), tmp_path,
                   None, None, val_share=0.1)
    train = [json.loads(line) for line in (tmp_path / "train.jsonl").open()]
    val = [json.loads(line) for line in (tmp_path / "val.jsonl").open()]
    assert len(train) + len(val) == 40
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    assert {r["lang"] for r in train} == {"ur", "en"}
    assert set(train[0]) == {"id", "source", "lang", "task", "messages", "tokens"}
    t = result["totals"]
    assert t["train"]["examples"] == len(train) and t["train"]["by_lang"]["ur"]["examples"] + t["train"]["by_lang"]["en"]["examples"] == len(train)
    # train is interleaved, not one source after the other.
    first_half = {r["source"] for r in train[: len(train) // 2]}
    assert first_half == {"u", "e"}

    meta = {"filters": {"max_tokens": 1024}, **result,
            "decontamination": {"eval": {"texts": 60, "n": 8}, "heldout": {"texts": 1000, "n": 13, "keep_mod": 4}}}
    card = data_card(meta)
    assert "org/u" in card and "CC-BY-4.0" in card and f"{t['train']['examples']:,}" in card


def test_eval_texts_are_inputs_and_references(tmp_path: Path) -> None:
    p = tmp_path / "prompts.jsonl"
    rows = [{"id": "s1", "lang": "en", "task": "summarization", "instruction": "Summarize this.", "input": "I", "prompt": "Summarize this.\n\nI", "reference": "R"},
            {"id": "q1", "lang": "en", "task": "qa", "instruction": "", "input": "Q?", "prompt": "Q?", "reference": ""}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    assert list(eval_texts(p)) == [("I", True), ("R", False), ("Q?", True)]


def test_eval_index_matches_short_questions_but_not_short_references(tmp_path: Path) -> None:
    p = tmp_path / "prompts.jsonl"
    long_ref = "the old king of france lost his crown in the year seventeen ninety two after the revolution began"
    rows = [{"id": "q1", "task": "qa", "lang": "en", "instruction": "", "input": "What is the national language of Pakistan?", "reference": "Urdu."},
            {"id": "s1", "task": "summarization", "lang": "en", "instruction": "Sum.", "input": "x", "reference": long_ref}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    idx = eval_index(p)
    assert idx.hit("what is the national language of Pakistan")
    assert not idx.hit("Urdu")  # a one-word reply to some other question
    assert idx.hit("They say " + long_ref)
    # 13-grams: a stock 8-word phrase shared with the reference is not enough.
    assert not idx.hit("we heard that the old king of france lost his crown in a war")


def test_heldout_texts_read_a1_and_fineweb_files(tmp_path: Path) -> None:
    from prep.build_sft_data import heldout_files, heldout_texts

    a1, en = tmp_path / "a1", tmp_path / "english"
    a1.mkdir()
    en.mkdir()
    docs = [urdu(5, i) for i in range(3)]
    for split in ("val", "test"):
        (a1 / f"{split}.txt").write_bytes(b"".join(d.encode() + b"<|endoftext|>" for d in docs))
        (en / f"{split}.jsonl").write_text(json.dumps({"id": split, "text": english()}) + "\n")
    texts = list(heldout_texts(heldout_files(a1, en)))
    assert texts == docs + docs + [english(), english()]
