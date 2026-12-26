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
import pytest

from normalize import normalize
from prep import sft_sources as S
from prep.build_sft_data import (Filters, add_system_prompts, boilerplate_patterns, build, clean, common_words, data_card,
                                 eval_index, eval_texts, grounded_rule, language_of, language_reason, normalize_paragraphs,
                                 reject_reason, select_source, totals, translation_target, urdu_share)
from prep.decontam import NgramIndex, words
from prep.eval_facts import FactIndex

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
        assert s.license and s.made_by
        if s.local:     # made in this repo: no Hub revision; both languages, normalized by the script that made it
            assert s.group == "x" and all(f.startswith("data/") for f in s.files)
        else:
            assert len(s.revision) == 40 and s.group in ("ur", "en")


def test_mixes() -> None:
    assert S.MIXES["v1"].quotas == {s.name: s.quota for s in S.SOURCES if s.since == "v1"}   # what Step 7 trained on
    assert list(S.MIXES["v1"].quotas) == ["aya_ur", "urdu_instruct", "bactrian_ur", "xlsum_ur", "dolly", "magpie_ultra",
                                          "smol_summarize", "everyday"]
    assert not S.MIXES["v1"].grounded and not S.MIXES["v1"].eval_facts
    for mix in S.MIXES.values():
        assert list(mix.quotas) == [n for n in S.BY_NAME if n in mix.quotas]  # build order: the v1 order
        assert set(mix.grounded) <= set(mix.quotas)
        assert all(S.MIXES[S.BY_NAME[n].since].quotas.get(n, 0) != 0 for n in mix.quotas)   # since names a mix using it
        quota = {g: sum(q or 0 for n, q in mix.quotas.items() if S.BY_NAME[n].group == g and n != "bactrian_pairs")
                 for g in ("ur", "en")}                     # translation pairs go half each way, so they are left out
        assert abs(quota["ur"] - quota["en"]) <= 0.1 * sum(quota.values()), mix.name
    v2 = S.MIXES["v2"]
    assert "bactrian_ur" not in v2.quotas and v2.quotas["urdu_instruct"] == 9000 + 8000
    assert {n: q for n, q in v2.quotas.items() if n != "urdu_instruct"} == {
        n: q for n, q in S.MIXES["v1"].quotas.items() if n not in ("urdu_instruct", "bactrian_ur")}
    assert v2.grounded == ("xlsum_ur",) and v2.eval_facts
    v1_tasks = json.loads((Path(__file__).resolve().parents[1] / "results" / "sft_data.json").read_text())["sources"]["urdu_instruct"]["tasks"]
    assert v2.task_caps == {"urdu_instruct": {"ethics": v1_tasks["ethics"]}}     # no more refusals than v1 had
    v3 = S.MIXES["v3"]                                                              # v2 + the cross-lingual facts
    assert v3.quotas == {**v2.quotas, "crosslingual": None}
    assert (v3.grounded, v3.eval_facts, v3.task_caps) == (v2.grounded, v2.eval_facts, v2.task_caps)
    v4 = S.MIXES["v4"]                                                              # v3 + the translation pairs
    assert v4.quotas == {**v3.quotas, "bactrian_pairs": 8000}
    assert (v4.grounded, v4.eval_facts, v4.task_caps) == (v3.grounded, v3.eval_facts, v3.task_caps)
    assert v4.probe_facts == ("bactrian_pairs",) and not any(S.MIXES[m].probe_facts for m in ("v1", "v2", "v3"))
    v5 = S.MIXES["v5"]                                                              # v3 + basics, identity, repeats, "not sure"
    new = ("basics", "identity", "facts_repeat", "unsure")
    assert v5.quotas == {**v3.quotas, **{n: None for n in new}}
    assert (v5.grounded, v5.eval_facts, v5.task_caps) == (v3.grounded, v3.eval_facts, v3.task_caps)
    assert v5.teaches == ("basics", "identity") and v5.probe_facts == ("facts_repeat", "unsure")
    assert 0 < v5.system_share < v5.system_share_of["basics"] <= 0.5
    for name in new:                                                                # repeated on purpose, train only
        assert not S.BY_NAME[name].dedup and S.BY_NAME[name].train_only and S.BY_NAME[name].local
    assert all(s.dedup and not s.train_only for s in S.SOURCES if s.name not in new)
    assert not any(m.teaches or m.system_share or m.system_share_of for n, m in S.MIXES.items() if n != "v5")


def bactrian_files(tmp_path: Path, rows: list[tuple[str, str, str, str, str]]) -> list[Path]:
    """(id, English instruction, Urdu instruction, English input, Urdu input) rows -> en.json.gz and ur.json.gz, laid
    out as in Bactrian-X."""
    paths = [tmp_path / "en.json.gz", tmp_path / "ur.json.gz"]
    for path, k in zip(paths, (1, 2)):
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump([{"id": r[0], "instruction": r[k], "input": r[k + 2], "output": "x"} for r in rows], f)
    return paths


def test_bactrian_pairs(tmp_path: Path) -> None:
    ur_long = urdu(12, 5)
    rows = [(f"alpaca-{i}", english(10, i), urdu(10, i), "", "") for i in range(40)]
    rows += [("alpaca-in", english(8, 90), urdu(8, 90), english(6, 91), urdu(6, 91)),          # instruction + input
             ("alpaca-short", "Hi there", urdu(3, 93), "", ""),
             ("alpaca-code", "Fix this: `print(x)` now please friend", ur_long + " `print(x)`", "", ""),
             ("alpaca-latin", english(10, 94), english(10, 95), "", ""),                      # Urdu side untranslated
             ("alpaca-mixed", english(10, 96) + " " + urdu(2, 97), ur_long, "", "")]
    paths = bactrian_files(tmp_path, rows)
    with gzip.open(paths[0], "rt") as f:                                           # one id only in Urdu
        en_rows = [r for r in json.load(f) if r["id"] != "alpaca-0"]
    with gzip.open(paths[0], "wt", encoding="utf-8") as f:
        json.dump(en_rows, f)
    recs = {r["id"]: r for r in S.load_bactrian_pairs(paths)}
    assert len(recs) == len(rows)
    drops = {i: r.get("drop") for i, r in recs.items() if r.get("drop")}
    assert drops == {"alpaca-0": "pair_missing", "alpaca-short": "pair_length", "alpaca-code": "pair_code",
                     "alpaca-latin": "pair_untranslated", "alpaca-mixed": "pair_english_side"}
    kept = [r for r in recs.values() if not r.get("drop")]
    assert {r["reply_langs"][0] for r in kept} == {"ur", "en"} and all(r["task"] == "translation" for r in kept)
    templates = S.urdu_text()["translation_templates"]
    by_id = {r[0]: (S.join_parts(r[1], r[3]), S.join_parts(r[2], r[4])) for r in rows}
    assert by_id["alpaca-in"][0].count("\n\n") == 1                                  # instruction, blank line, input
    for r in kept:
        en_text, ur_text = by_id[r["id"]]
        want = r["reply_langs"][0]
        source, target = (en_text, ur_text) if want == "ur" else (ur_text, en_text)
        user, reply = (m["content"] for m in r["messages"])
        assert reply == target and source in user
        assert any(user == S.pair_prompt(source, t) for t in templates["to_" + want])
        assert reject_reason({**r, "messages": clean(r["messages"], "ur")}, F, BOILER) is None   # passes rules 1-5
    assert [r["messages"] for r in S.load_bactrian_pairs(paths)] == [r["messages"] for r in recs.values()]  # deterministic


def test_translation_templates_differ_from_the_eval_instructions() -> None:
    evals = json.loads((Path(__file__).resolve().parents[1] / "eval" / "instructions.json").read_text(encoding="utf-8"))
    eval_texts_ = {v["text"] for v in evals["translation"].values()}
    t = S.urdu_text()["translation_templates"]
    assert set(t) == {"to_ur", "to_en"} and all(len(v) >= 4 for v in t.values())
    for v in t.values():
        for tpl in v:
            assert tpl["position"] in ("before", "after") and tpl["text"] not in eval_texts_
            assert normalize(tpl["text"]) == tpl["text"]


def test_reply_langs_set_the_language_each_reply_must_be_in() -> None:
    q_en, a_ur, a_en = english(6, 1), urdu(6, 2), english(6, 3)
    assert language_reason(conv(q_en, a_ur), "crosslingual en>ur", F) == "wrong_language"     # by the prompt: English
    assert language_reason(conv(q_en, a_ur), "crosslingual en>ur", F, ["ur"]) is None
    assert language_reason(conv(q_en, a_en, "again", a_ur), "x", F, ["en", "ur"]) is None
    assert language_reason(conv(q_en, a_en, "again", a_ur), "x", F, ["en", "en"]) == "wrong_language"
    assert language_reason(conv(q_en, a_ur), "x", F, ["ur", "en"]) == "bad_structure"
    assert reject_reason(rec(q_en, a_ur, reply_langs=["ur"]), F, BOILER) is None

def test_task_caps_keep_the_hash_order_and_count_the_rest() -> None:
    src = fake_source("t", "en", 12)
    records = [{"id": str(i), "task": "ethics" if i % 2 else "qa", "messages": conv(f"question {i} " + english(5, i), english(6, i))}
               for i in range(40)]
    kept, stats = select_source(src, records, StubTokenizer(), Filters(), 12, set(), None, None, 0.0, batch_size=5,
                                task_caps={"ethics": 3})
    assert len(kept) == 12 and sum(k["task"] == "ethics" for k in kept) == 3
    assert stats.rejected["task_cap"] > 0 and stats.examined == 12 + sum(stats.rejected.values())
    uncapped, _ = select_source(src, records, StubTokenizer(), Filters(), 12, set(), None, None, 0.0)
    first_ethics = [k["id"] for k in uncapped if k["task"] == "ethics"][:3]
    assert [k["id"] for k in kept if k["task"] == "ethics"] == first_ethics     # the first 3 in hash order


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
    assert "Held-out text (A1 val/test, FineWeb val/test)" in card and "Not checked" not in card
    meta["decontamination"]["heldout"]["skipped"] = {"groups": ["a1"], "files": ["a1/val.txt", "a1/test.txt"],
                                                     "reason": "the files are lost"}
    card = data_card(meta)
    assert "Held-out text (FineWeb val/test)" in card and "**Not checked against A1 val/test:** the files are lost" in card


def test_a_repeating_source_skips_the_duplicate_check_and_stays_out_of_val() -> None:
    """Mix v5's taught sources: the same question and answer many times, all of it in train."""
    records = [{"id": f"cap:{r}", "task": "basics", "messages": conv("What is the capital of Japan?", "Tokyo.")} for r in range(12)]
    records += [{"id": f"other:{r}", "task": "basics", "messages": conv("Name the capital of Japan.", "Tokyo.")} for r in range(8)]
    plain = fake_source("p", "en", None)
    kept, stats = select_source(plain, records, StubTokenizer(), Filters(), None, set(), None, None, 0.5)
    assert len(kept) == 2 and stats.rejected == {"duplicate": 18}                    # an ordinary source keeps one of each
    repeating = S.Source("r", "x", "org/r", "0" * 40, ("f",), "MIT", "test", None, lambda paths: iter(()), dedup=False,
                         train_only=True)
    seen: set[bytes] = set()
    kept, stats = select_source(repeating, records, StubTokenizer(), Filters(), None, seen, None, None, 0.5)
    assert len(kept) == 20 and stats.rejected == {} and stats.kept == {"train": 20}
    assert seen == set()                                     # and it does not make a later source's prompt a duplicate
    # The other checks still apply: the eval's own question is removed however often it is repeated.
    index = NgramIndex(13).add_all(["What is the capital of Japan?"])
    kept, stats = select_source(repeating, records, StubTokenizer(), Filters(), None, set(), index, None, 0.5)
    assert len(kept) == 8 and stats.rejected == {"eval_overlap": 12}
    held = NgramIndex(13, keep_mod=1).add_all(["Tokyo"])     # a held-out document that is this one word
    kept, stats = select_source(repeating, records, StubTokenizer(), Filters(), None, set(), None, held, 0.5)
    assert kept == [] and stats.rejected == {"heldout_overlap": 20}


def test_build_lets_only_the_teaching_sources_state_an_eval_fact(tmp_path: Path) -> None:
    taught = [{"id": f"cap:{r}", "task": "basics", "messages": conv("Name the capital city of Pakistan.", "It is Islamabad.")}
              for r in range(3)]
    others = [{"id": str(i), "task": "qa", "messages": conv(english(6, i) + f" {i}", english(8, i))} for i in range(4)]
    others.append({"id": "fact", "task": "qa", "messages": conv("Tell me Pakistan's capital city.", "Islamabad.")})
    src_t = S.Source("t", "x", "org/t", "0" * 40, ("f",), "MIT", "test", None, lambda paths: iter(taught), dedup=False,
                     train_only=True)
    src_o = S.Source("o", "en", "org/o", "0" * 40, ("f",), "Apache-2.0", "test", None, lambda paths: iter(others))
    args = ([src_o, src_t], {"o": None, "t": None}, {"o": [], "t": []}, StubTokenizer(), Filters(), tmp_path, None, None, 0.0)
    result = build(*args, facts=FactIndex(), teaches=("t",))
    assert result["sources"]["o"]["rejected"] == {"eval_fact": 1} and result["sources"]["t"]["rejected"] == {}
    assert result["sources"]["t"]["kept"] == {"train": 3} and "eval_facts" not in result["sources"]["t"]
    strict = build(*args, facts=FactIndex())                 # without `teaches` (mixes v2 to v4) it is dropped there too
    assert strict["sources"]["t"]["rejected"] == {"eval_fact": 3}
    meta = {"filters": {"max_tokens": 1024}, **result,
            "mix": {"name": "v5", "quotas": {"o": None, "t": None}, "grounded": [], "common_share": 0.01, "eval_facts": True,
                    "teaches": ["t"]},
            "decontamination": {"eval": {"texts": 60, "n": 13}, "heldout": {"texts": 1000, "n": 13, "keep_mod": 4}}}
    card = data_card(meta)
    assert "`t` may state an eval fact" in card and "1 examples dropped for stating an eval fact (pair 1: 1)" in card


def test_system_prompts_go_on_a_share_of_train_only(tmp_path: Path) -> None:
    rows = [{"id": f"{src}:{i}", "source": src, "lang": "en", "task": "qa", "part": "val" if i % 10 == 0 else "train",
             "messages": conv(f"question {i}", f"answer {i}"), "tokens": 6} for src in ("a", "b") for i in range(400)]
    rows.append({"id": "a:long", "source": "a", "lang": "en", "task": "qa", "part": "train",
                 "messages": conv("q " * 30, "a"), "tokens": 33})
    before = json.loads(json.dumps(rows))
    prompts = ["Be brief.", "You are a friendly assistant."]
    counts = add_system_prompts(rows, prompts, 0.1, {"b": 0.5}, StubTokenizer(), max_tokens=34)
    with_system = [r for r in rows if r["messages"][0]["role"] == "system"]
    assert all(r["part"] == "train" for r in with_system)                           # val keeps the default prompt
    assert {r["messages"][0]["content"] for r in with_system} == set(prompts)
    by = {s: sum(r["source"] == s for r in with_system) for s in ("a", "b")}
    assert 20 <= by["a"] <= 55 and 150 <= by["b"] <= 210                           # about 10% of a's 361, 50% of b's 360
    assert counts["examples"] == len(with_system) and counts["by_source"] == by
    assert counts["share"] == 0.1 and counts["share_of"] == {"b": 0.5} and counts["prompts"] == 2
    for r, old in zip(rows, before):
        if r["messages"][0]["role"] == "system":
            assert r["messages"][1:] == old["messages"] and r["tokens"] > old["tokens"]     # the count includes the prompt
            assert r["tokens"] == len(StubTokenizer().apply_chat_template(r["messages"]).split())
        else:
            assert r == old
    assert rows[-1]["messages"][0]["role"] == "user" and counts["kept_default_too_long"] in (0, 1)
    # Chosen by a hash of the id: the same examples and prompts on every build.
    again = json.loads(json.dumps(before))
    add_system_prompts(again, prompts, 0.1, {"b": 0.5}, StubTokenizer(), max_tokens=34)
    assert again == rows
    # Multi-turn conversations are counted by their user turns, with or without a system prompt.
    multi = [{**rows[0], "part": "train", "messages": [{"role": "system", "content": "s"}, *conv("q", "a")]},
             {**rows[1], "part": "train", "messages": [{"role": "system", "content": "s"}, *conv("q", "a", "q2", "a2")]},
             {**rows[2], "part": "train", "messages": conv("q", "a", "q2", "a2")},
             {**rows[3], "part": "train", "messages": conv("q", "a")}]
    assert totals(multi)["train"]["multi_turn"] == 2

    # In a build: only with `system`, and the files hold it.
    records = [{"id": str(i), "task": "qa", "messages": conv(english(6, i) + f" {i}", english(8, i))} for i in range(200)]
    src = S.Source("e", "en", "org/e", "0" * 40, ("f",), "Apache-2.0", "test", None, lambda paths: iter(records))
    args = ([src], {"e": None}, {"e": []}, StubTokenizer(), Filters(), tmp_path, None, None, 0.1)
    assert "system_prompts" not in build(*args)
    result = build(*args, system={"prompts": prompts, "share": 0.25, "share_of": {}})
    train = [json.loads(line) for line in (tmp_path / "train.jsonl").open()]
    val = [json.loads(line) for line in (tmp_path / "val.jsonl").open()]
    n = sum(r["messages"][0]["role"] == "system" for r in train)
    assert n == result["system_prompts"]["examples"] and 0.12 < n / len(train) < 0.40
    assert not any(r["messages"][0]["role"] == "system" for r in val)
    assert result["totals"]["train"]["tokens"] == sum(r["tokens"] for r in train)
    meta = {"filters": {"max_tokens": 1024}, **result,
            "mix": {"name": "v5", "quotas": {"e": None}, "grounded": [], "common_share": 0.01, "eval_facts": False},
            "decontamination": {"eval": {"texts": 60, "n": 13}, "heldout": {"texts": 1000, "n": 13, "keep_mod": 4}}}
    assert f"{n:,} train examples carry one of 2 system prompts (25% of each source" in data_card(meta)


def test_the_v5_data_card_says_which_sources_repeat() -> None:
    meta = {"filters": {"max_tokens": 1024}, "sources": {},
            "totals": {p: {"examples": 0, "tokens": 0, "urdu_share_examples": 0, "urdu_share_tokens": 0, "multi_turn": 0}
                       for p in ("train", "val")},
            "mix": {"name": "v5", "quotas": S.MIXES["v5"].quotas, "grounded": [], "common_share": 0.01, "eval_facts": False},
            "decontamination": {"eval": {"texts": 60, "n": 13}, "heldout": {"texts": 1000, "n": 13, "keep_mod": 4}}}
    card = data_card(meta)
    assert "`basics`, `identity`, `facts_repeat`, `unsure` repeat their question-answer pairs on purpose" in card
    assert "they go to train only" in card


# Mix rules (v2)

def test_common_words_counts_each_prompt_once() -> None:
    assert common_words(["a b a a", "a c", "a b d"], share=0.5) == {"a", "b"}
    assert common_words([], share=0.5) == frozenset()


def test_grounded_rule() -> None:
    article = "The minister opened the new bridge in Lahore on Monday, after 12 years of work. It cost 40 million."
    rule = grounded_rule({"the", "a", "was", "has"})

    def check(reply: str, *more: str) -> str | None:
        r = rec(f"Summarize this article.\n\n{article}", reply, *more)
        return rule(r, [words(m["content"]) for m in r["messages"]])

    assert check("The new bridge in Lahore has opened after 12 years.") is None        # "has": common
    assert check("The new bridge opened after 13 years.") == "number_not_in_prompt"
    assert check("The new bridge in Karachi opened.") == "word_not_in_prompt"
    assert check("The bridge cost 40 million.", "And?", "It was opened in 2024.") == "number_not_in_prompt"
    assert check("The bridge cost 40 million.", "Where? Karachi?", "Karachi.") is None      # given in a later user turn


def test_build_applies_the_v2_rules(tmp_path: Path) -> None:
    article = english(30, 7)
    ur_records = [{"id": str(i), "task": "summarization", "messages": conv(f"{urdu(6, i)} {article} {i}", f"{article.split()[0]} {i}")}
                  for i in range(10)]
    ur_records += [{"id": "num", "task": "summarization", "messages": conv(f"{urdu(6, 99)} {article}", "cat 1234")},
                   {"id": "word", "task": "summarization", "messages": conv(f"{urdu(6, 98)} {article}", "cat zebra")}]
    en_records = [{"id": str(i), "task": "qa", "messages": conv(english(6, i) + f" {i}", english(8, i))} for i in range(10)]
    en_records += [{"id": "fact", "task": "qa", "messages": conv("Name the capital city of Pakistan.", "It is Islamabad.")},
                   {"id": "fact2", "task": "qa", "messages": conv("Which planet is the Red Planet?", "Mars.")}]
    src_ur = S.Source("u", "ur", "org/u", "0" * 40, ("f",), "CC-BY-4.0", "test", None, lambda paths: iter(ur_records))
    src_en = S.Source("e", "en", "org/e", "0" * 40, ("f",), "Apache-2.0", "test", None, lambda paths: iter(en_records))
    args = ([src_ur, src_en], {"u": None, "e": None}, {"u": [], "e": []}, StubTokenizer(), Filters(), tmp_path, None, None, 0.0)
    result = build(*args, grounded=("u",), facts=FactIndex())
    u, e = result["sources"]["u"], result["sources"]["e"]
    assert u["rejected"] == {"number_not_in_prompt": 1, "word_not_in_prompt": 1} and sum(u["kept"].values()) == 10
    assert e["rejected"] == {"eval_fact": 2} and e["eval_facts"] == {"1": 1, "7": 1}
    assert "eval_facts" not in u
    plain = build(*args)                                      # v1: no rule, everything is kept
    assert sum(plain["sources"]["u"]["kept"].values()) == 12 and sum(plain["sources"]["e"]["kept"].values()) == 12

    meta = {"filters": {"max_tokens": 1024}, **result,
            "mix": {"name": "v2", "quotas": S.MIXES["v2"].quotas, "grounded": ["u"], "common_share": 0.01, "eval_facts": True},
            "decontamination": {"eval": {"texts": 60, "n": 13}, "heldout": {"texts": 1000, "n": 13, "keep_mod": 4}}}
    card = data_card(meta)
    assert card.startswith("# SFT data card (mix v2)") and "results/sft_data_v2.json" in card
    assert "Sources left out: `bactrian_ur`." in card
    assert "1 dropped for a number and 1 for an uncommon word" in card and "2 examples dropped for stating an eval fact (pair 1: 1, pair 7: 1)" in card


def test_build_applies_the_probe_fact_rule_only_to_its_sources(tmp_path: Path) -> None:
    probe = FactIndex([{"pair": 0, "id": "author:Q1", "fact": "Who wrote Great Expectations?",
                        "all_of": [["Great Expectations", urdu(2, 50)], ["Charles Dickens", "Dickens", urdu(2, 51)]]}])
    stating = conv("Translate this passage into Urdu.\n\nDescribe the novel Great Expectations by Charles Dickens.",
                   urdu(2, 50) + " " + urdu(6, 52) + " " + urdu(2, 51))
    pairs = [{"id": str(i), "task": "translation", "reply_langs": ["en"],
              "messages": conv(urdu(8, i) + " " + str(i), english(8, i) + f" {i}")} for i in range(6)]
    pairs.append({"id": "probe", "task": "translation", "reply_langs": ["ur"], "messages": stating})
    others = [{"id": str(i), "task": "qa", "messages": conv(english(6, i) + f" {i}", english(8, i))} for i in range(4)]
    others.append({"id": "mention", "task": "qa", "messages": conv("Who wrote Great Expectations?", "Charles Dickens.")})
    src_p = S.Source("p", "ur", "org/p", "0" * 40, ("f",), "CC-BY-NC-4.0", "test", None, lambda paths: iter(pairs))
    src_o = S.Source("o", "en", "org/o", "0" * 40, ("f",), "Apache-2.0", "test", None, lambda paths: iter(others))
    args = ([src_o, src_p], {"o": None, "p": None}, {"o": [], "p": []}, StubTokenizer(), Filters(), tmp_path, None, None, 0.0)
    result = build(*args, probe=probe, probe_sources=("p",))
    p_, o = result["sources"]["p"], result["sources"]["o"]
    assert p_["rejected"] == {"probe_fact": 1} and p_["probe_facts"] == {"0": 1} and sum(p_["kept"].values()) == 6
    assert o["rejected"] == {} and sum(o["kept"].values()) == 5 and "probe_facts" not in o     # not a probe source
    meta = {"filters": {"max_tokens": 1024}, **result,
            "mix": {"name": "v4", "quotas": {"o": None, "p": None}, "grounded": [], "common_share": 0.01,
                    "eval_facts": False, "probe_facts": ["p"]},
            "decontamination": {"eval": {"texts": 60, "n": 13}, "heldout": {"texts": 1000, "n": 13, "keep_mod": 4}}}
    assert "`p` may not state a fact of the fact probe" in data_card(meta) and ": 1 dropped" in data_card(meta)


def test_the_v2_card_names_only_the_licences_of_its_sources() -> None:
    meta = json.loads((Path(__file__).resolve().parents[1] / "results" / "sft_data.json").read_text(encoding="utf-8"))
    del meta["sources"]["bactrian_ur"]
    meta["mix"] = {"name": "v2", "quotas": S.MIXES["v2"].quotas, "grounded": ["xlsum_ur"], "common_share": 0.01, "eval_facts": True}
    card = data_card(meta)
    assert "One source is non-commercial (XL-Sum CC BY-NC-SA 4.0) and three are share-alike (urdu-instruct, XL-Sum, Dolly)." in card
    assert "Bactrian" not in card.split("**Mix v2.**")[1].replace("`bactrian_ur`", "")
    assert " urdu-instruct replies were written by OpenAI models" in card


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


def test_heldout_plan_skips_only_files_that_cannot_be_had(tmp_path: Path) -> None:
    from prep.build_sft_data import heldout_groups, heldout_plan

    a1, en = tmp_path / "a1", tmp_path / "english"
    en.mkdir()
    for split in ("val", "test"):
        (en / f"{split}.jsonl").write_text("{}\n")
    groups = heldout_groups(a1, en)
    with pytest.raises(SystemExit, match="held-out files missing"):
        heldout_plan(groups, [], None, allow_missing=False)
    files, missing, skipped = heldout_plan(groups, [], None, allow_missing=True)          # a test build
    assert files == groups["english"] and len(missing) == 2 and skipped is None
    with pytest.raises(SystemExit, match="--skip-reason"):
        heldout_plan(groups, ["a1"], " ", allow_missing=False)
    files, missing, skipped = heldout_plan(groups, ["a1"], " gone ", allow_missing=False)  # final, with the skip recorded
    assert files == groups["english"] and missing == []
    assert skipped == {"groups": ["a1"], "files": ["a1/val.txt", "a1/test.txt"], "reason": "gone"}
    with pytest.raises(SystemExit, match="check against them instead"):
        heldout_plan(groups, ["english"], "why", allow_missing=False)
