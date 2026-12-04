"""Tests for prep/decontam.py."""

from __future__ import annotations

import random

import pytest

from prep.decontam import NgramIndex, ngram_hashes, words

LETTERS = [chr(c) for c in (0x0627, 0x0628, 0x067E, 0x062A, 0x0679, 0x062C, 0x0686, 0x062D, 0x062F, 0x0631, 0x0633, 0x0634, 0x0641, 0x0642, 0x06A9, 0x06AF, 0x0644, 0x0645, 0x0646, 0x0648)]
ARABIC_YEH, URDU_YEH = chr(0x064A), chr(0x06CC)
FULL_STOP = chr(0x06D4)


def urdu_words(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 6))) for _ in range(n)]


def test_words_normalize_casefold_and_drop_punctuation() -> None:
    assert words("Hello, WORLD! It's 2024.") == ["hello", "world", "it", "s", "2024"]
    w = LETTERS[1] + LETTERS[2]
    assert words(w + ARABIC_YEH + FULL_STOP) == words(w + URDU_YEH)
    assert words("") == []


def test_index_hits_a_shared_ngram_only() -> None:
    idx = NgramIndex(3).add_all(["the quick brown fox jumps over the lazy dog"])
    assert idx.hit("I saw a QUICK brown fox today")
    assert not idx.hit("a quick red fox")
    assert not idx.hit("")
    assert idx.describe()["texts"] == 1


def test_short_indexed_texts_match_word_for_word() -> None:
    idx = NgramIndex(8).add_all(["What is the capital of Pakistan?"])
    assert idx.hit("what is the capital of pakistan")
    assert not idx.hit("What is the capital of Pakistan and India?")
    assert idx.describe()["short_texts"] == 1


def test_sampled_index_still_finds_a_copied_document() -> None:
    doc = " ".join(urdu_words(300, seed=1))
    idx = NgramIndex(13, keep_mod=4).add_all([doc])
    assert 0 < len(idx.grams) < 300
    copy = " ".join(urdu_words(20, seed=2)) + " " + doc[: len(doc) // 2]
    assert idx.hit(copy)
    assert not idx.hit(" ".join(urdu_words(300, seed=3)))


def test_sampling_is_the_same_on_both_sides() -> None:
    ws = urdu_words(100, seed=4)
    assert set(ngram_hashes(ws, 5, 4)) <= set(ngram_hashes(ws, 5, 1))
    assert list(ngram_hashes(ws, 5, 4)) == list(ngram_hashes(ws, 5, 4))


def test_bad_arguments() -> None:
    with pytest.raises(ValueError):
        NgramIndex(0)
    with pytest.raises(ValueError):
        NgramIndex(5, keep_mod=0)


def test_runs_of_numbers_do_not_count() -> None:
    idx = NgramIndex(13).add_all(["page " + " ".join(str(i) for i in range(1, 40))])
    assert not idx.hit("the totals were " + " ".join(str(i) for i in range(11, 25)) + " in all")
    assert idx.hit_words(words("in 1789 and 1790 the old king of france lost his crown and then his head in paris")) is False
    text = "in 1789 and 1790 the old king of france lost his crown and then his head in paris"
    assert NgramIndex(13).add_all([text]).hit("they say " + text)


def test_short_texts_can_be_indexed_without_exact_matching() -> None:
    idx = NgramIndex(13)
    idx.add("Urdu.", exact_short=False)
    idx.add("Which language is spoken in Lahore?")
    assert not idx.hit("urdu") and idx.hit("which language is spoken in lahore")
    assert idx.describe()["texts"] == 2 and idx.describe()["short_texts"] == 1
