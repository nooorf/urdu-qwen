"""Tests for prep/english_replay.py on synthetic FineWeb-like records (no network)."""

from __future__ import annotations

import io
import json

from prep.english_replay import PARTS, Filters, hash_unit, part_of, reject_reason, row_group_order, select

WORDS = "the cat sat on a mat while the dog ran around the old house in the rain".split()


def english(n_words: int, seed: int = 0) -> str:
    return " ".join(WORDS[(i * 7 + seed) % len(WORDS)] for i in range(n_words))


def record(i: int, text: str | None = None, **kw) -> dict:
    return {"id": f"<urn:uuid:{i}>", "dump": "CC-MAIN-2024-10", "url": f"https://example.com/{i}",
            "text": text if text is not None else f"doc {i} " + english(80, i), "language": "en",
            "language_score": 0.95, **kw}


def test_reject_reasons() -> None:
    f = Filters()
    assert reject_reason(record(1), f) is None
    assert reject_reason(record(1, language="fr"), f) == "language"
    assert reject_reason(record(1, language_score=0.7), f) == "language_score"
    assert reject_reason(record(1, text=english(10)), f) == "too_short"
    assert reject_reason(record(1, text=english(80) + "x" * 100_000), f) == "too_long"
    assert reject_reason(record(1, text=english(80) + " " + chr(0x0627)), f) == "arabic_script"
    assert reject_reason(record(1, text=english(80) + chr(0xFFFD)), f) == "replacement_char"
    assert reject_reason(record(1, text=english(80) + " <|im_end|>"), f) == "special_token"
    assert reject_reason(record(1, text=english(80) + " a <b> c | d"), f) is None


def test_part_of_is_stable_and_proportional() -> None:
    targets = {"train": 80, "val": 10, "test": 10}
    parts = [part_of(f"id{i}", targets) for i in range(20_000)]
    assert parts == [part_of(f"id{i}", targets) for i in range(20_000)]
    share = {p: parts.count(p) / len(parts) for p in PARTS}
    assert abs(share["train"] - 0.8) < 0.02 and abs(share["val"] - 0.1) < 0.02 and abs(share["test"] - 0.1) < 0.02
    assert 0 <= hash_unit("x") < 1


def run(records, targets):
    writers = {p: io.StringIO() for p in PARTS}
    stats = select(records, targets, Filters(), writers, log_every=0)
    rows = {p: [json.loads(line) for line in writers[p].getvalue().splitlines()] for p in PARTS}
    return stats, rows


def test_select_fills_targets_disjointly_and_drops_duplicates() -> None:
    recs = [record(i) for i in range(3000)]
    recs[5] = record(5, text=recs[4]["text"])          # exact duplicate text
    recs[6] = record(6, language_score=0.1)             # rejected
    targets = {"train": 60_000, "val": 8_000, "test": 8_000}
    stats, rows = run(iter(recs), targets)
    assert stats["complete"]
    assert stats["exact_duplicates"] == 1 and stats["rejected"] == {"language_score": 1}
    ids = [r["id"] for p in PARTS for r in rows[p]]
    assert len(ids) == len(set(ids))
    for p in PARTS:
        assert stats["parts"][p]["bytes"] >= targets[p]
        assert stats["parts"][p]["docs"] == len(rows[p])
        assert all(part_of(r["id"], targets) == p for r in rows[p])
    assert stats["seen"] < len(recs)                    # stopped once every part was full


def test_split_weights_keep_val_and_test_and_only_add_train() -> None:
    """A bigger train target with the earlier run's split weights keeps that run's val and test byte for byte
    (same documents in the same order) and its train documents, and adds train documents only."""
    recs = [record(i) for i in range(6000)]
    small = {"train": 60_000, "val": 8_000, "test": 8_000}
    _, before = run(iter(recs), small)
    writers = {p: io.StringIO() for p in PARTS}
    stats = select(iter(recs), {**small, "train": 180_000}, Filters(), writers, log_every=0, split_weights=small)
    after = {p: [json.loads(line) for line in writers[p].getvalue().splitlines()] for p in PARTS}
    assert stats["complete"]
    assert after["val"] == before["val"] and after["test"] == before["test"]
    assert {r["id"] for r in before["train"]} < {r["id"] for r in after["train"]}
    assert stats["parts"]["train"]["bytes"] >= 180_000
    assert all(part_of(r["id"], small) == p for p in PARTS for r in after[p])
    # without the weights the bigger target moves the split, so val and test change
    _, moved = run(iter(recs), {**small, "train": 180_000})
    assert moved["val"] != before["val"]


def test_select_reports_an_incomplete_stream() -> None:
    stats, rows = run(iter([record(i) for i in range(10)]), {"train": 10**9, "val": 10, "test": 10})
    assert not stats["complete"] and stats["seen"] == 10


def test_row_group_order_visits_each_once() -> None:
    assert sorted(row_group_order(1049, 97)) == list(range(1049))
    assert row_group_order(10, 4)[:3] == [0, 7, 4]  # 4, 5 and 6 share a factor with 10, so the stride becomes 7
    assert sorted(row_group_order(10, 4)) == list(range(10))
