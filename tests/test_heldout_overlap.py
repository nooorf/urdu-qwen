"""Tests for prep/heldout_overlap.py on a tiny A1 val/test and SFT folder."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

from prep.a1_corpus import EOT_BYTES
from prep.heldout_overlap import find_overlap, sft_files

ROOT = Path(__file__).resolve().parents[1]
LETTERS = [chr(c) for c in (0x0627, 0x0628, 0x067E, 0x062A, 0x0633, 0x0634, 0x062F, 0x0631, 0x06A9, 0x06AF,
                            0x0644, 0x0645, 0x0646, 0x0648, 0x06C1, 0x06CC, 0x06D2)]


def urdu_words(rng: random.Random, n: int) -> list[str]:
    return ["".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 6))) for _ in range(n)]


def make(tmp_path: Path) -> tuple[Path, Path, list[str], list[str]]:
    rng = random.Random(3)
    a1, sft = tmp_path / "a1", tmp_path / "sft-v9"
    a1.mkdir()
    sft.mkdir()
    val = [" ".join(urdu_words(rng, 80)) for _ in range(3)]
    test = [" ".join(urdu_words(rng, 80)) for _ in range(2)]
    for name, docs in (("val", val), ("test", test)):
        (a1 / f"{name}.txt").write_bytes(b"".join(d.encode() + EOT_BYTES for d in docs))
    shared = " ".join(val[1].split()[20:34])                       # 14 words of val doc 1
    near = " ".join(test[0].split()[40:52])                        # only 12 words of test doc 0: no 13-gram
    rows = [
        {"id": "xlsum_ur:7", "source": "xlsum_ur", "messages": [
            {"role": "user", "content": "summarise: " + shared}, {"role": "assistant", "content": "ok"}]},
        {"id": "aya_ur:1", "source": "aya_ur", "messages": [
            {"role": "user", "content": near}, {"role": "assistant", "content": " ".join(urdu_words(rng, 30))}]},
    ]
    (sft / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (sft / "val.jsonl").write_text("", encoding="utf-8")
    return a1, sft, val, test


def test_find_overlap_lists_only_documents_sharing_a_13_gram(tmp_path: Path) -> None:
    a1, sft, val, _ = make(tmp_path)
    r = find_overlap([a1 / "val.txt", a1 / "test.txt"], sft_files([sft]))
    assert r["digests"]["val.txt"] == [hashlib.blake2b(val[1].encode(), digest_size=16).hexdigest()]
    assert r["digests"]["test.txt"] == []
    assert r["files"] == {"val.txt": {"docs": 3, "hits": 1}, "test.txt": {"docs": 2, "hits": 0}}
    assert r["sft_examples_with_shared_text"] == {"total": 1, "by_source": {"xlsum_ur": 1}, "ids": ["xlsum_ur:7"]}


def test_cli_writes_the_digest_list_and_summary(tmp_path: Path) -> None:
    a1, sft, val, _ = make(tmp_path)
    out, summary = tmp_path / "overlap.txt", tmp_path / "overlap.json"
    subprocess.run([sys.executable, str(ROOT / "prep" / "heldout_overlap.py"), "--a1-dir", str(a1), "--sft-dirs", str(sft),
                    "--out", str(out), "--summary", str(summary)], check=True, capture_output=True)
    assert out.read_text().split() == [hashlib.blake2b(val[1].encode(), digest_size=16).hexdigest()]
    s = json.loads(summary.read_text())
    assert s["excluded_digests"] == 1 and set(s["a1"]) == {"val.txt", "test.txt"} and len(s["sft_files"]) == 2
