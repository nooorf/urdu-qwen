"""Tests for prep/a1_corpus.py, prep/tokstats.py and prep/audit_a1.py on a small synthetic corpus.

Urdu text is built with chr() so no look-alike or invisible character is typed in this file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from prep.a1_corpus import EOT_BYTES, DocReader, read_sha256sums
from prep.audit_a1 import audit, strip_examples
from prep.tokstats import byte_decoder, token_bytes, token_stats


def u(*cps: int) -> str:
    return "".join(map(chr, cps))


# "pakistan" and "urdu" in Urdu letters, and a short Urdu sentence ending in the Urdu full stop.
PAKISTAN = u(0x067E, 0x0627, 0x06A9, 0x0633, 0x062A, 0x0627, 0x0646)
URDU = u(0x0627, 0x0631, 0x062F, 0x0648)
SENTENCE = f"{URDU} {PAKISTAN} {u(0x06A9, 0x06CC)} {URDU} {u(0x06C1, 0x06D2)}" + chr(0x06D4)


def clean_doc(n: int) -> str:
    return f"{SENTENCE} {n}\n{PAKISTAN} {URDU}"


def write_corpus(root: Path, splits: dict[str, list[bytes]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest_splits = {}
    sums = []
    for split, docs in splits.items():
        data = b"".join(d + EOT_BYTES for d in docs)
        (root / f"{split}.txt").write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        manifest_splits[split] = {"file": f"{split}.txt", "docs": len(docs), "bytes": len(data), "sha256": digest}
        sums.append(f"{digest}  {split}.txt\n")
    manifest = json.dumps({"splits": manifest_splits}).encode()
    (root / "manifest.json").write_bytes(manifest)
    sums.append(f"{hashlib.sha256(manifest).hexdigest()}  manifest.json\n")
    (root / "SHA256SUMS").write_text("".join(sums))


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    train = [clean_doc(i).encode() for i in range(6)]
    train += [
        f"{SENTENCE} <p class=\"x\">{URDU}</p>".encode(),            # 6 html_tag (twice)
        f"{SENTENCE} AT&amp;T".encode(),                             # 7 html_entity
        f"{SENTENCE} https://example.com/a".encode(),                # 8 url
        f"{SENTENCE} someone@example.com".encode(),                  # 9 email
        f"{SENTENCE} <|im_start|>".encode(),                         # 10 special_token
        f"{SENTENCE} {chr(0xFFFD)}".encode(),                        # 11 replacement_char
        f"{SENTENCE}{chr(0x200F)}".encode(),                         # 12 suspicious_char (RLM) + not normalized
        f"{SENTENCE} [[{URDU}]]".encode(),                           # 13 wiki_markup
        f"{u(0x0627, 0x064A)}".encode(),                             # 14 not_normalized (Arabic yeh)
        b"This document is written almost entirely in English words.",  # 15 mostly_latin
        SENTENCE.encode()[:-1] + b"\xff",                            # 16 invalid_utf8
        clean_doc(0).encode(),                                       # 17 duplicate of doc 0
    ]
    val = [clean_doc(100).encode(), clean_doc(1).encode()]           # doc 1 leaks from train
    test = [clean_doc(200).encode(), clean_doc(201).encode()]
    write_corpus(tmp_path / "a1", {"train": train, "val": val, "test": test})
    return tmp_path / "a1"


def test_doc_reader_handles_eot_across_chunks(tmp_path: Path) -> None:
    docs = [b"alpha", b"", chr(0x0627).encode() * 3, b"<|endoftext", b"omega"]
    path = tmp_path / "x.txt"
    data = b"".join(d + EOT_BYTES for d in docs)
    path.write_bytes(data)
    for chunk in (1, 2, 5, 7, 13, 1 << 20):
        reader = DocReader(path, chunk_size=chunk)
        assert list(reader) == docs
        assert reader.sha256 == hashlib.sha256(data).hexdigest()
        assert reader.bytes == len(data)
        assert reader.trailing == b""


def test_doc_reader_reports_trailing_text(tmp_path: Path) -> None:
    path = tmp_path / "x.txt"
    path.write_bytes(b"a" + EOT_BYTES + b"dangling")
    reader = DocReader(path, chunk_size=3)
    assert list(reader) == [b"a"]
    assert reader.trailing == b"dangling"


def test_audit_finds_every_planted_problem(corpus: Path) -> None:
    r = audit(corpus, n_examples=3)
    train = r["splits"]["train"]
    checks = {name: (h["docs"], h["occurrences"]) for name, h in train["checks"].items()}
    assert checks["html_tag"] == (1, 2)
    assert checks["html_entity"] == (1, 1)
    assert checks["url"] == (1, 1)
    assert checks["email"] == (1, 1)
    assert checks["special_token"] == (1, 1)
    assert checks["replacement_char"] == (1, 1)
    assert checks["suspicious_char"] == (1, 1)
    assert checks["wiki_markup"] == (1, 2)
    assert checks["not_normalized"] == (2, 2)
    assert checks["mostly_latin"] == (1, 1)
    assert checks["invalid_utf8"] == (1, 1)
    assert checks["empty"] == (0, 0)
    assert train["suspicious_char_codes"] == {"U+200F Cf": 1}
    assert train["exact_duplicate_docs"] == 1
    assert train["docs"] == 18
    for split in ("val", "test"):
        assert all(h["docs"] == 0 for h in r["splits"][split]["checks"].values()), split
    assert r["cross_split_duplicates"] == {"train&val": 1, "train&test": 0, "val&test": 0}
    assert r["ok"] and r["manifest_sha256_ok"]
    assert all(v["ok"] for v in r["integrity"].values())
    example = train["checks"]["html_tag"]["examples"][0]
    assert example["doc"] == 6 and example["match"] == '<p class="x">'
    assert "examples" not in strip_examples(r)["splits"]["train"]["checks"]["html_tag"]


def test_audit_detects_a_changed_file(corpus: Path) -> None:
    path = corpus / "val.txt"
    path.write_bytes(path.read_bytes().replace(b"100", b"101"))
    r = audit(corpus)
    assert not r["ok"]
    problems = r["integrity"]["val"]["problems"]
    assert any("manifest sha256" in p for p in problems) and "SHA256SUMS mismatch" in problems
    assert r["integrity"]["train"]["ok"]


def test_audit_with_limit_skips_integrity(corpus: Path) -> None:
    r = audit(corpus, limit=3)
    assert r["integrity"] == {} and r["splits"]["train"]["docs"] == 3


def test_read_sha256sums_binary_marker(tmp_path: Path) -> None:
    (tmp_path / "SHA256SUMS").write_text("ab  train.txt\ncd *val.txt\n\n")
    assert read_sha256sums(tmp_path) == {"train.txt": "ab", "val.txt": "cd"}


def test_byte_decoder_is_a_bijection() -> None:
    table = byte_decoder()
    assert sorted(table.values()) == list(range(256))
    assert len(table) == 256
    assert token_bytes(chr(0x0120) + "the") == b" the"  # U+0120 stands for the space byte in GPT-2-style vocabularies


@pytest.fixture(scope="module")
def qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")


def test_token_stats_english_and_urdu(qwen_tokenizer) -> None:
    english = token_stats(["The quick brown fox jumps over the lazy dog."] * 3, qwen_tokenizer)
    assert english["partial_char_token_share"] == 0
    assert english["bytes_per_token"] > 3
    urdu = token_stats([clean_doc(i) for i in range(5)], qwen_tokenizer)
    assert urdu["tokens"] > 0 and urdu["docs"] == 5
    assert urdu["bytes_per_token"] < english["bytes_per_token"]


def test_special_token_strings_stay_text(qwen_tokenizer) -> None:
    stats = token_stats(["<|im_start|>"], qwen_tokenizer)
    assert stats["tokens"] > 1  # split as plain text, not the single control token


def test_audit_with_tokenizer(corpus: Path, qwen_tokenizer) -> None:
    r = audit(corpus, tokenizer=qwen_tokenizer, sample_mb=0.0001)
    q = r["qwen_tokenizer"]
    assert q["tokenizer"]["vocab_size"] > 150_000
    assert set(q["estimated_tokens"]) == {"train", "val", "test"}
