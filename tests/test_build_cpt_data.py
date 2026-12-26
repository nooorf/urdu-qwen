"""Tests for prep/build_cpt_data.py on a synthetic A1 corpus and replay buffer, with the real Qwen tokenizer."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from prep.a1_corpus import EOT_BYTES
from prep.build_cpt_data import DTYPE, Doc, build, check_streams, prefix, read_urdu, write_stream

EOS = 151643


def u(*cps: int) -> str:
    return "".join(map(chr, cps))


LETTERS = [u(c) for c in (0x0627, 0x0628, 0x067E, 0x062A, 0x0633, 0x0634, 0x062F, 0x0631, 0x06A9, 0x06AF,
                          0x0644, 0x0645, 0x0646, 0x0648, 0x06C1, 0x06CC, 0x06D2)]


def urdu_doc(rng: random.Random) -> str:
    words = ["".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 6))) for _ in range(rng.randint(30, 200))]
    return " ".join(words) + chr(0x06D4)


def english_doc(rng: random.Random) -> str:
    vocab = "the a river city people market school water light morning road green house old new".split()
    return " ".join(rng.choice(vocab) for _ in range(rng.randint(60, 300))) + "."


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("in")
    rng = random.Random(7)
    a1, en = root / "a1", root / "english"
    a1.mkdir()
    en.mkdir()
    val = [urdu_doc(rng) for _ in range(40)]
    test = [urdu_doc(rng) for _ in range(40)]
    train = [urdu_doc(rng) for _ in range(1500)]
    train += [val[0], test[0]]                                   # leaks: must be dropped
    train += [urdu_doc(rng) + " <div>x</div>", urdu_doc(rng) + chr(0xFFFD), "<|im_start|>" + urdu_doc(rng)]
    for name, docs in (("train", train), ("val", val), ("test", test)):
        (a1 / f"{name}.txt").write_bytes(b"".join(d.encode() + EOT_BYTES for d in docs))
    with open(a1 / "train.txt", "ab") as f:
        f.write(b"\xff\xfe broken" + EOT_BYTES)
    for name, n in (("train", 800), ("val", 60), ("test", 60)):
        with open(en / f"{name}.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps({"id": f"<urn:uuid:{name}-{i}>", "text": english_doc(rng)}) + "\n")
    return a1, en


def test_prefix_is_exact_and_truncates_the_last_document() -> None:
    docs = [Doc(str(i), np.arange(10, dtype=DTYPE), 30) for i in range(5)]   # 11 tokens each with EOS
    out = prefix(docs, 25)
    assert [len(d.ids) for d in out] == [10, 10, 2]                       # 11 + 11 + 3 = 25
    assert prefix(docs, 22) == docs[:2]
    with pytest.raises(ValueError):
        prefix(docs, 100)
    assert len(prefix(docs, 100, exact=False)) == 5


def test_write_stream(tmp_path: Path) -> None:
    docs = [Doc("a", np.array([1, 2], dtype=DTYPE), 2), Doc("b", np.array([], dtype=DTYPE), 0)]
    info = write_stream(docs, tmp_path / "x.bin", EOS)
    assert np.fromfile(tmp_path / "x.bin", dtype=DTYPE).tolist() == [1, 2, EOS, EOS]
    assert info["tokens"] == 4 and info["docs"] == 2


def test_read_urdu_drops_noise_and_leaks(inputs) -> None:
    a1, _ = inputs
    from prep.build_cpt_data import doc_digests
    items, stats = read_urdu(a1 / "train.txt", 1.0, doc_digests([a1 / "val.txt", a1 / "test.txt"]))
    assert stats["dropped:in_val_or_test"] == 2
    assert stats["dropped:html_tag"] == 1 and stats["dropped:replacement_char"] == 1
    assert stats["dropped:special_token"] == 1 and stats["dropped:invalid_utf8"] == 1
    assert stats["kept"] == 1500 == len(items)
    assert [it.order for it in items] == sorted(it.order for it in items)


def test_build_mixes(inputs, tok, tmp_path: Path) -> None:
    a1, en = inputs
    budget, shares = 60_000, (0.5, 0.75, 1.0)
    m = build(a1, en, tmp_path, tok, budget, shares, heldout_tokens=5_000, margin=1.5, urdu_bpt=2.0)
    check_streams(m, tmp_path)
    streams = {n: np.fromfile(tmp_path / n / "train.bin", dtype=DTYPE) for n in ("u50", "u75", "u100")}
    for name, share in zip(("u50", "u75", "u100"), shares):
        mix = m["mixes"][name]
        assert len(streams[name]) == budget
        assert mix["urdu"]["tokens"] == round(share * budget)
        assert mix["english"]["tokens"] == budget - round(share * budget)
        assert int((streams[name] == EOS).sum()) == mix["urdu"]["docs"] + mix["english"]["docs"]
    assert m["mixes"]["u100"]["english"]["docs"] == 0
    # Nested: the smaller Urdu share is a prefix of the larger one (all but its possibly truncated last doc).
    assert m["mixes"]["u50"]["urdu"]["docs"] <= m["mixes"]["u75"]["urdu"]["docs"] <= m["mixes"]["u100"]["urdu"]["docs"]
    # The interleaving mixes languages: Urdu and English documents both appear in the first tenth of u50.
    head = tok.decode(streams["u50"][: budget // 10].tolist())
    assert "river" in head or "market" in head or "school" in head
    assert any(ch in head for ch in LETTERS)
    for name in ("val_ur", "test_ur", "val_en", "test_en"):
        h = m["heldout"][name]
        arr = np.fromfile(tmp_path / "heldout" / f"{name}.bin", dtype=DTYPE)
        assert len(arr) == h["tokens"] <= 5_000 and arr[-1] == EOS


def test_build_is_deterministic(inputs, tok, tmp_path: Path) -> None:
    a1, en = inputs
    first = build(a1, en, tmp_path / "1", tok, 20_000, (0.75,), 2_000, 1.5, 2.0)
    second = build(a1, en, tmp_path / "2", tok, 20_000, (0.75,), 2_000, 1.5, 2.0)
    assert first["mixes"]["u75"]["sha256"] == second["mixes"]["u75"]["sha256"]
    assert first["heldout"] == second["heldout"]


def test_read_urdu_min_order_and_exclude_reason(inputs) -> None:
    a1, _ = inputs
    every, _ = read_urdu(a1 / "val.txt")
    high, stats = read_urdu(a1 / "val.txt", 1.0, frozenset({bytes.fromhex(every[-1].key)}), min_order=0.5,
                            exclude_reason="excluded")
    assert [it.key for it in high] == [it.key for it in every if it.order >= 0.5][:-1]
    assert stats["skipped:below_min_order"] == sum(it.order < 0.5 for it in every)
    assert stats["dropped:excluded"] == 1 and "dropped:in_val_or_test" not in stats


def test_build_heldout_rule(inputs, tok, tmp_path: Path) -> None:
    """The Urdu held-out streams hold only documents at or above the min order and outside the exclude set;
    the English streams and the training mix are unchanged."""
    a1, en = inputs
    plain = build(a1, en, tmp_path / "plain", tok, 20_000, (0.75,), 2_000, 1.5, 2.0)
    val = read_urdu(a1 / "val.txt")[0]
    drop = frozenset({bytes.fromhex(next(it.key for it in val if it.order >= 0.3))})
    ruled = build(a1, en, tmp_path / "ruled", tok, 20_000, (0.75,), 2_000, 1.5, 2.0,
                  heldout_min_order=0.3, heldout_exclude=drop)
    assert ruled["mixes"]["u75"]["sha256"] == plain["mixes"]["u75"]["sha256"]
    for name in ("val_en", "test_en"):
        assert ruled["heldout"][name] == plain["heldout"][name]
    sel = ruled["heldout_rule"]["urdu_selection"]["val_ur"]
    assert sel["skipped:below_min_order"] == sum(it.order < 0.3 for it in val) and sel["dropped:excluded"] == 1
    assert ruled["heldout"]["val_ur"]["available_docs"] == sum(it.order >= 0.3 for it in val) - 1
    first = next(it for it in val if it.order >= 0.3 and bytes.fromhex(it.key) not in drop)
    ids = tok(first.text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    stream = np.fromfile(tmp_path / "ruled" / "heldout" / "val_ur.bin", dtype=DTYPE)
    assert stream[: len(ids)].tolist() == ids          # the stream starts with the first document the rule keeps
    assert plain["heldout_rule"]["urdu_min_order"] == 0.0


def test_build_widens_a_small_urdu_sample(inputs, tok, tmp_path: Path) -> None:
    a1, en = inputs
    m = build(a1, en, tmp_path, tok, 60_000, (1.0,), 1_000, margin=0.2, urdu_bpt=2.0)
    attempts = m["urdu_sample"]["attempts"]
    assert len(attempts) > 1 and attempts[-1]["tokens"] >= 60_000
    assert m["mixes"]["u100"]["tokens"] == 60_000


def test_build_fails_when_the_corpus_is_too_small(inputs, tok, tmp_path: Path) -> None:
    a1, en = inputs
    with pytest.raises(SystemExit, match="too small"):
        build(a1, en, tmp_path, tok, 10_000_000, (1.0,), 1_000)
