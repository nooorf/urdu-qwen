"""Step 3: CPT token data. One training stream per Urdu share, plus held-out val and test streams.

    python prep/build_cpt_data.py                                  # 30M tokens per mix, shares 0.5 0.75 1.0
    python prep/build_cpt_data.py --budget 1000000 --out-dir /tmp/cpt   # smoke test

Inputs: data/a1/{train,val,test}.txt (Urdu, Step 1) and data/english/{train,val,test}.jsonl (Step 2).
Output, in data/cpt/:

    u50/train.bin, u75/train.bin, u100/train.bin   one per --urdu-shares value, each exactly --budget tokens
    heldout/{val,test}_{ur,en}.bin                  at most --heldout-tokens each
    manifest.json                                  everything below, with sha256 of every file

Each .bin is a flat array of Qwen2.5 token ids, uint32 little-endian, no header. Every document
is followed by <|endoftext|> (id 151643), Qwen's own document separator; the trainer cuts the
stream into fixed-length blocks, so the sequence length stays a training choice.

How the mixes are controlled (Q1 changes only the Urdu share):
- Every mix has exactly `budget` tokens, EOS included: round(share * budget) Urdu, the rest English.
- Documents are taken in a fixed pseudo-random order (blake2b of the document), and every mix takes
  a prefix of the same order, so the Urdu of u50 is inside the Urdu of u75, which is inside u100,
  and the English of u75 is inside the English of u50. The last document of a prefix is truncated
  to hit the count exactly.
- Within a mix, Urdu and English documents are interleaved in a pseudo-random order.

Cleaning on top of A1 (the brief's Stage 1): an Urdu document is dropped if it is not valid UTF-8,
holds an HTML tag, U+FFFD, a control/format/private-use character or a chat special-token string
(the checks of prep/audit_a1.py), or is an exact copy of a val or test document (no leak into the
held-out sets). Text is tokenized with split_special_tokens=True, so a string such as
<|im_start|> inside a document can never become a control token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep.a1_corpus import DocReader, sha256_file  # noqa: E402
from prep.audit_a1 import CHECKS  # noqa: E402
from prep.tokstats import describe_tokenizer  # noqa: E402

log = logging.getLogger("build_cpt_data")

DTYPE = np.dtype("<u4")
DROP_CHECKS = ("html_tag", "replacement_char", "suspicious_char", "special_token")
DEFAULT_URDU_BYTES_PER_TOKEN = 2.0  # used only if results/a1_audit.json is missing; low on purpose (reads more)


def hash_unit(data: bytes) -> float:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little") / 2**64


@dataclass
class Doc:
    key: str             # stable id: blake2b of the A1 document, or the FineWeb id
    ids: np.ndarray      # token ids, no EOS
    nbytes: int


@dataclass
class Item:
    order: float
    key: str
    text: str


def drop_reason(text: str) -> str | None:
    for name in DROP_CHECKS:
        if CHECKS[name][0].search(text):
            return name
    return None


def read_urdu(path: Path, keep_below: float = 1.0, exclude: frozenset[bytes] = frozenset(), min_order: float = 0.0,
              exclude_reason: str = "in_val_or_test") -> tuple[list[Item], Counter]:
    """A1 documents with min_order <= hash order < keep_below that pass the checks, in hash order. A document whose
    16-byte blake2b is in `exclude` is dropped and counted as dropped:<exclude_reason>."""
    stats: Counter[str] = Counter()
    items: list[Item] = []
    for data in DocReader(path):
        stats["read"] += 1
        order = hash_unit(data)
        if order >= keep_below:
            continue
        if order < min_order:
            stats["skipped:below_min_order"] += 1
            continue
        stats["sampled"] += 1
        digest = hashlib.blake2b(data, digest_size=16).digest()
        if digest in exclude:
            stats[f"dropped:{exclude_reason}"] += 1
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            stats["dropped:invalid_utf8"] += 1
            continue
        if not text.strip():
            stats["dropped:empty"] += 1
            continue
        if reason := drop_reason(text):
            stats[f"dropped:{reason}"] += 1
            continue
        items.append(Item(order, digest.hex(), text))
    items.sort(key=lambda it: it.order)
    stats["kept"] = len(items)
    return items, stats


def doc_digests(paths: Iterable[Path]) -> frozenset[bytes]:
    return frozenset(hashlib.blake2b(data, digest_size=16).digest() for p in paths for data in DocReader(p))


def read_english(path: Path) -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            items.append(Item(hash_unit(str(r["id"]).encode("utf-8")), str(r["id"]), r["text"]))
    items.sort(key=lambda it: it.order)
    return items


def tokenize_until(items: Sequence[Item], tokenizer: Any, target: int, batch_size: int = 256) -> list[Doc]:
    """Whole documents, in order, until their tokens plus one EOS each reach `target` (or the items run out)."""
    docs: list[Doc] = []
    total = 0
    for start in range(0, len(items), batch_size):
        if total >= target:
            break
        batch = items[start:start + batch_size]
        encoded = tokenizer([it.text for it in batch], add_special_tokens=False, split_special_tokens=True,
                            return_attention_mask=False)["input_ids"]
        for it, ids in zip(batch, encoded):
            if total >= target:
                break
            docs.append(Doc(it.key, np.asarray(ids, dtype=DTYPE), len(it.text.encode("utf-8"))))
            total += len(ids) + 1
    return docs


def prefix(docs: Sequence[Doc], target: int, exact: bool = True) -> list[Doc]:
    """The shortest prefix whose tokens + one EOS per document reach `target`; the last document is cut so
    the total is exactly `target`. With exact=False a short supply is returned whole instead of failing."""
    out: list[Doc] = []
    total = 0
    for d in docs:
        if total >= target:
            break
        room = target - total - 1          # tokens of this document that fit before its EOS
        if room < len(d.ids):
            out.append(Doc(d.key, d.ids[:max(0, room)], d.nbytes))
            total = target
            break
        out.append(d)
        total += len(d.ids) + 1
    if total < target and exact:
        raise ValueError(f"only {total:,} tokens available, {target:,} needed")
    return out


def write_stream(docs: Sequence[Doc], path: Path, eos: int, interleave: bool = False) -> dict[str, Any]:
    """Write documents (each + EOS) to `path`; with interleave, in a hash order of their keys."""
    if interleave:
        docs = sorted(docs, key=lambda d: hash_unit(b"order:" + d.key.encode("utf-8")))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    h = hashlib.sha256()
    n = 0
    eos_arr = np.asarray([eos], dtype=DTYPE)
    try:
        with open(tmp, "wb") as f:
            for d in docs:
                for arr in (d.ids, eos_arr):
                    b = arr.astype(DTYPE, copy=False).tobytes()
                    f.write(b)
                    h.update(b)
                    n += len(arr)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"file": str(path.name), "tokens": n, "docs": len(docs), "sha256": h.hexdigest()}


def describe(docs: Sequence[Doc]) -> dict[str, Any]:
    return {"docs": len(docs), "tokens": int(sum(len(d.ids) + 1 for d in docs)),
            "text_bytes_of_docs_used": int(sum(d.nbytes for d in docs))}


def mix_name(share: float) -> str:
    return f"u{round(share * 100)}"


def urdu_bytes_per_token(audit_path: Path) -> tuple[float, str]:
    if audit_path.exists():
        a = json.loads(audit_path.read_text(encoding="utf-8"))
        bpt = a.get("qwen_tokenizer", {}).get("urdu", {}).get("bytes_per_token")
        if bpt:
            return float(bpt), str(audit_path)
    return DEFAULT_URDU_BYTES_PER_TOKEN, "default"


def build(a1_dir: Path, en_dir: Path, out_dir: Path, tokenizer: Any, budget: int, shares: Sequence[float],
          heldout_tokens: int, margin: float = 1.3, urdu_bpt: float = DEFAULT_URDU_BYTES_PER_TOKEN,
          heldout_min_order: float = 0.0, heldout_exclude: frozenset[bytes] = frozenset()) -> dict[str, Any]:
    """The mixes and held-out streams. The Urdu held-out streams take val/test documents with hash order at least
    heldout_min_order (default: all), minus those in heldout_exclude (16-byte blake2b digests of documents)."""
    eos = tokenizer.eos_token_id
    t0 = time.perf_counter()
    need_ur = max(round(s * budget) for s in shares)
    need_en = max(budget - round(s * budget) for s in shares)

    # Urdu train: a hash sample big enough for the largest Urdu share, minus val/test copies.
    train_bytes = (a1_dir / "train.txt").stat().st_size
    keep_below = min(1.0, need_ur * urdu_bpt * margin / max(1, train_bytes))
    exclude = doc_digests([a1_dir / "val.txt", a1_dir / "test.txt"])
    attempts: list[dict[str, Any]] = []
    while True:
        log.info("reading A1 train.txt: keep hash order < %.4f for %s Urdu tokens", keep_below, f"{need_ur:,}")
        ur_items, ur_stats = read_urdu(a1_dir / "train.txt", keep_below, exclude)
        ur_docs = tokenize_until(ur_items, tokenizer, need_ur)
        del ur_items
        have = sum(len(d.ids) + 1 for d in ur_docs)
        attempts.append({"keep_below": round(keep_below, 6), "tokens": have})
        log.info("Urdu sample: %s; %s tokens", dict(ur_stats), f"{have:,}")
        if have >= need_ur or keep_below >= 1.0:
            break
        keep_below = min(1.0, keep_below * 1.25 * need_ur / max(1, have))   # short: widen the sample and reread
    en_docs = tokenize_until(read_english(en_dir / "train.jsonl"), tokenizer, need_en) if need_en else []
    log.info("tokenized %d Urdu and %d English documents", len(ur_docs), len(en_docs))

    manifest: dict[str, Any] = {"budget": budget, "shares": list(shares), "eos_id": eos, "dtype": "uint32 little-endian",
                                "urdu_sample": {"keep_below": round(keep_below, 6), "margin": margin, "attempts": attempts,
                                                "bytes_per_token_assumed": urdu_bpt, **dict(ur_stats)},
                                "mixes": {}, "heldout": {}}
    for share in shares:
        n_ur = round(share * budget)
        try:
            ur = prefix(ur_docs, n_ur) if n_ur else []
            en = prefix(en_docs, budget - n_ur) if budget - n_ur else []
        except ValueError as e:
            raise SystemExit(f"{mix_name(share)}: {e}; the corpus is too small for this budget "
                             "(English: build a bigger replay buffer with prep/english_replay.py --train-mb)") from e
        name = mix_name(share)
        info = write_stream([*ur, *en], out_dir / name / "train.bin", eos, interleave=True)
        manifest["mixes"][name] = {"urdu_share": share, **info, "urdu": describe(ur), "english": describe(en)}
        log.info("%s: %s tokens (%s Urdu, %s English)", name, f"{info['tokens']:,}", f"{n_ur:,}", f"{budget - n_ur:,}")

    selection: dict[str, dict[str, int]] = {}
    held: dict[str, list[Item]] = {}
    for name in ("val", "test"):
        held[f"{name}_ur"], st = read_urdu(a1_dir / f"{name}.txt", 1.0, heldout_exclude, heldout_min_order,
                                           exclude_reason="excluded")
        selection[f"{name}_ur"] = dict(st)
    held["val_en"], held["test_en"] = read_english(en_dir / "val.jsonl"), read_english(en_dir / "test.jsonl")
    manifest["heldout_rule"] = {"urdu_min_order": heldout_min_order, "urdu_exclude_digests": len(heldout_exclude),
                                "urdu_selection": selection}
    for name, items in held.items():
        docs = prefix(tokenize_until(items, tokenizer, heldout_tokens), heldout_tokens, exact=False)
        info = write_stream(docs, out_dir / "heldout" / f"{name}.bin", eos)
        manifest["heldout"][name] = {**info, **describe(docs), "available_docs": len(items)}
    manifest["seconds"] = round(time.perf_counter() - t0, 1)
    return manifest


def check_streams(manifest: dict[str, Any], out_dir: Path) -> None:
    """Every mix file has exactly `budget` tokens and ends with EOS."""
    for name, m in manifest["mixes"].items():
        arr = np.memmap(out_dir / name / "train.bin", dtype=DTYPE, mode="r")
        assert len(arr) == manifest["budget"] == m["tokens"], name
        assert arr[-1] == manifest["eos_id"], name


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a1-dir", type=Path, default=ROOT / "data" / "a1")
    p.add_argument("--english-dir", type=Path, default=ROOT / "data" / "english")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "cpt")
    p.add_argument("--budget", type=int, default=30_000_000, help="tokens per mix, EOS included")
    p.add_argument("--urdu-shares", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    p.add_argument("--heldout-tokens", type=int, default=1_000_000, help="cap for each held-out stream")
    p.add_argument("--margin", type=float, default=1.3, help="oversampling of the Urdu hash sample (widened and reread if short)")
    p.add_argument("--heldout-min-order", type=float, default=0.0,
                   help="Urdu held-out streams use only val/test documents whose hash order is at least this; pass the "
                        "keep_below of an earlier build so no document an earlier run could have trained on is scored")
    p.add_argument("--heldout-exclude", type=Path,
                   help="file of hex blake2b-16 document digests (one per line) left out of the Urdu held-out streams, "
                        "e.g. from prep/heldout_overlap.py")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--tokenizer-revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    p.add_argument("--summary", type=Path, help="default results/cpt_data.json when writing to data/cpt")
    args = p.parse_args()
    if any(not 0 <= s <= 1 for s in args.urdu_shares):
        p.error("--urdu-shares must be in [0, 1]")
    if not 0 <= args.heldout_min_order < 1:
        p.error("--heldout-min-order must be in [0, 1)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()  # silences the "longer than the model maximum" warning: we only count tokens
    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)

    bpt, bpt_source = urdu_bytes_per_token(ROOT / "results" / "a1_audit.json")
    exclude = frozenset(bytes.fromhex(line.strip()) for line in args.heldout_exclude.read_text().splitlines()
                        if line.strip()) if args.heldout_exclude else frozenset()
    manifest = build(args.a1_dir, args.english_dir, args.out_dir, tok, args.budget, args.urdu_shares,
                     args.heldout_tokens, args.margin, bpt, args.heldout_min_order, exclude)
    check_streams(manifest, args.out_dir)
    manifest["urdu_sample"]["bytes_per_token_source"] = bpt_source
    manifest["tokenizer"] = {**describe_tokenizer(tok), "revision": args.tokenizer_revision}
    manifest["inputs"] = {"a1_dir": str(args.a1_dir), "english_dir": str(args.english_dir),
                          **({"heldout_exclude": str(args.heldout_exclude)} if args.heldout_exclude else {})}
    if (rebuild := args.a1_dir / "REBUILD.json").exists():   # data/a1 rebuilt from the public sources (no own scrape)
        manifest["inputs"]["a1_rebuild"] = json.loads(rebuild.read_text(encoding="utf-8"))
    manifest["command"] = " ".join(sys.argv)
    manifest["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (args.out_dir / "manifest.json").write_text(text, encoding="utf-8")
    summary = args.summary
    if summary is None and args.out_dir.resolve() == (ROOT / "data" / "cpt").resolve():
        summary = ROOT / "results" / "cpt_data.json"
    if summary is not None:
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(text, encoding="utf-8")

    print(f"\n{'stream':<10}{'tokens':>14}{'Urdu docs':>11}{'English docs':>14}")
    for name, m in manifest["mixes"].items():
        print(f"{name:<10}{m['tokens']:>14,}{m['urdu']['docs']:>11,}{m['english']['docs']:>14,}")
    for name, m in manifest["heldout"].items():
        print(f"{name:<10}{m['tokens']:>14,}{m['docs']:>11,}")
    print(f"Urdu sample: {manifest['urdu_sample']}")
    print(f"wrote {args.out_dir}/ in {manifest['seconds']:,.0f} s" + (f"; summary {summary}" if summary else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
