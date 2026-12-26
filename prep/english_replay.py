"""Step 2: the English replay buffer, from FineWeb (sample-10BT), streamed.

    python prep/english_replay.py                    # data/english/{train,val,test}.jsonl + meta.json
    python prep/english_replay.py --train-mb 1 --val-mb 0.2 --test-mb 0.2 --out-dir /tmp/en   # smoke test

FineWeb is already deduplicated per crawl and quality-filtered. On top of that we keep a document
only if it passes these checks (reasons for every rejection are counted):
- FineWeb's language is "en" with language_score >= --min-language-score (default 0.85; FineWeb's own cut is 0.65);
- at least --min-words words and at most --max-chars characters;
- no Arabic-script character, so English perplexity measures English only;
- no U+FFFD and no chat special-token string such as <|im_start|>;
- not an exact duplicate of a document already kept (blake2b of the text).

Each kept document goes to train, val or test by a hash of its FineWeb id, with probabilities in
proportion to the size targets, so the three parts are disjoint and fill at about the same rate.
A part that has reached its target takes no more documents; streaming stops when all three are full.
val is the English validation loss during CPT, test the English perplexity in the evaluation. The
dataset revision is pinned and recorded, so the same command selects the same documents.

Reading order. sample-10BT is 15 parquet files of about 1,049 row groups (1,000 documents) each, and
each file runs through the crawls in blocks: its first 60,000 documents come from only 8 of
FineWeb's crawls. So we read row groups directly with pyarrow, from all 15 files in turn, and within
a file at a stride of --stride row groups (wrapping around). The replay buffer then spans many
crawls (2013 to 2024), not one block of each file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from math import gcd
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep.a1_corpus import sha256_file  # noqa: E402

log = logging.getLogger("english_replay")

DATASET = "HuggingFaceFW/fineweb"
CONFIG = "sample-10BT"
PARTS = ("train", "val", "test")
COLUMNS = ["id", "dump", "url", "text", "language", "language_score"]

SPECIAL_TOKEN = re.compile(r"<\|[^<>|\n]{1,40}\|>")
ARABIC_SCRIPT = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in (
    (0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))) + "]")
REPLACEMENT = chr(0xFFFD)


@dataclass(frozen=True)
class Filters:
    min_language_score: float = 0.85
    min_words: int = 50
    max_chars: int = 100_000


def reject_reason(record: dict[str, Any], f: Filters) -> str | None:
    """Why a FineWeb record is not used, or None if it is kept."""
    text = record.get("text") or ""
    if record.get("language", "en") != "en":
        return "language"
    score = record.get("language_score")
    if score is not None and score < f.min_language_score:
        return "language_score"
    if len(text) > f.max_chars:
        return "too_long"
    if len(text.split()) < f.min_words:
        return "too_short"
    if ARABIC_SCRIPT.search(text):
        return "arabic_script"
    if REPLACEMENT in text:
        return "replacement_char"
    if SPECIAL_TOKEN.search(text):
        return "special_token"
    return None


def hash_unit(key: str) -> float:
    """A stable number in [0, 1) from a string."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little") / 2**64


def part_of(doc_id: str, targets: dict[str, int]) -> str:
    """test, val or train, with probabilities in proportion to the targets (in that order on [0, 1))."""
    total = sum(targets.values())
    x = hash_unit(doc_id)
    edge = 0.0
    for part in ("test", "val", "train"):
        edge += targets[part] / total
        if x < edge:
            return part
    return "train"


def select(records: Iterable[dict[str, Any]], targets: dict[str, int], filters: Filters,
           writers: dict[str, IO[str]], log_every: int = 50_000,
           split_weights: dict[str, int] | None = None) -> dict[str, Any]:
    """Stream records into the writers until every part reaches its byte target.

    A document's part comes from its id in proportion to split_weights (default: the targets). Giving the weights
    of an earlier run with a bigger train target keeps that run's val and test exactly (same documents, same
    order, same stopping point) and only adds train documents."""
    weights = split_weights or targets
    kept = {p: Counter() for p in PARTS}
    rejected: Counter[str] = Counter()
    seen_hashes: set[bytes] = set()
    seen = duplicates = skipped_full = 0
    dumps: Counter[str] = Counter()
    start = time.perf_counter()
    for record in records:
        seen += 1
        if log_every and seen % log_every == 0:
            log.info("seen %d: %s MB", seen, ", ".join(f"{p} {kept[p]['bytes'] / 1e6:.1f}" for p in PARTS))
        reason = reject_reason(record, filters)
        if reason:
            rejected[reason] += 1
            continue
        text = record["text"]
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(digest)
        part = part_of(str(record["id"]), weights)
        if kept[part]["bytes"] >= targets[part]:
            skipped_full += 1
            if all(kept[p]["bytes"] >= targets[p] for p in PARTS):
                break
            continue
        line = {"id": record["id"], "dump": record.get("dump"), "url": record.get("url"), "text": text}
        writers[part].write(json.dumps(line, ensure_ascii=False) + "\n")
        kept[part].update(docs=1, bytes=len(text.encode("utf-8")), words=len(text.split()), chars=len(text))
        dumps[record.get("dump") or "unknown"] += 1
        if all(kept[p]["bytes"] >= targets[p] for p in PARTS):
            break
    return {
        "seen": seen, "rejected": dict(rejected.most_common()), "exact_duplicates": duplicates,
        "skipped_part_full": skipped_full, "parts": {p: dict(kept[p]) for p in PARTS},
        "complete": all(kept[p]["bytes"] >= targets[p] for p in PARTS),
        "dumps": len(dumps), "top_dumps": dict(dumps.most_common(10)),
        "seconds": round(time.perf_counter() - start, 1),
    }


def iter_jsonl_texts(path: Path) -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def row_group_order(n_row_groups: int, stride: int) -> list[int]:
    """0, stride, 2*stride, ... mod n: every row group once, spread over the file."""
    while gcd(stride, n_row_groups) != 1:
        stride += 1
    return [(k * stride) % n_row_groups for k in range(n_row_groups)]


def stream_fineweb(revision: str, stride: int) -> Iterator[dict[str, Any]]:
    """Records of sample-10BT: one row group from each file in turn, each file read at a stride."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    paths = sorted(f.path for f in HfApi().list_repo_tree(DATASET, repo_type="dataset", path_in_repo="sample/10BT",
                                                         revision=revision) if f.path.endswith(".parquet"))
    fs = HfFileSystem()
    files = [pq.ParquetFile(fs.open(f"datasets/{DATASET}@{revision}/{path}")) for path in paths]
    orders = [row_group_order(f.metadata.num_row_groups, stride) for f in files]
    log.info("reading %d files, %d row groups", len(files), sum(map(len, orders)))
    for k in range(max(map(len, orders))):
        for f, order in zip(files, orders):
            if k < len(order):
                yield from f.read_row_group(order[k], columns=COLUMNS).to_pylist()


def resolve_revision(revision: str | None) -> str:
    if revision:
        return revision
    from huggingface_hub import HfApi
    return HfApi().dataset_info(DATASET).sha


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "english")
    p.add_argument("--train-mb", type=float, default=100.0, help="about 23M Qwen tokens: the English half of a 50%% mix up to a 46M-token budget")
    p.add_argument("--val-mb", type=float, default=5.0)
    p.add_argument("--test-mb", type=float, default=5.0)
    p.add_argument("--stride", type=int, default=97, help="row-group stride within each parquet file")
    p.add_argument("--split-mb", type=float, nargs=3, metavar=("TRAIN", "VAL", "TEST"),
                   help="weights of the hash split (default: the size targets). Give an earlier run's sizes, e.g. "
                        "100 5 5, with a bigger --train-mb to keep its val and test and only add train documents")
    p.add_argument("--revision", help="FineWeb commit to read (default: the current one, recorded in meta.json)")
    p.add_argument("--min-language-score", type=float, default=Filters.min_language_score)
    p.add_argument("--min-words", type=int, default=Filters.min_words)
    p.add_argument("--max-chars", type=int, default=Filters.max_chars)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B", help="for the English tokens-per-byte figure (on val)")
    p.add_argument("--no-tokenizer", action="store_true")
    p.add_argument("--summary", type=Path, help="default results/english_replay.json for a full-size run, else none")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    filters = Filters(args.min_language_score, args.min_words, args.max_chars)
    targets = {"train": int(args.train_mb * 1e6), "val": int(args.val_mb * 1e6), "test": int(args.test_mb * 1e6)}
    weights = ({"train": int(args.split_mb[0] * 1e6), "val": int(args.split_mb[1] * 1e6),
                "test": int(args.split_mb[2] * 1e6)} if args.split_mb else None)
    revision = resolve_revision(args.revision)
    log.info("%s %s at revision %s; targets %s", DATASET, CONFIG, revision, targets)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tmp = {p: out / f".{p}.jsonl.tmp-{os.getpid()}" for p in PARTS}
    try:
        writers = {p: open(tmp[p], "w", encoding="utf-8") for p in PARTS}
        try:
            stats = select(stream_fineweb(revision, args.stride), targets, filters, writers, split_weights=weights)
        finally:
            for w in writers.values():
                w.close()
        if not stats["complete"]:
            raise SystemExit(f"the stream ended before every part was full: {stats['parts']}")
        for p in PARTS:
            os.replace(tmp[p], out / f"{p}.jsonl")
    finally:
        for t in tmp.values():
            t.unlink(missing_ok=True)

    meta: dict[str, Any] = {
        "dataset": DATASET, "config": CONFIG, "revision": revision, "licence": "ODC-By 1.0 (and Common Crawl terms of use)",
        "filters": asdict(filters), "targets_bytes": targets, "split_weights_bytes": weights or targets,
        "split_rule": "blake2b-64(FineWeb id) / 2^64 in [0, 1): test, val, train in proportion to the split weights",
        "read_order": f"one row group from each sample/10BT file in turn; within a file row groups k*{args.stride} mod n",
        **stats,
        "files": {p: {"file": f"{p}.jsonl", "sha256": sha256_file(out / f"{p}.jsonl")} for p in PARTS},
        "command": " ".join(sys.argv), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not args.no_tokenizer:
        from transformers import AutoTokenizer

        from prep.tokstats import describe_tokenizer, token_stats
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        meta["qwen_tokenizer"] = {"tokenizer": describe_tokenizer(tok), "sample": "val.jsonl, all of it",
                                  "english": token_stats(iter_jsonl_texts(out / "val.jsonl"), tok)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = args.summary
    if summary is None and (args.train_mb, args.val_mb, args.test_mb) == (100.0, 5.0, 5.0):
        summary = ROOT / "results" / "english_replay.json"
    if summary is not None:
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\nseen {stats['seen']:,} FineWeb documents in {stats['seconds']:,.0f} s; rejected {stats['rejected']}; "
          f"duplicates {stats['exact_duplicates']:,}")
    for p in PARTS:
        k = stats["parts"][p]
        print(f"  {p:<5} {k['docs']:>8,} docs {k['bytes'] / 1e6:>9,.2f} MB {k['words']:>12,} words")
    if "qwen_tokenizer" in meta:
        e = meta["qwen_tokenizer"]["english"]
        print(f"  Qwen on English val: {e['bytes_per_token']} bytes/token, {e['tokens_per_word']} tokens/word")
    print(f"wrote {out}/{{train,val,test}}.jsonl and meta.json" + (f", {summary}" if summary else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
