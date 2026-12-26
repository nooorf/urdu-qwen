"""A1 val/test documents that share a word 13-gram with SFT data, to keep them out of the Urdu held-out streams.

    python prep/heldout_overlap.py --sft-dirs data/sft-v2 data/sft-v3 --out data/a1/heldout_sft_overlap.txt

SFT data v2 and v3 were built while the A1 corpus was not on this machine, so their check against A1 val/test
(prep/build_sft_data.py, step 8) was skipped and recorded as skipped. This runs the same comparison the other way
round: it indexes the word 13-grams (prep/decontam.py, every n-gram, no sampling) of every message of every example
in the given SFT folders (train and val files), then lists each A1 val/test document that shares one.
prep/build_cpt_data.py --heldout-exclude leaves those documents out of the Urdu held-out streams, so no model is
scored on Urdu text it saw during SFT.

Writes --out (one hex blake2b-16 digest of the document bytes per line, the key build_cpt_data.py uses) and
--summary (default results/heldout_overlap.json): documents scanned and hit per file, the SFT files with their
sha256, and which SFT sources and examples hold the shared text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep.a1_corpus import DocReader, sha256_file  # noqa: E402
from prep.decontam import NgramIndex  # noqa: E402

log = logging.getLogger("heldout_overlap")

N = 13


def sft_files(dirs: Sequence[Path]) -> list[Path]:
    files = [p for d in dirs for p in sorted(d.glob("*.jsonl"))]
    if not files:
        raise SystemExit(f"no .jsonl files in {', '.join(map(str, dirs))}")
    return files


def sft_messages(files: Sequence[Path]) -> Iterator[tuple[str, str, str]]:
    """(source, example id, message text) for every message of every example."""
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for m in r["messages"]:
                    yield str(r.get("source", "?")), str(r.get("id", "?")), m["content"]


def find_overlap(a1_files: Sequence[Path], files: Sequence[Path], n: int = N) -> dict[str, Any]:
    """Digests of the A1 documents sharing a word n-gram with the SFT messages, and where the shared text is."""
    index = NgramIndex(n).add_all(text for _, _, text in sft_messages(files))
    log.info("SFT index: %s", index.describe())
    hits: dict[str, list[str]] = {}
    per_file: dict[str, dict[str, int]] = {}
    hit_docs = NgramIndex(n)
    for path in a1_files:
        docs = hit_count = 0
        hits[path.name] = []
        for data in DocReader(path):
            docs += 1
            text = data.decode("utf-8", errors="replace")
            if index.hit(text):
                hit_count += 1
                hits[path.name].append(hashlib.blake2b(data, digest_size=16).hexdigest())
                hit_docs.add(text, exact_short=False)
        per_file[path.name] = {"docs": docs, "hits": hit_count}
        log.info("%s: %d of %d documents share a %d-gram with SFT data", path.name, hit_count, docs, n)
    sources: Counter[str] = Counter()
    examples: set[str] = set()
    if hit_docs.texts:   # second pass: which SFT examples hold the shared text
        for source, ex_id, text in sft_messages(files):
            if ex_id not in examples and hit_docs.hit(text):
                examples.add(ex_id)
                sources[source] += 1
    return {"n": n, "sft_index": index.describe(), "files": per_file, "digests": hits,
            "sft_examples_with_shared_text": {"total": len(examples), "by_source": dict(sources.most_common()),
                                              "ids": sorted(examples)[:200]}}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a1-dir", type=Path, default=ROOT / "data" / "a1")
    p.add_argument("--sft-dirs", type=Path, nargs="+", required=True, help="SFT data folders (every *.jsonl in them)")
    p.add_argument("--out", type=Path, required=True, help="digest list for build_cpt_data.py --heldout-exclude")
    p.add_argument("--summary", type=Path, default=ROOT / "results" / "heldout_overlap.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    files = sft_files(args.sft_dirs)
    a1_files = [args.a1_dir / "val.txt", args.a1_dir / "test.txt"]
    result = find_overlap(a1_files, files)
    digests = sorted({d for ds in result.pop("digests").values() for d in ds})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(d + "\n" for d in digests), encoding="utf-8")
    result.update({
        "a1": {p.name: sha256_file(p) for p in a1_files},
        "sft_files": {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): sha256_file(p) for p in files},
        "excluded_digests": len(digests), "out": str(args.out),
        "seconds": round(time.perf_counter() - t0, 1), "command": " ".join(sys.argv),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    if (rebuild := args.a1_dir / "REBUILD.json").exists():
        result["a1_rebuild"] = json.loads(rebuild.read_text(encoding="utf-8"))
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(digests)} held-out documents share a {N}-gram with SFT data "
          f"({', '.join(f'{k}: {v['hits']}/{v['docs']}' for k, v in result['files'].items())}); "
          f"SFT sources: {result['sft_examples_with_shared_text']['by_source']}; wrote {args.out} and {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
