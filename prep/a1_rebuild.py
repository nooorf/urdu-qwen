"""Check a rebuild of the Assignment 1 corpus against A1's published counts, and install it as data/a1.

    python prep/a1_rebuild.py --a1-src data/a1_src/urdu-bpe            # check, then link the files into data/a1
    python prep/a1_rebuild.py --a1-src data/a1_src/urdu-bpe --check-only

The A1 corpus files (train/val/test.txt) were not on this machine, so they were rebuilt with A1's own code
(github.com/syed-ahad13/LLM, urdu-bpe/, at commit 1a10412) from the same pinned public inputs: the urwiki
20261001 dump, FineWeb-2 urd_Arab 001_00000.parquet, the UFAL Urdu monolingual corpus and the Makhzan
tarball, each verified against the checksum A1 recorded. Two A1 sources could not be had: our own crawl
(VOA Urdu, Hum Sub; 5.9% of A1's bytes) and Urdu News 1M (0% of A1's corpus, but part of its exact
deduplication; Mendeley now answers scripted downloads with a Cloudflare challenge).

A1's split is decided per source: the kept doc_ids of a source are sorted, shuffled with a seed made from
the source's name, and cut by count. So a source whose kept documents are the same set as in A1 gets
exactly A1's train/val/test. The rebuild can only differ from A1 by documents that A1 dropped as exact
copies of a missing source (dedup "other source"), which only adds documents; so a source whose kept count
equals A1's has the same set, and the same split. This script compares every stage's document count (and
MB) per source with A1's published tables (docs/cleaning_detail.md at 1a10412, copied below) and records,
per source, whether its split is A1's.

Writes data/a1/{train,val,test}.txt and .ids (hard links to the rebuild), manifest.json, budget.json and
REBUILD.json (the comparison), and results/a1_rebuild.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

A1_COMMIT = "1a10412"
# Per source, from A1's docs/cleaning_detail.md (commit 1a10412): documents after each stage, MB (10^6 bytes of text)
# after dedup and in the budget, the budget rate, and the split.
A1_PUBLISHED: dict[str, dict[str, Any]] = {
    "makhzan": {"extract_records": 6_315, "extract_docs": 6_301, "filter_docs": 6_298, "boilerplate_docs": 6_298,
                "dedup_docs": 6_263, "dedup_in_source": 35, "dedup_other_source": 0, "dedup_mb": 50.75,
                "rate": 1.0, "kept_docs": 6_263, "kept_text_mb": 50.75, "train": 6_137, "val": 63, "test": 63},
    "wiki_ur": {"extract_records": 2_729_232, "extract_docs": 302_658, "filter_docs": 302_645, "boilerplate_docs": 302_499,
                "dedup_docs": 302_494, "dedup_in_source": 5, "dedup_other_source": 0, "dedup_mb": 513.78,
                "rate": 1.0, "kept_docs": 302_494, "kept_text_mb": 513.78, "train": 296_444, "val": 3_025, "test": 3_025},
    "ufal_umc": {"extract_records": 5_464_575, "extract_docs": 5_464_575, "filter_docs": 5_364_289,
                 "boilerplate_docs": 5_360_928, "dedup_docs": 5_332_369, "dedup_in_source": 28_559, "dedup_other_source": 0,
                 "dedup_mb": 702.21, "rate": 0.0910, "kept_docs": 484_805, "kept_text_mb": 63.86,
                 "train": 475_109, "val": 4_848, "test": 4_848},
    "fineweb2_urd": {"extract_records": 1_547_542, "extract_docs": 1_547_542, "filter_docs": 1_547_541,
                     "boilerplate_docs": 1_544_368, "dedup_docs": 1_525_415, "dedup_in_source": 18_848,
                     "dedup_other_source": 105, "dedup_mb": 5_893.90, "rate": 0.0986, "kept_docs": 150_664,
                     "kept_text_mb": 582.97, "train": 147_650, "val": 1_507, "test": 1_507},
}
A1_MISSING = {"own_scrape": {"kept_docs": 16_950, "train": 16_610, "val": 170, "test": 170, "share_of_bytes": 0.059,
                             "why": "our own crawl of VOA Urdu and Hum Sub (A1); the pages as crawled then are not public data"},
              "urdu_news_1m": {"kept_docs": 0, "share_of_bytes": 0.0,
                               "why": "rate 0 in A1's budget, but in its exact dedup; Mendeley now answers scripted "
                                      "downloads with a Cloudflare challenge (HTTP 403)"}}
SPLITS = ("train", "val", "test")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rebuilt_counts(src: Path) -> dict[str, dict[str, Any]]:
    """The same quantities as A1_PUBLISHED, read from the rebuild's stats, budget and manifest."""
    stats = src / "data" / "stats"
    ex, lf, bp, dd = (load(stats / f"{n}.json") for n in ("extract", "langfilter", "boilerplate", "dedup"))
    final = src / "data" / "final"
    budget = load(final / "budget.json") if (final / "budget.json").exists() else {"sources": {}}
    manifest = load(final / "manifest.json") if (final / "manifest.json").exists() else {"sources": {}}
    out: dict[str, dict[str, Any]] = {}
    for s in A1_PUBLISHED:
        if s not in ex:
            continue
        b, m = budget["sources"].get(s, {}), manifest["sources"].get(s, {})
        out[s] = {
            "extract_records": ex[s].get("records_read"), "extract_docs": ex[s].get("docs_written"),
            "filter_docs": lf.get(s, {}).get("docs_out"), "boilerplate_docs": bp.get(s, {}).get("docs_out"),
            "dedup_docs": dd.get(s, {}).get("docs_out"),
            "dedup_in_source": dd.get(s, {}).get("drop_docs_duplicate_in_source", 0),
            "dedup_other_source": dd.get(s, {}).get("drop_docs_duplicate_other_source", 0),
            "dedup_mb": round(dd[s]["bytes_out"] / 1e6, 2) if s in dd else None,
            "rate": b.get("rate"), "kept_docs": b.get("docs"),
            "kept_text_mb": round(b["text_bytes"] / 1e6, 2) if "text_bytes" in b else None,
            **{sp: m.get(sp) for sp in SPLITS},
        }
    return out


def compare(rebuilt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per source: every quantity with A1's value and whether it matches, and whether the split is A1's."""
    sources: dict[str, Any] = {}
    for s, want in A1_PUBLISHED.items():
        got = rebuilt.get(s, {})
        rows = {k: {"a1": v, "rebuild": got.get(k), "match": got.get(k) is not None and (
            abs(got[k] - v) < 0.0051 if isinstance(v, float) else got[k] == v)} for k, v in want.items()}
        same_set = rows["kept_docs"]["match"] and rows["rate"]["match"]
        sources[s] = {"stages": rows, "mismatches": [k for k, r in rows.items() if not r["match"]],
                      "split_is_a1": same_set and all(rows[sp]["match"] for sp in SPLITS)}
    return {"sources": sources, "exact_sources": [s for s, r in sources.items() if r["split_is_a1"]],
            "differing_sources": [s for s, r in sources.items() if not r["split_is_a1"]]}


def link(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a1-src", type=Path, default=ROOT / "data" / "a1_src" / "urdu-bpe", help="the A1 repo with the rebuild")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "a1")
    p.add_argument("--summary", type=Path, default=ROOT / "results" / "a1_rebuild.json")
    p.add_argument("--check-only", action="store_true", help="print the comparison; write nothing")
    args = p.parse_args()
    result = compare(rebuilt_counts(args.a1_src))
    for s, r in result["sources"].items():
        print(f"{s:<13} split {'= A1' if r['split_is_a1'] else '!= A1'}"
              + (f"; differs: {', '.join(f'{k} {r['stages'][k]['rebuild']} (A1 {r['stages'][k]['a1']})' for k in r['mismatches'])}"
                 if r["mismatches"] else "; every stage matches"))
    if args.check_only:
        return 0
    final = args.a1_src / "data" / "final"
    manifest = load(final / "manifest.json")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        for ext in ("txt", "ids"):
            link(final / f"{sp}.{ext}", args.out_dir / f"{sp}.{ext}")
    for name in ("manifest.json", "budget.json"):
        shutil.copyfile(final / name, args.out_dir / name)
    record = {
        "what": "data/a1 is a rebuild of the A1 corpus from its public sources with A1's code; see prep/a1_rebuild.py",
        "a1_repo": "https://github.com/syed-ahad13/LLM (urdu-bpe/)", "a1_commit": A1_COMMIT,
        "missing_sources": A1_MISSING, **result,
        "splits": {sp: {k: manifest["splits"][sp][k] for k in ("docs", "bytes", "sha256")} for sp in SPLITS},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "command": " ".join(sys.argv),
    }
    text = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    (args.out_dir / "REBUILD.json").write_text(text, encoding="utf-8")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(text, encoding="utf-8")
    print(f"linked the rebuild into {args.out_dir}/; wrote REBUILD.json and {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
