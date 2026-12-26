"""Tests for prep/a1_rebuild.py on a fake A1 rebuild (stats, budget and manifest files only)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from prep.a1_rebuild import A1_PUBLISHED, compare, rebuilt_counts

ROOT = Path(__file__).resolve().parents[1]


def fake_rebuild(tmp_path: Path, extra_fineweb: int = 0) -> Path:
    """A rebuild whose counts are A1's; FineWeb keeps `extra_fineweb` more documents (copies of a missing source)."""
    src = tmp_path / "urdu-bpe"
    stats, final = src / "data" / "stats", src / "data" / "final"
    stats.mkdir(parents=True)
    final.mkdir(parents=True)
    ex, lf, bp, dd, budget, manifest = {}, {}, {}, {}, {}, {}
    for s, a in A1_PUBLISHED.items():
        extra = extra_fineweb if s == "fineweb2_urd" else 0
        ex[s] = {"records_read": a["extract_records"], "docs_written": a["extract_docs"]}
        lf[s] = {"docs_out": a["filter_docs"]}
        bp[s] = {"docs_out": a["boilerplate_docs"]}
        dd[s] = {"docs_out": a["dedup_docs"] + extra, "bytes_out": int(a["dedup_mb"] * 1e6),
                 "drop_docs_duplicate_in_source": a["dedup_in_source"],
                 "drop_docs_duplicate_other_source": a["dedup_other_source"] - extra}
        kept = a["kept_docs"] + extra
        budget[s] = {"rate": a["rate"], "docs": kept, "text_bytes": int(a["kept_text_mb"] * 1e6)}
        val = test = max(1, round(kept / 100))
        manifest[s] = {"available_docs": a["dedup_docs"] + extra, "docs": kept, "train": kept - val - test, "val": val, "test": test}
    for name, d in (("extract", ex), ("langfilter", lf), ("boilerplate", bp), ("dedup", dd)):
        (stats / f"{name}.json").write_text(json.dumps(d))
    (final / "budget.json").write_text(json.dumps({"sources": budget}))
    splits = {sp: {"docs": 1, "bytes": 5, "sha256": "0" * 64} for sp in ("train", "val", "test")}
    (final / "manifest.json").write_text(json.dumps({"sources": manifest, "splits": splits}))
    for sp in ("train", "val", "test"):
        (final / f"{sp}.txt").write_text(sp)
        (final / f"{sp}.ids").write_text(sp + "-id\n")
    return src


def test_an_exact_rebuild_matches_every_source(tmp_path: Path) -> None:
    r = compare(rebuilt_counts(fake_rebuild(tmp_path)))
    assert r["exact_sources"] == list(A1_PUBLISHED) and r["differing_sources"] == []
    assert all(not s["mismatches"] for s in r["sources"].values())


def test_extra_documents_change_only_that_source(tmp_path: Path) -> None:
    r = compare(rebuilt_counts(fake_rebuild(tmp_path, extra_fineweb=2)))
    assert r["exact_sources"] == ["makhzan", "wiki_ur", "ufal_umc"] and r["differing_sources"] == ["fineweb2_urd"]
    fw = r["sources"]["fineweb2_urd"]
    assert {"dedup_docs", "dedup_other_source", "kept_docs"} <= set(fw["mismatches"])
    assert fw["stages"]["kept_docs"] == {"a1": 150_664, "rebuild": 150_666, "match": False}
    assert fw["stages"]["dedup_mb"]["match"]            # MB compared to two decimals


def test_cli_links_the_files_and_writes_the_record(tmp_path: Path) -> None:
    src = fake_rebuild(tmp_path)
    out, summary = tmp_path / "a1", tmp_path / "a1_rebuild.json"
    subprocess.run([sys.executable, str(ROOT / "prep" / "a1_rebuild.py"), "--a1-src", str(src), "--out-dir", str(out),
                    "--summary", str(summary)], check=True, capture_output=True)
    assert (out / "val.txt").read_text() == "val" and (out / "test.ids").read_text() == "test-id\n"
    assert (out / "train.txt").stat().st_ino == (src / "data" / "final" / "train.txt").stat().st_ino   # a hard link
    rec = json.loads((out / "REBUILD.json").read_text())
    assert rec == json.loads(summary.read_text())
    assert rec["exact_sources"] == list(A1_PUBLISHED) and set(rec["missing_sources"]) == {"own_scrape", "urdu_news_1m"}
    assert (out / "manifest.json").exists() and (out / "budget.json").exists()
