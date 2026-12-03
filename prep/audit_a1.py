"""Step 1: check the Assignment 1 corpus before it becomes CPT data.

    python prep/audit_a1.py                         # data/a1 -> data/stats/a1_audit.json + results/a1_audit.json
    python prep/audit_a1.py --limit 2000 --sample-mb 1   # quick look

One streaming pass over each split (train, val, test):

1. Integrity. Each file's sha256, size and document count against A1's manifest.json and
   SHA256SUMS. A mismatch makes the script exit 1 (not with --limit, which reads only part).
2. What the brief asks the CPT corpus to be free of, per document: HTML tags and entities, wiki
   markup, invalid UTF-8, U+FFFD, control/format/private-use/unassigned characters; also URLs,
   e-mail addresses (personal data), chat special-token strings such as <|im_start|> (a tokenizer
   would read them as control tokens), text that normalize() would still change, mostly-Latin
   documents, and empty documents. Each check reports documents hit, occurrences, and a few
   examples with context.
3. Exact duplicates within each split and across splits. A val or test document that is also in
   train would make the held-out perplexity optimistic.
4. The Qwen tokenizer on a deterministic sample of train (documents chosen by hash): bytes,
   characters and words per token, the share of tokens that are pieces of a character, and the
   estimated Qwen token count of each split. These numbers size the CPT token budget.

The full report, examples included, goes to data/stats/ (gitignored: examples quote corpus text).
The summary without examples goes to results/ and is what the report cites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402
from prep.a1_corpus import SPLITS, DocReader, load_manifest, read_sha256sums, sha256_file  # noqa: E402
from prep.tokstats import describe_tokenizer, token_stats  # noqa: E402

log = logging.getLogger("audit_a1")

ZWNJ = chr(0x200C)


def _suspicious_class() -> re.Pattern[str]:
    """Code points that should not be in clean text: Cc except LF, Cf except ZWNJ, Co, Cn, Cs, noncharacters."""
    runs: list[tuple[int, int]] = []
    for cp in range(0x110000):
        ch = chr(cp)
        cat = unicodedata.category(ch)
        bad = ((cat == "Cc" and ch != "\n") or (cat == "Cf" and ch != ZWNJ) or cat in ("Co", "Cn", "Cs")
               or 0xFDD0 <= cp <= 0xFDEF or (cp & 0xFFFE) == 0xFFFE)
        if bad:
            if runs and runs[-1][1] == cp - 1:
                runs[-1] = (runs[-1][0], cp)
            else:
                runs.append((cp, cp))
    parts = (re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in runs)
    return re.compile("[" + "".join(parts) + "]")


# name -> (pattern, what it finds). Patterns are stdlib `re`, which scans plain text fast.
CHECKS: dict[str, tuple[re.Pattern[str], str]] = {
    "html_tag": (re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>\n]{0,200})?\s*/?>"), "HTML/XML tag"),
    "html_entity": (re.compile(r"&(?:[A-Za-z][A-Za-z0-9]{1,9}|#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6});"),
                    "HTML entity such as &amp; or &#1606;"),
    "wiki_markup": (re.compile(r"\[\[|\]\]|\{\{|\}\}|'''|^=+[^=\n]+=+$", re.M), "wiki markup: [[ ]] {{ }} ''' == heading =="),
    "url": (re.compile(r"https?://|\bwww\.[A-Za-z0-9-]+\.", re.I), "URL"),
    "email": (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), "e-mail address"),
    "special_token": (re.compile(r"<\|[^<>|\n]{1,40}\|>"), "chat special-token string such as <|im_start|>"),
    "replacement_char": (re.compile(chr(0xFFFD)), "U+FFFD replacement character (a bad decode upstream)"),
    "suspicious_char": (_suspicious_class(), "control, format (not ZWNJ), private-use, unassigned or noncharacter"),
}
DOC_FLAGS = {
    "invalid_utf8": "bytes that are not valid UTF-8",
    "empty": "empty document",
    "not_normalized": "normalize() would still change the text",
    "mostly_latin": "more Latin letters than Arabic-block characters",
}

# Arabic block U+0600-U+06FF and Arabic Supplement U+0750-U+077F have UTF-8 lead bytes D8-DB and DD.
ARABIC_LEAD = bytes([0xD8, 0xD9, 0xDA, 0xDB, 0xDD])
ASCII_LETTERS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _context(text: str, start: int, end: int, width: int = 60) -> str:
    return text[max(0, start - width):end + width].replace("\n", " / ")


class SplitAudit:
    def __init__(self, split: str, n_examples: int) -> None:
        self.split = split
        self.n_examples = n_examples
        self.docs = self.bytes = self.chars = self.words = self.arabic = self.latin = 0
        self.hits: dict[str, dict[str, Any]] = {
            name: {"docs": 0, "occurrences": 0, "examples": []} for name in (*CHECKS, *DOC_FLAGS)}
        self.char_categories: Counter[str] = Counter()
        self.hashes: set[bytes] = set()
        self.duplicates = 0

    def _hit(self, name: str, index: int, occurrences: int = 1, example: dict[str, Any] | None = None) -> None:
        h = self.hits[name]
        h["docs"] += 1
        h["occurrences"] += occurrences
        if example is not None and len(h["examples"]) < self.n_examples:
            h["examples"].append({"doc": index, **example})

    def add(self, index: int, data: bytes) -> str | None:
        """Audit one document; returns its text, or None if it is not valid UTF-8."""
        self.docs += 1
        self.bytes += len(data)
        digest = hashlib.blake2b(data, digest_size=16).digest()
        if digest in self.hashes:
            self.duplicates += 1
        else:
            self.hashes.add(digest)
        if not data:
            self._hit("empty", index, example={})
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as e:
            self._hit("invalid_utf8", index, example={"byte_offset": e.start, "bytes": data[e.start:e.start + 8].hex()})
            return None
        self.chars += len(text)
        self.words += len(text.split())
        arabic = len(data) - len(data.translate(None, ARABIC_LEAD))
        latin = len(data) - len(data.translate(None, ASCII_LETTERS))
        self.arabic += arabic
        self.latin += latin
        if latin > arabic:
            self._hit("mostly_latin", index, example={"latin": latin, "arabic": arabic, "context": text[:120]})
        for name, (pattern, _) in CHECKS.items():
            m = pattern.search(text)
            if m is None:
                continue
            found = list(pattern.finditer(text))
            if name == "suspicious_char":
                self.char_categories.update(f"U+{ord(x.group()):04X} {unicodedata.category(x.group())}" for x in found)
            self._hit(name, index, len(found), {"match": m.group()[:80], "context": _context(text, m.start(), m.end())})
        normalized = normalize(text)
        if normalized != text:
            at = next((i for i, (a, b) in enumerate(zip(text, normalized)) if a != b), min(len(text), len(normalized)))
            self._hit("not_normalized", index, example={"char_offset": at, "context": _context(text, at, at + 1)})
        return text

    def summary(self, with_examples: bool) -> dict[str, Any]:
        hits = {name: (h if with_examples else {k: v for k, v in h.items() if k != "examples"})
                for name, h in self.hits.items()}
        return {"docs": self.docs, "bytes": self.bytes, "chars": self.chars, "words": self.words,
                "latin_letter_share": round(self.latin / max(1, self.latin + self.arabic), 5),
                "exact_duplicate_docs": self.duplicates, "checks": hits,
                "suspicious_char_codes": dict(self.char_categories.most_common(30))}


def _hash_sample_rate(total_bytes: int, sample_bytes: int) -> int:
    return max(1, round(total_bytes / max(1, sample_bytes)))


def integrity(split: str, reader: DocReader, n_docs: int, manifest: dict[str, Any] | None,
              sums: dict[str, str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"sha256": reader.sha256, "bytes": reader.bytes, "docs": n_docs,
                           "trailing_bytes_after_last_eot": len(reader.trailing or b"")}
    problems: list[str] = []
    if out["trailing_bytes_after_last_eot"]:
        problems.append("text after the last <|endoftext|>")
    if manifest is not None:
        m = manifest.get("splits", {}).get(split)
        if m is None:
            problems.append("split missing from manifest.json")
        else:
            for key in ("sha256", "bytes", "docs"):
                if m.get(key) != out[key]:
                    problems.append(f"manifest {key}: expected {m.get(key)}, found {out[key]}")
    if sums is not None:
        name = f"{split}.txt"
        if name not in sums:
            problems.append(f"{name} missing from SHA256SUMS")
        elif sums[name] != reader.sha256:
            problems.append("SHA256SUMS mismatch")
    out["checked_against"] = [k for k, v in (("manifest.json", manifest), ("SHA256SUMS", sums)) if v is not None]
    out["problems"] = problems
    out["ok"] = not problems
    return out


def audit(corpus_dir: Path, splits: tuple[str, ...] = SPLITS, limit: int | None = None, sample_mb: float = 10.0,
          tokenizer: Any = None, n_examples: int = 5, log_every: int = 100_000) -> dict[str, Any]:
    corpus_dir = Path(corpus_dir)
    manifest = load_manifest(corpus_dir)
    sums = read_sha256sums(corpus_dir)
    report: dict[str, Any] = {"corpus_dir": str(corpus_dir), "limit": limit, "splits": {}, "integrity": {},
                              "cross_split_duplicates": {}}
    if sums is not None and manifest is not None and "manifest.json" in sums:
        report["manifest_sha256_ok"] = sha256_file(corpus_dir / "manifest.json") == sums["manifest.json"]

    audits: dict[str, SplitAudit] = {}
    sample: list[str] = []
    sample_chars = 0
    train_rate = 1
    for split in splits:
        path = corpus_dir / f"{split}.txt"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        a = SplitAudit(split, n_examples)
        rate = _hash_sample_rate(path.stat().st_size, int(sample_mb * 1e6)) if limit is None else 1
        if split == "train":
            train_rate = rate
        reader = DocReader(path)
        start = time.perf_counter()
        for i, data in enumerate(reader):
            if limit is not None and i >= limit:
                break
            text = a.add(i, data)
            if (split == "train" and tokenizer is not None and text
                    and int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little") % rate == 0
                    and (limit is None or sample_chars < sample_mb * 1e6)):
                sample.append(text)
                sample_chars += len(text)
            if log_every and (i + 1) % log_every == 0:
                log.info("%s: %d docs, %.0f MB, %.0f s", split, i + 1, a.bytes / 1e6, time.perf_counter() - start)
        audits[split] = a
        report["splits"][split] = a.summary(with_examples=True)
        report["splits"][split]["seconds"] = round(time.perf_counter() - start, 1)
        if limit is None:
            report["integrity"][split] = integrity(split, reader, a.docs, manifest, sums)
        log.info("%s done: %d docs, %.1f MB in %.0f s", split, a.docs, a.bytes / 1e6, time.perf_counter() - start)

    names = list(audits)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            report["cross_split_duplicates"][f"{x}&{y}"] = len(audits[x].hashes & audits[y].hashes)

    if tokenizer is not None and sample:
        stats = token_stats(sample, tokenizer)
        sampled_bytes = stats["bytes"]
        report["qwen_tokenizer"] = {
            "tokenizer": describe_tokenizer(tokenizer),
            "sample": {"split": "train", "rule": "documents with blake2b-64(doc) % rate == 0", "rate": train_rate},
            "urdu": stats,
            "estimated_tokens": {s: round(report["splits"][s]["bytes"] / stats["bytes_per_token"])
                                 for s in report["splits"]} if sampled_bytes else {},
        }
    report["ok"] = all(v["ok"] for v in report["integrity"].values()) and report.get("manifest_sha256_ok", True)
    return report


def strip_examples(report: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(report))
    for s in out["splits"].values():
        for h in s["checks"].values():
            h.pop("examples", None)
    return out


def print_summary(report: dict[str, Any]) -> None:
    splits = report["splits"]
    names = list(splits)
    print(f"\n{'check':<20}" + "".join(f"{s:>22}" for s in names))
    print(f"{'documents':<20}" + "".join(f"{splits[s]['docs']:>22,}" for s in names))
    print(f"{'MB':<20}" + "".join(f"{splits[s]['bytes'] / 1e6:>22,.2f}" for s in names))
    print(f"{'exact dup docs':<20}" + "".join(f"{splits[s]['exact_duplicate_docs']:>22,}" for s in names))
    for check in splits[names[0]]["checks"]:
        cells = "".join(f"{splits[s]['checks'][check]['docs']:>12,} docs {splits[s]['checks'][check]['occurrences']:>5,}x"
                        for s in names)
        print(f"{check:<20}{cells}")
    print(f"{'Latin letter share':<20}" + "".join(f"{splits[s]['latin_letter_share']:>22.4f}" for s in names))
    for pair, n in report["cross_split_duplicates"].items():
        print(f"cross-split duplicates {pair}: {n:,}")
    for split, r in report["integrity"].items():
        print(f"integrity {split}: {'OK' if r['ok'] else 'FAILED: ' + '; '.join(r['problems'])} "
              f"(checked against {', '.join(r['checked_against']) or 'nothing'})")
    if "qwen_tokenizer" in report:
        q = report["qwen_tokenizer"]
        u = q["urdu"]
        print(f"\nQwen tokenizer ({q['tokenizer']['name']}, {q['tokenizer']['vocab_size']:,} tokens) on "
              f"{u['docs']:,} train docs, {u['bytes'] / 1e6:.2f} MB:")
        print(f"  {u['bytes_per_token']} bytes/token, {u['chars_per_token']} chars/token, {u['tokens_per_word']} tokens/word, "
              f"{u['partial_char_token_share']:.1%} of tokens are pieces of a character")
        print(f"  doc tokens: median {u['doc_tokens']['median']:,}, p90 {u['doc_tokens']['p90']:,}; "
              f"{u['share_docs_over_1024_tokens']:.1%} of docs over 1,024 tokens")
        for s, n in q["estimated_tokens"].items():
            print(f"  estimated Qwen tokens in {s}: {n / 1e6:,.1f}M")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=ROOT / "data" / "a1", help="folder with the A1 split files")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--limit", type=int, help="read only the first N documents of each split (skips integrity checks)")
    p.add_argument("--sample-mb", type=float, default=10.0, help="size of the train sample for the tokenizer stats")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--no-tokenizer", action="store_true", help="skip the tokenizer stats")
    p.add_argument("--examples", type=int, default=5, help="examples kept per check")
    p.add_argument("--out-full", type=Path, help="default data/stats/a1_audit.json (a1_audit_limit.json with --limit)")
    p.add_argument("--out-summary", type=Path,
                   help="default results/a1_audit.json; with --limit none, so a partial run never replaces it")
    args = p.parse_args()
    if args.out_full is None:
        args.out_full = ROOT / "data" / "stats" / ("a1_audit.json" if args.limit is None else "a1_audit_limit.json")
    if args.out_summary is None and args.limit is None:
        args.out_summary = ROOT / "results" / "a1_audit.json"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    tokenizer = None
    if not args.no_tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    report = audit(args.dir, tuple(args.splits), args.limit, args.sample_mb, tokenizer, args.examples)
    report["command"] = " ".join(sys.argv)
    report["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    outputs = [(args.out_full, report)]
    if args.out_summary is not None:
        outputs.append((args.out_summary, strip_examples(report)))
    for path, data in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary(report)
    print("\nwrote " + " and ".join(str(path) for path, _ in outputs))
    if args.limit is None and not report["ok"]:
        print("INTEGRITY CHECK FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
