"""Step 8: the bilingual eval prompts, eval/prompts.jsonl.

    python eval/build_prompts.py                   # eval/prompts.jsonl, results/eval_prompts.json, data/eval/review.md
    python eval/build_prompts.py --per-cell 2 --out /tmp/p.jsonl --summary /tmp/s.json --review /tmp/r.md   # smoke test

Three tasks x two languages x --per-cell items (default 12: 72 prompts). An item's `lang` is the
language of its instruction and the language the reply must be in.
- qa: eval/qa_items.jsonl, written by hand, the same questions in Urdu and English (parallel pairs),
  with hand-written references. The prompt is the question alone.
- summarization: XL-Sum test split (BBC news; Urdu and English), the article with a fixed instruction;
  the reference is XL-Sum's professional summary. Articles of --min-tokens to --max-tokens Qwen tokens.
- translation: WMT24++ en-ur_PK (human post-edited references). Urdu items translate English into
  Urdu with an Urdu instruction; English items translate Urdu into English with an English
  instruction. News and literary domains only (social posts are mostly handles and slang; speech
  segments are noisy video transcripts, some with untranslated English in the reference), no
  segment flagged as a bad source, no canary, --min-words to --max-words English words, at most
  --per-doc segments per document (these domains have only 21 usable documents), and no segment in
  both directions.
Dataset items are taken in a fixed hash order, so a rebuild selects the same ones. An item rejected
in review goes into eval/excluded.json (id -> reason) and the next candidate takes its place.

Every item:
    {"id", "task", "lang", "instruction", "input", "prompt", "reference", "source"}
`prompt` is what the model gets as the user turn: the instruction and the input separated by a blank
line (QA: the question). The SFT data is decontaminated against `input` and `reference` only, so a
generic instruction never removes SFT examples (prep/build_sft_data.py). Urdu text goes through
normalize(), as everywhere else.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tarfile
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402
from prep.a1_corpus import sha256_file  # noqa: E402
from prep.english_replay import hash_unit  # noqa: E402

log = logging.getLogger("build_prompts")

EVAL_DIR = Path(__file__).resolve().parent
TASKS = ("qa", "summarization", "translation")
LANGS = ("ur", "en")
XLSUM = {"repo": "csebuetnlp/xlsum", "license": "CC-BY-NC-SA-4.0",
         "ur": {"file": "data/urdu_XLSum_v2.0.tar.bz2", "revision": "30fece425f9a3866e04321773ca7a80056d55ca6"},
         "en": {"file": "english/test/0000.parquet", "revision": "ab04842511fc357feae53281fd104aa3c36dff07",
                "note": "the Hub's parquet conversion (refs/convert/parquet) of the same test split"}}
WMT = {"repo": "google/wmt24pp", "license": "Apache-2.0", "file": "en-ur_PK.jsonl",
       "revision": "fd7405c06494bc66a57b25f55d217a72f96e60dc", "domains": ("news", "literary")}


def load_instructions(path: Path = EVAL_DIR / "instructions.json") -> dict[str, dict[str, str]]:
    data = json.loads(path.read_text(encoding="ascii"))
    return {task: {lang: v["text"] for lang, v in data[task].items()} for task in ("summarization", "translation")}


def clean(text: str, lang: str) -> str:
    return normalize(text) if lang == "ur" else " ".join(text.split())


def make_item(item_id: str, task: str, lang: str, instruction: str, text: str, reference: str, source: dict[str, Any]) -> dict[str, Any]:
    """`lang` is the reply's language; a translation's input is in the other language."""
    input_lang = lang if task != "translation" else ("en" if lang == "ur" else "ur")
    text = clean(text, input_lang)
    prompt = f"{instruction}\n\n{text}" if instruction else text
    return {"id": item_id, "task": task, "lang": lang, "instruction": instruction, "input": text,
            "prompt": prompt, "reference": clean(reference, lang), "source": source}


# QA

def qa_items(path: Path = EVAL_DIR / "qa_items.jsonl") -> list[dict[str, Any]]:
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for lang in LANGS:
                q = row[lang]
                items.append({"id": f"qa-{lang}-{row['pair']:02d}", "task": "qa", "lang": lang, "instruction": "",
                              "input": clean(q["question"], lang), "prompt": clean(q["question"], lang),
                              "reference": clean(q["reference"], lang),
                              "source": {"dataset": "hand-written", "pair": row["pair"], "kind": row["kind"]}})
    return items


# Summarization

def xlsum_rows(path: Path, lang: str) -> Iterator[dict[str, Any]]:
    """XL-Sum test rows: from the Urdu archive, or from the English parquet file."""
    if lang == "ur":
        with tarfile.open(path, "r:bz2") as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("urdu_test.jsonl"))
            f = tar.extractfile(member)
            assert f is not None
            for line in f:
                yield json.loads(line)
    else:
        yield from pq.read_table(path, columns=["id", "url", "title", "summary", "text"]).to_pylist()


def pick_summaries(rows: Iterable[dict[str, Any]], lang: str, n: int, n_tokens, min_tokens: int, max_tokens: int,
                   instruction: str, excluded: dict[str, str], revision: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: hash_unit(f"xlsum-{lang}:{r['id']}")):
        if len(out) == n:
            break
        item_id = f"sum-{lang}-{row['id']}"
        if item_id in excluded or not row["summary"].strip():
            continue
        if not min_tokens <= n_tokens(clean(row["text"], lang)) <= max_tokens:
            continue
        out.append(make_item(item_id, "summarization", lang, instruction, row["text"], row["summary"],
                             {"dataset": XLSUM["repo"], "revision": revision, "split": "test", "id": row["id"], "url": row["url"]}))
    return out


# Translation

def wmt_candidates(rows: Iterable[dict[str, Any]], min_words: int, max_words: int, per_doc: int = 2) -> list[dict[str, Any]]:
    """Usable WMT24++ segments, at most per_doc per document (the lowest hashes), in hash order."""
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["domain"] not in WMT["domains"] or r["is_bad_source"] or r["document_id"] == "canary":
            continue
        if not min_words <= len(r["source"].split()) <= max_words or not r["target"].strip():
            continue
        by_doc.setdefault(r["document_id"], []).append({**r, "_key": hash_unit(f"wmt:{r['document_id']}:{r['segment_id']}")})
    kept = [seg for segs in by_doc.values() for seg in sorted(segs, key=lambda x: x["_key"])[:per_doc]]
    return sorted(kept, key=lambda r: r["_key"])


def pick_translations(candidates: Sequence[dict[str, Any]], n: int, instructions: dict[str, str],
                      excluded: dict[str, str]) -> list[dict[str, Any]]:
    """Each segment's direction is fixed by its own hash; each direction takes its first n candidates.

    So excluding an item in review brings in the next candidate of the same direction and leaves
    every other item as it was.
    """
    out: dict[str, list[dict[str, Any]]] = {"ur": [], "en": []}
    for r in candidates:
        lang = "ur" if hash_unit(f"wmt-direction:{r['document_id']}:{r['segment_id']}") < 0.5 else "en"
        item_id = f"tr-{lang}-{r['document_id']}-{r['segment_id']}"
        if len(out[lang]) == n or item_id in excluded:
            continue
        src = {"dataset": WMT["repo"], "revision": WMT["revision"], "lp": r["lp"], "domain": r["domain"],
               "document_id": r["document_id"], "segment_id": r["segment_id"]}
        if lang == "ur":   # English in, Urdu out
            out[lang].append(make_item(item_id, "translation", "ur", instructions["ur"], r["source"], r["target"], src))
        else:              # Urdu in, English out
            out[lang].append(make_item(item_id, "translation", "en", instructions["en"], r["target"], r["source"], src))
    return out["ur"] + out["en"]


# Checks and outputs

def check(items: Sequence[dict[str, Any]], per_cell: int) -> list[str]:
    """Problems with an item list: counts per cell, ids, empty fields, Urdu text not normalized."""
    problems = []
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    for task in TASKS:
        for lang in LANGS:
            n = sum(i["task"] == task and i["lang"] == lang for i in items)
            if n != per_cell:
                problems.append(f"{task}/{lang}: {n} items, expected {per_cell}")
    for i in items:
        for k in ("input", "prompt", "reference"):
            if not i[k].strip():
                problems.append(f"{i['id']}: empty {k}")
        if i["lang"] == "ur" and normalize(i["reference"]) != i["reference"]:
            problems.append(f"{i['id']}: Urdu reference not normalized")
    return problems


def review_sheet(items: Sequence[dict[str, Any]]) -> str:
    """A Markdown sheet to read every item against its reference."""
    lines = ["# Eval prompts: review sheet", "",
             "Check each item: is the prompt clear, is the reference correct and complete? "
             "Record rejected items in eval/excluded.json (id -> reason) and rebuild; fix hand-written QA in eval/qa_items.jsonl.", ""]
    for i in items:
        lines += [f"## {i['id']} ({i['task']}, {i['lang']})", "", "**Prompt**", "", i["prompt"], "", "**Reference**", "", i["reference"], ""]
    return "\n".join(lines)


def summarize(items: Sequence[dict[str, Any]], n_tokens, excluded: dict[str, str]) -> dict[str, Any]:
    cells = {}
    for task in TASKS:
        for lang in LANGS:
            sel = [i for i in items if i["task"] == task and i["lang"] == lang]
            toks = sorted(n_tokens(i["prompt"]) for i in sel)
            cells[f"{task}/{lang}"] = {"items": len(sel), "prompt_tokens_p50": toks[len(toks) // 2] if toks else 0,
                                       "prompt_tokens_max": toks[-1] if toks else 0,
                                       "reference_chars_p50": sorted(len(i["reference"]) for i in sel)[len(sel) // 2] if sel else 0}
    return {"items": len(items), "cells": cells, "excluded": excluded}


def fetch_sources(cache_dir: Path | None) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    def get(repo: str, file: str, revision: str) -> Path:
        return Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision, cache_dir=cache_dir))

    return {"xlsum_ur": get(XLSUM["repo"], XLSUM["ur"]["file"], XLSUM["ur"]["revision"]),
            "xlsum_en": get(XLSUM["repo"], XLSUM["en"]["file"], XLSUM["en"]["revision"]),
            "wmt": get(WMT["repo"], WMT["file"], WMT["revision"])}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=EVAL_DIR / "prompts.jsonl")
    p.add_argument("--summary", type=Path, default=ROOT / "results" / "eval_prompts.json")
    p.add_argument("--review", type=Path, default=ROOT / "data" / "eval" / "review.md")
    p.add_argument("--excluded", type=Path, default=EVAL_DIR / "excluded.json")
    p.add_argument("--per-cell", type=int, default=12, help="items per task and language")
    p.add_argument("--min-tokens", type=int, default=150, help="summarization: shortest article, Qwen tokens")
    p.add_argument("--max-tokens", type=int, default=600, help="summarization: longest article, Qwen tokens")
    p.add_argument("--min-words", type=int, default=12, help="translation: shortest English segment, words")
    p.add_argument("--max-words", type=int, default=45)
    p.add_argument("--per-doc", type=int, default=2, help="translation: most segments from one document")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--tokenizer-revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    p.add_argument("--cache-dir", type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)

    def n_tokens(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    excluded = json.loads(args.excluded.read_text(encoding="utf-8")) if args.excluded.exists() else {}
    instructions = load_instructions()
    paths = fetch_sources(args.cache_dir)

    qa = [i for i in qa_items() if i["id"] not in excluded]
    pairs = sorted({i["source"]["pair"] for i in qa})[: args.per_cell]
    items = [i for i in qa if i["source"]["pair"] in pairs]
    for lang in LANGS:
        rev = XLSUM[lang]["revision"]
        items += pick_summaries(xlsum_rows(paths[f"xlsum_{lang}"], lang), lang, args.per_cell, n_tokens,
                                args.min_tokens, args.max_tokens, instructions["summarization"][lang], excluded, rev)
    with open(paths["wmt"], encoding="utf-8") as fh:
        wmt = [json.loads(line) for line in fh]
    items += pick_translations(wmt_candidates(wmt, args.min_words, args.max_words, args.per_doc), args.per_cell, instructions["translation"], excluded)

    problems = check(items, args.per_cell)
    if problems:
        raise SystemExit("eval prompts failed their checks:\n  " + "\n  ".join(problems))
    order = {(t, l): k for k, (t, l) in enumerate((t, l) for t in TASKS for l in LANGS)}
    items.sort(key=lambda i: (order[(i["task"], i["lang"])], i["id"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i in items:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")
    args.review.parent.mkdir(parents=True, exist_ok=True)
    args.review.write_text(review_sheet(items), encoding="utf-8")
    meta = {"step": 8, **summarize(items, n_tokens, excluded),
            "sources": {"qa": "eval/qa_items.jsonl (hand-written)", "xlsum": XLSUM, "wmt24pp": WMT},
            "filters": {k: getattr(args, k) for k in ("per_cell", "min_tokens", "max_tokens", "min_words", "max_words", "per_doc")},
            "file": {"path": str(args.out.relative_to(ROOT)) if args.out.is_relative_to(ROOT) else str(args.out),
                     "sha256": sha256_file(args.out)},
            "command": " ".join(sys.argv), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n{len(items)} prompts")
    for cell, c in meta["cells"].items():
        print(f"  {cell:<18} {c['items']:>3} items, prompt tokens p50 {c['prompt_tokens_p50']:>4} max {c['prompt_tokens_max']:>4}")
    print(f"wrote {args.out}, {args.summary}; review sheet {args.review}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
