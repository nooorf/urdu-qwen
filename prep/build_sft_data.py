"""Step 6: the bilingual SFT data, data/sft/{train,val}.jsonl.

    python prep/build_sft_data.py            # final build: needs eval/prompts.jsonl, data/a1 and data/english
    python prep/build_sft_data.py --out-dir /tmp/sft --limit 3000 --allow-no-eval --allow-missing-heldout   # smoke test

About half Urdu, half English, from the open sources in prep/sft_sources.py, each pinned to a
revision. For each source, records are taken in a fixed hash order until its quota is filled, and a
record is kept only if it passes, in this order (rejections are counted by reason):
1. the source's own rule (magpie: quality good or excellent);
2. shape: user and assistant turns alternate, starting with user and ending with assistant, none empty;
3. no U+FFFD, no control character, no chat special-token string such as <|im_start|>;
4. no AI-assistant boilerplate in a reply ("as an AI language model", OpenAI, ChatGPT, GPT-4, ...);
5. language: every reply is in the language its prompt asks for. That is the prompt's own language,
   except for translation, where it is the target language (named in the prompt, or else the
   language opposite to the quoted source text). A reply counts as Urdu if at least --urdu-min of its
   letters are Arabic-script, and as English if at most --english-max are;
6. not a duplicate of a kept example (same user turns, compared as words);
7. no overlap with the eval prompts' inputs and references (any shared word 13-gram, or a short
   eval question word for word);
8. no overlap with held-out text (A1 val/test, FineWeb val/test; shared word 13-grams);
9. at most --max-tokens tokens in Qwen's chat template (default system prompt included). Nothing
   is truncated, so no reply is cut off.
Urdu-half text goes through normalize() paragraph by paragraph: the CPT corpus's character forms,
with the blank lines between paragraphs kept (normalize() alone drops empty lines).

Each kept example goes to val with probability --val-share (hash of its id), else to train. train
is written in hash order, so the two languages are interleaved. Every output line is
    {"id", "source", "lang", "task", "messages", "tokens"}
meta.json records the sources (repo, revision, licence), every count and the decontamination.
A build is "final" only if both decontaminations ran; only a final build with the default
quotas writes results/sft_data.json and docs/sft_data_card.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import regex

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402
from prep.a1_corpus import DocReader, sha256_file  # noqa: E402
from prep.decontam import NgramIndex, words  # noqa: E402
from prep.english_replay import REPLACEMENT, SPECIAL_TOKEN, hash_unit  # noqa: E402
from prep.sft_sources import BY_NAME, SOURCES, Record, Source, fetch, urdu_text  # noqa: E402

log = logging.getLogger("build_sft_data")

URDU_LETTER = regex.compile(r"[\p{Script=Arabic}&&\p{L}]", regex.V1)
LATIN_LETTER = regex.compile(r"[\p{Script=Latin}&&\p{L}]", regex.V1)
CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")
BOILERPLATE_EN = re.compile(r"(?i)\b(?:open ?ai|chat ?gpt|gpt-?3(?:\.5)?|gpt-?4|as an ai\b|ai language model"
                            r"|language model (?:trained|developed|created) by)")
EVAL_TEXT_KEYS = ("input", "reference")


@dataclass(frozen=True)
class Filters:
    urdu_min: float = 0.5
    english_max: float = 0.1
    max_tokens: int = 1024


# Text helpers

def normalize_paragraphs(text: str) -> str:
    """normalize() each paragraph, keeping one blank line between paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = (normalize(p) for p in re.split(r"\n[ \t]*\n", text))
    return "\n\n".join(p for p in paras if p)


def clean(messages: Sequence[dict[str, str]], group: str) -> list[dict[str, str]]:
    fix = normalize_paragraphs if group == "ur" else (lambda t: t.replace("\r\n", "\n").strip())
    return [{"role": m["role"], "content": fix(m["content"] or "")} for m in messages]


def urdu_share(text: str) -> float | None:
    """Arabic-script letters / (Arabic-script + Latin letters); None if the text has neither."""
    ur = len(URDU_LETTER.findall(text))
    lat = len(LATIN_LETTER.findall(text))
    return ur / (ur + lat) if ur + lat else None


def language_of(text: str) -> str | None:
    share = urdu_share(text)
    return None if share is None else ("ur" if share >= 0.5 else "en")


@lru_cache(maxsize=1)
def _target_patterns() -> dict[str, list[re.Pattern[str]]]:
    t = urdu_text()
    tarjuma, mein = (w["text"] for w in t["translation_words"])
    out: dict[str, list[re.Pattern[str]]] = {}
    for lang, english_name in (("en", "english"), ("ur", "urdu")):
        names = "|".join(re.escape(n["text"]) for n in t["language_names"][lang])
        out[lang] = [re.compile(rf"(?i)\b(?:into|to|in)\s+{english_name}\b"),
                     re.compile(rf"(?i)\b{english_name}\s+(?:translation|mein|me|main)\b"),
                     re.compile(rf"(?:{names})\s+(?:\S+\s+)?(?:{re.escape(tarjuma)}|{re.escape(mein)})")]
    return out


LSQ, RSQ, LDQ, RDQ = map(chr, (0x2018, 0x2019, 0x201C, 0x201D))  # curly quotes
QUOTED = re.compile(f"'([^']{{2,}})'|\"([^\"]{{2,}})\"|{LSQ}([^{RSQ}]{{2,}}){RSQ}|{LDQ}([^{RDQ}]{{2,}}){RDQ}")


def translation_target(prompt: str) -> str | None:
    """The language a translation prompt asks for: named in the prompt, else opposite to the quoted text."""
    hits = {lang for lang, pats in _target_patterns().items() if any(p.search(prompt) for p in pats)}
    if len(hits) == 1:
        return hits.pop()
    quoted = [next(g for g in m.groups() if g) for m in QUOTED.finditer(prompt)]
    if quoted:
        source = language_of(max(quoted, key=len))
        if source is not None:
            return "en" if source == "ur" else "ur"
    return None


def language_reason(messages: Sequence[dict[str, str]], task: str, f: Filters) -> str | None:
    for prev, msg in zip(messages, messages[1:]):
        if msg["role"] != "assistant":
            continue
        if task == "translation":
            want = translation_target(prev["content"])
            if want is None:
                return "translation_direction"
        else:
            want = language_of(prev["content"])
        share = urdu_share(msg["content"])
        if want is None or share is None:
            continue
        if (want == "ur" and share < f.urdu_min) or (want == "en" and share > f.english_max):
            return "wrong_language"
    return None


def boilerplate_patterns() -> list[re.Pattern[str]]:
    return [BOILERPLATE_EN] + [re.compile(re.escape(b["text"])) for b in urdu_text()["boilerplate_ur"]]


def reject_reason(rec: Record, f: Filters, boilerplate: Sequence[re.Pattern[str]]) -> str | None:
    """Why a cleaned record is not used (checks 1-5), or None."""
    if rec.get("drop"):
        return rec["drop"]
    msgs = rec["messages"]
    roles = [m["role"] for m in msgs]
    if len(msgs) < 2 or len(msgs) % 2 or roles != ["user", "assistant"] * (len(msgs) // 2):
        return "bad_structure"
    if any(not m["content"] for m in msgs):
        return "empty_turn"
    text = "\n".join(m["content"] for m in msgs)
    if REPLACEMENT in text:
        return "replacement_char"
    if CONTROL.search(text):
        return "control_char"
    if SPECIAL_TOKEN.search(text):
        return "special_token"
    if any(p.search(m["content"]) for m in msgs if m["role"] == "assistant" for p in boilerplate):
        return "ai_boilerplate"
    return language_reason(msgs, rec["task"], f)


def dedup_key(msgs: Sequence[dict[str, str]], msg_words: Sequence[list[str]]) -> bytes:
    """Same user turns, compared as words."""
    users = "\x1f".join(" ".join(ws) for m, ws in zip(msgs, msg_words) if m["role"] == "user")
    return hashlib.blake2b(users.encode("utf-8"), digest_size=16).digest()


# Decontamination indexes

def eval_texts(path: Path) -> Iterator[tuple[str, bool]]:
    """(text, is_input) for the input and reference of every item of eval/prompts.jsonl (Step 8).

    Not the instruction: a generic one ("Summarize the following article ...") shared with SFT
    examples is not contamination. QA items have no instruction: the question is the input.
    """
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line)
                for k in EVAL_TEXT_KEYS:
                    v = item.get(k)
                    if isinstance(v, str) and v.strip():
                        yield v, k == "input"


def eval_index(path: Path, n: int = 13) -> NgramIndex:
    """Eval n-grams; short questions match word for word, short references do not (a one-word
    reference such as "Urdu." would match every SFT reply that is that one word)."""
    index = NgramIndex(n)
    for text, is_input in eval_texts(path):
        index.add(text, exact_short=is_input)
    return index


def heldout_files(a1_dir: Path, english_dir: Path) -> list[Path]:
    return [a1_dir / "val.txt", a1_dir / "test.txt", english_dir / "val.jsonl", english_dir / "test.jsonl"]


def heldout_texts(paths: Iterable[Path]) -> Iterator[str]:
    for p in paths:
        if p.suffix == ".txt":
            for doc in DocReader(p):
                yield doc.decode("utf-8", errors="replace")
        else:
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    yield json.loads(line)["text"]


# Selection

@dataclass
class SourceStats:
    examined: int = 0
    rejected: Counter = field(default_factory=Counter)
    kept: Counter = field(default_factory=Counter)
    tokens: list[int] = field(default_factory=list)
    tasks: Counter = field(default_factory=Counter)
    langs: Counter = field(default_factory=Counter)

    def summary(self) -> dict[str, Any]:
        t = sorted(self.tokens)
        return {"examined": self.examined, "rejected": dict(self.rejected.most_common()), "kept": dict(self.kept),
                "tokens": {"total": sum(t), "mean": round(statistics.fmean(t), 1) if t else 0,
                           "p50": t[len(t) // 2] if t else 0, "p90": t[int(0.9 * len(t))] if t else 0, "max": t[-1] if t else 0},
                "tasks": dict(self.tasks.most_common()), "langs": dict(self.langs)}


def count_tokens(convs: Sequence[list[dict[str, str]]], tokenizer: Any) -> list[int]:
    """Tokens of each conversation in the tokenizer's chat template (its default system prompt included)."""
    texts = [tokenizer.apply_chat_template(c, tokenize=False) for c in convs]
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def select_source(source: Source, records: Iterable[Record], tokenizer: Any, f: Filters, quota: int | None,
                  seen: set[bytes], eval_idx: NgramIndex | None, heldout_index: NgramIndex | None,
                  val_share: float, batch_size: int = 256) -> tuple[list[dict[str, Any]], SourceStats]:
    """Kept examples of one source, in hash order, and its counts. `seen` is shared across sources."""
    stats = SourceStats()
    boiler = boilerplate_patterns()
    ordered = sorted(records, key=lambda r: hash_unit(f"{source.name}:{r['id']}"))
    kept: list[dict[str, Any]] = []
    pending: list[tuple[Record, bytes]] = []
    pending_keys: set[bytes] = set()

    def full() -> bool:
        return quota is not None and len(kept) >= quota

    def flush() -> None:
        lengths = count_tokens([r["messages"] for r, _ in pending], tokenizer) if pending else []
        for (rec, key), n in zip(pending, lengths):
            if full():
                break
            if n > f.max_tokens:
                stats.rejected["too_long"] += 1
                continue
            seen.add(key)
            part = "val" if hash_unit(f"val:{source.name}:{rec['id']}") < val_share else "train"
            lang = language_of(rec["messages"][0]["content"]) or source.group
            kept.append({"id": f"{source.name}:{rec['id']}", "source": source.name, "lang": lang, "task": rec["task"],
                         "messages": rec["messages"], "tokens": n, "part": part})
            stats.kept[part] += 1
            stats.tokens.append(n)
            stats.tasks[rec["task"]] += 1
            stats.langs[lang] += 1
        pending.clear()
        pending_keys.clear()

    for raw in ordered:
        if full():
            break
        stats.examined += 1
        rec = {**raw, "messages": clean(raw["messages"], source.group)}
        reason = reject_reason(rec, f, boiler)
        key = b""
        if reason is None:
            msg_words = [words(m["content"]) for m in rec["messages"]]
            key = dedup_key(rec["messages"], msg_words)
            if key in seen or key in pending_keys:
                reason = "duplicate"
            elif eval_idx is not None and any(eval_idx.hit_words(ws) for ws in msg_words):
                reason = "eval_overlap"
            elif heldout_index is not None and any(heldout_index.hit_words(ws) for ws in msg_words):
                reason = "heldout_overlap"
        if reason is not None:
            stats.rejected[reason] += 1
            continue
        pending.append((rec, key))
        pending_keys.add(key)
        if len(pending) >= batch_size:
            flush()
    flush()
    # Records examined but left in a batch after the quota filled were not used: do not count them.
    stats.examined = sum(stats.kept.values()) + sum(stats.rejected.values())
    return kept, stats


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    n = 0
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({k: v for k, v in r.items() if k != "part"}, ensure_ascii=False) + "\n")
                n += 1
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return n


def totals(examples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part in ("train", "val"):
        rows = [e for e in examples if e["part"] == part]
        by_lang = {lang: {"examples": sum(e["lang"] == lang for e in rows), "tokens": sum(e["tokens"] for e in rows if e["lang"] == lang)}
                   for lang in ("ur", "en")}
        n, tok = len(rows), sum(e["tokens"] for e in rows)
        out[part] = {"examples": n, "tokens": tok, "by_lang": by_lang,
                     "urdu_share_examples": round(by_lang["ur"]["examples"] / n, 4) if n else 0,
                     "urdu_share_tokens": round(by_lang["ur"]["tokens"] / tok, 4) if tok else 0,
                     "multi_turn": sum(len(e["messages"]) > 2 for e in rows)}
    return out


def build(sources: Sequence[Source], quotas: dict[str, int | None], paths: dict[str, list[Path]], tokenizer: Any,
          f: Filters, out_dir: Path, eval_idx: NgramIndex | None, heldout_index: NgramIndex | None,
          val_share: float, limit: int | None = None) -> dict[str, Any]:
    """Select every source, write train.jsonl and val.jsonl, and return the counts."""
    seen: set[bytes] = set()
    examples: list[dict[str, Any]] = []
    per_source: dict[str, Any] = {}
    for s in sources:
        start = time.perf_counter()
        records: Iterable[Record] = s.load(paths[s.name])
        if limit:
            records = (r for i, r in zip(range(limit), records))
        kept, stats = select_source(s, list(records), tokenizer, f, quotas[s.name], seen, eval_idx, heldout_index, val_share)
        if quotas[s.name] is not None and len(kept) < quotas[s.name]:
            log.warning("%s: only %d of the %d quota passed the filters", s.name, len(kept), quotas[s.name])
        examples += kept
        per_source[s.name] = {"repo": s.repo, "revision": s.revision, "files": list(s.files), "license": s.license,
                              "made_by": s.made_by, "group": s.group, "quota": quotas[s.name], **stats.summary()}
        log.info("%s: kept %d (train %d, val %d) of %d examined in %.0f s; rejected %s", s.name, len(kept),
                 stats.kept["train"], stats.kept["val"], stats.examined, time.perf_counter() - start, dict(stats.rejected))
    out_dir.mkdir(parents=True, exist_ok=True)
    order = lambda e: hash_unit("order:" + e["id"])  # noqa: E731
    write_jsonl(out_dir / "train.jsonl", sorted((e for e in examples if e["part"] == "train"), key=order))
    write_jsonl(out_dir / "val.jsonl", sorted((e for e in examples if e["part"] == "val"), key=order))
    return {"sources": per_source, "totals": totals(examples)}


# Data card

def data_card(meta: dict[str, Any]) -> str:
    """docs/sft_data_card.md, generated from meta.json."""
    t = meta["totals"]
    lines = ["# SFT data card", "",
             "Generated by `prep/build_sft_data.py` from `results/sft_data.json`; do not edit by hand. "
             "The reasons behind each choice are in [decisions.md](decisions.md) (Step 6).", "",
             f"**Size.** train {t['train']['examples']:,} examples ({t['train']['tokens']:,} tokens), "
             f"val {t['val']['examples']:,} ({t['val']['tokens']:,} tokens). Urdu share of train: "
             f"{t['train']['urdu_share_examples']:.1%} of examples, {t['train']['urdu_share_tokens']:.1%} of tokens. "
             f"Multi-turn conversations in train: {t['train']['multi_turn']:,}. Tokens are counted in Qwen's chat template, "
             f"default system prompt included; at most {meta['filters']['max_tokens']:,} per example.", "",
             "| Source | Half | Licence | How it was made | Kept (train / val) | Tokens (total, p50) |",
             "|---|---|---|---|---|---|"]
    for name, s in meta["sources"].items():
        lines.append(f"| [{s['repo']}](https://huggingface.co/datasets/{s['repo']}) `{name}` | {s['group']} | {s['license']} | {s['made_by']} "
                     f"| {s['kept'].get('train', 0):,} / {s['kept'].get('val', 0):,} | {s['tokens']['total']:,}, {s['tokens']['p50']:,} |")
    lines += ["", "**Rejected, by reason and source.**", "", "| Source | Examined | Rejected |", "|---|---|---|"]
    for name, s in meta["sources"].items():
        rej = ", ".join(f"{k} {v:,}" for k, v in s["rejected"].items()) or "none"
        lines.append(f"| `{name}` | {s['examined']:,} | {rej} |")
    d = meta["decontamination"]
    lines += ["", "**Decontamination.** "
              f"Eval prompts: {d['eval']['texts']:,} texts, word {d['eval']['n']}-grams. "
              f"Held-out text (A1 val/test, FineWeb val/test): {d['heldout']['texts']:,} documents, word {d['heldout']['n']}-grams "
              f"sampled 1 in {d['heldout']['keep_mod']}.", "",
              "**Licences.** Two sources are non-commercial (Bactrian-X CC BY-NC 4.0, XL-Sum CC BY-NC-SA 4.0) and three are "
              "share-alike (urdu-instruct, XL-Sum, Dolly). The CPT corpus already restricts the model to research use (Makhzan), so the "
              "models trained on this data are released for research only, and their model cards list these licences. "
              "Bactrian-X and urdu-instruct replies were written by OpenAI models, whose terms also apply.", ""]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "sft")
    p.add_argument("--sources", nargs="+", choices=list(BY_NAME), default=list(BY_NAME))
    p.add_argument("--quota", action="append", default=[], metavar="NAME=N",
                   help="override a source's quota (N or 'all'); default quotas give about 20k examples per language")
    p.add_argument("--limit", type=int, help="read only the first N records of each source (smoke tests)")
    p.add_argument("--val-share", type=float, default=0.025)
    p.add_argument("--max-tokens", type=int, default=Filters.max_tokens)
    p.add_argument("--urdu-min", type=float, default=Filters.urdu_min)
    p.add_argument("--english-max", type=float, default=Filters.english_max)
    p.add_argument("--eval-prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl")
    p.add_argument("--a1-dir", type=Path, default=ROOT / "data" / "a1")
    p.add_argument("--english-dir", type=Path, default=ROOT / "data" / "english")
    p.add_argument("--allow-no-eval", action="store_true", help="build without the eval decontamination (not final)")
    p.add_argument("--allow-missing-heldout", action="store_true", help="skip held-out files that are missing (not final)")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--tokenizer-revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    p.add_argument("--cache-dir", type=Path, help="Hugging Face cache for the source downloads (default: the usual cache)")
    p.add_argument("--summary", type=Path, help="default results/sft_data.json for a final build with default quotas, else none")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    sources = [BY_NAME[n] for n in args.sources]
    quotas: dict[str, int | None] = {s.name: s.quota for s in sources}
    for q in args.quota:
        name, _, value = q.partition("=")
        if name not in quotas or not value:
            raise SystemExit(f"--quota {q}: expected NAME=N with NAME one of {', '.join(quotas)}")
        quotas[name] = None if value == "all" else int(value)
    f = Filters(args.urdu_min, args.english_max, args.max_tokens)

    eval_idx = None
    if args.eval_prompts.exists():
        eval_idx = eval_index(args.eval_prompts)
        log.info("eval prompts: %s", eval_idx.describe())
    elif not args.allow_no_eval:
        raise SystemExit(f"{args.eval_prompts} is missing: write the eval prompts (Step 8) first, or pass --allow-no-eval for a test build")
    held = heldout_files(args.a1_dir, args.english_dir)
    missing = [str(h) for h in held if not h.exists()]
    if missing and not args.allow_missing_heldout:
        raise SystemExit(f"held-out files missing: {', '.join(missing)} (or pass --allow-missing-heldout for a test build)")
    present = [h for h in held if h.exists()]
    heldout_index = NgramIndex(13, keep_mod=4).add_all(heldout_texts(present)) if present else None
    log.info("held-out text: %s", heldout_index.describe() if heldout_index else "none")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    paths = {s.name: fetch(s, args.cache_dir) for s in sources}

    result = build(sources, quotas, paths, tok, f, args.out_dir, eval_idx, heldout_index, args.val_share, args.limit)
    final = eval_idx is not None and not missing and args.limit is None
    meta: dict[str, Any] = {
        "step": 6, "final": final, "filters": asdict(f), "val_share": args.val_share,
        "tokenizer": {"name": args.tokenizer, "revision": args.tokenizer_revision,
                      "count": "chat template with its default system prompt"},
        **result,
        "decontamination": {
            "eval": {"file": str(args.eval_prompts.relative_to(ROOT)) if args.eval_prompts.is_relative_to(ROOT) else str(args.eval_prompts),
                     "sha256": sha256_file(args.eval_prompts) if eval_idx else None,
                     **(eval_idx.describe() if eval_idx else {"n": 13, "keep_mod": 1, "texts": 0, "ngrams": 0, "short_texts": 0})},
            "heldout": {"files": [f"{'a1' if h.parent == args.a1_dir else 'english'}/{h.name}" for h in present], "missing": missing,
                        **(heldout_index.describe() if heldout_index else {"n": 13, "keep_mod": 4, "texts": 0, "ngrams": 0, "short_texts": 0})},
        },
        "files": {n: {"file": n, "sha256": sha256_file(args.out_dir / n)} for n in ("train.jsonl", "val.jsonl")},
        "command": " ".join(sys.argv), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = args.summary
    default_quotas = all(quotas[s.name] == s.quota for s in sources) and len(sources) == len(SOURCES)
    if summary is None and final and default_quotas:
        summary = ROOT / "results" / "sft_data.json"
        (ROOT / "docs" / "sft_data_card.md").write_text(data_card(meta), encoding="utf-8")
    if summary is not None:
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    t = meta["totals"]
    print(f"\n{'final' if final else 'NOT FINAL (test build)'}: train {t['train']['examples']:,} examples, {t['train']['tokens']:,} tokens "
          f"(Urdu {t['train']['urdu_share_examples']:.1%} of examples, {t['train']['urdu_share_tokens']:.1%} of tokens); "
          f"val {t['val']['examples']:,}")
    for name, s in meta["sources"].items():
        print(f"  {name:<15} kept {sum(s['kept'].values()):>6,} of {s['examined']:>6,}  rejected {s['rejected']}")
    print(f"wrote {args.out_dir}/{{train,val}}.jsonl and meta.json" + (f", {summary}" if summary else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
