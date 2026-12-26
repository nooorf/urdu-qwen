"""Step 6: the bilingual SFT data, data/sft/{train,val}.jsonl (mix v1) or data/sft-<mix>/ (v2 to v5).

    python prep/build_sft_data.py            # final build: needs eval/prompts.jsonl, data/a1 and data/english
    python prep/build_sft_data.py --mix v2   # the v2 mix, into data/sft-v2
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
The v2 mix (prep/sft_sources.py MIXES) adds two rules, checked after 5:
- grounded replies (XL-Sum): a summary may hold no number that its prompt lacks, and no uncommon word
  that its prompt lacks (common: in at least 1% of the source's prompts). XL-Sum's summary is the
  article's first sentence, cut from the article, so a name or number in it is often nowhere in the
  input, and training on it teaches the model to add facts that it was not given;
- eval facts: no example may state one of the eval's 9 facts, in any turn or language
  (prep/eval_facts.py), so the factual questions test what the model brings into Urdu, not SFT recall.
The v5 mix (docs/decisions.md, "SFT v5") adds four sources written by prep/basics.py and changes three rules for them:
- they skip the duplicate check (6), because they repeat their question-answer pairs on purpose, and go to train only;
- `basics` and `identity` may state an eval fact: the basic facts are taught, in wordings other than the eval's
  (check 7 still removes any example that copies an eval question);
- a tenth of the train examples (three tenths of `basics` and `identity`) get one of prep/basics.py's system prompts
  instead of the template's default; token counts include it, and an example it would take over the limit keeps
  the default.
Urdu-half text goes through normalize() paragraph by paragraph: the CPT corpus's character forms,
with the blank lines between paragraphs kept (normalize() alone drops empty lines).

Each kept example goes to val with probability --val-share (hash of its id), else to train. train
is written in hash order, so the two languages are interleaved. Every output line is
    {"id", "source", "lang", "task", "messages", "tokens"}
meta.json records the sources (repo, revision, licence), every count and the decontamination.
A build is "final" only if the eval decontamination ran and every held-out file was either checked or,
when it cannot be had, declared with --skip-heldout and a --skip-reason: the skip and its reason are
recorded in meta.json (so in every SFT run's config.json) and the data card. Only a final build with the
mix's own quotas writes results/sft_data.json and docs/sft_data_card.md (v2: sft_data_v2.json, sft_data_card_v2.md).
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
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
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
from prep.eval_facts import FactIndex, probe_facts  # noqa: E402
from prep.sft_sources import BY_NAME, MIXES, Mix, Record, Source, fetch, urdu_text  # noqa: E402

log = logging.getLogger("build_sft_data")

URDU_LETTER = regex.compile(r"[\p{Script=Arabic}&&\p{L}]", regex.V1)
LATIN_LETTER = regex.compile(r"[\p{Script=Latin}&&\p{L}]", regex.V1)
CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")
BOILERPLATE_EN = re.compile(r"(?i)\b(?:open ?ai|chat ?gpt|gpt-?3(?:\.5)?|gpt-?4|as an ai\b|ai language model"
                            r"|language model (?:trained|developed|created) by)")
EVAL_TEXT_KEYS = ("input", "reference")
COMMON_SHARE = 0.01   # grounded replies: a word in at least this share of the source's prompts may be new in a reply

Rule = Callable[[Record, Sequence[list[str]]], "str | None"]   # (cleaned record, words of each turn) -> reason or None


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


def language_reason(messages: Sequence[dict[str, str]], task: str, f: Filters,
                    reply_langs: Sequence[str] | None = None) -> str | None:
    """Why a reply is in the wrong language, or None. `reply_langs` gives each reply's language where the prompt
    asks for the other one (the cross-lingual facts); otherwise it is the prompt's language, or for translation
    the target language."""
    replies = [(prev, msg) for prev, msg in zip(messages, messages[1:]) if msg["role"] == "assistant"]
    if reply_langs is not None and len(reply_langs) != len(replies):
        return "bad_structure"
    for i, (prev, msg) in enumerate(replies):
        if reply_langs is not None:
            want = reply_langs[i]
        elif task == "translation":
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
    return language_reason(msgs, rec["task"], f, rec.get("reply_langs"))


def dedup_key(msgs: Sequence[dict[str, str]], msg_words: Sequence[list[str]]) -> bytes:
    """Same user turns, compared as words."""
    users = "\x1f".join(" ".join(ws) for m, ws in zip(msgs, msg_words) if m["role"] == "user")
    return hashlib.blake2b(users.encode("utf-8"), digest_size=16).digest()


# Mix rules (v2)

def common_words(prompts: Iterable[str], share: float = COMMON_SHARE) -> frozenset[str]:
    """Words found in at least `share` of the prompts (each prompt counted once per word)."""
    df: Counter[str] = Counter()
    n = 0
    for text in prompts:
        df.update(set(words(text)))
        n += 1
    return frozenset(w for w, c in df.items() if c >= share * n)


def grounded_rule(common: Collection[str]) -> Rule:
    """A reply may hold no number, and no word outside `common`, that its conversation's user turns lack."""
    def rule(rec: Record, msg_words: Sequence[list[str]]) -> str | None:
        given = {w for m, ws in zip(rec["messages"], msg_words) if m["role"] == "user" for w in ws}
        new = [w for m, ws in zip(rec["messages"], msg_words) if m["role"] == "assistant" for w in ws if w not in given]
        if any(w.isdigit() for w in new):
            return "number_not_in_prompt"
        if any(w not in common for w in new):
            return "word_not_in_prompt"
        return None
    return rule


def fact_rule(index: FactIndex, hits: Counter[int], reason: str = "eval_fact") -> Rule:
    """No turn of the conversation, together with the others, may state a fact of `index` (the eval's, or the fact
    probe's); `hits` counts them by pair."""
    def rule(rec: Record, msg_words: Sequence[list[str]]) -> str | None:
        pairs = index.stated(msg_words)
        hits.update(pairs)
        return reason if pairs else None
    return rule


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


HELDOUT_GROUPS = {"a1": "A1 val/test", "english": "FineWeb val/test"}


def heldout_groups(a1_dir: Path, english_dir: Path) -> dict[str, list[Path]]:
    return {"a1": [a1_dir / "val.txt", a1_dir / "test.txt"], "english": [english_dir / "val.jsonl", english_dir / "test.jsonl"]}


def heldout_files(a1_dir: Path, english_dir: Path) -> list[Path]:
    return [p for paths in heldout_groups(a1_dir, english_dir).values() for p in paths]


def heldout_plan(groups: dict[str, list[Path]], skip: Sequence[str], reason: str | None,
                 allow_missing: bool) -> tuple[list[Path], list[str], dict[str, Any] | None]:
    """The held-out files to check against, the files missing (a test build), and the declared skip, if any.

    A group can be skipped only if none of its files exist and a reason is given: the build stays final and
    records the skip. A file missing without a skip stops the build, unless allow_missing makes it a test build."""
    if skip and not (reason or "").strip():
        raise SystemExit("--skip-heldout needs --skip-reason: why the files cannot be had")
    for g in skip:
        if there := [str(p) for p in groups[g] if p.exists()]:
            raise SystemExit(f"--skip-heldout {g}: {', '.join(there)} exist; check against them instead")
    wanted = [p for g, paths in groups.items() if g not in skip for p in paths]
    missing = [str(p) for p in wanted if not p.exists()]
    if missing and not allow_missing:
        raise SystemExit(f"held-out files missing: {', '.join(missing)} (pass --allow-missing-heldout for a test build, "
                         "or --skip-heldout with --skip-reason if they cannot be had)")
    skipped = ({"groups": list(skip), "files": [f"{g}/{p.name}" for g in skip for p in groups[g]],
                "reason": (reason or "").strip()} if skip else None)
    return [p for p in wanted if p.exists()], missing, skipped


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
    eval_facts: Counter = field(default_factory=Counter)   # examples dropped for stating an eval fact, by pair
    probe_facts: Counter = field(default_factory=Counter)  # examples dropped for stating a fact-probe fact, by item

    def summary(self) -> dict[str, Any]:
        t = sorted(self.tokens)
        out = {"examined": self.examined, "rejected": dict(self.rejected.most_common()), "kept": dict(self.kept),
               "tokens": {"total": sum(t), "mean": round(statistics.fmean(t), 1) if t else 0,
                          "p50": t[len(t) // 2] if t else 0, "p90": t[int(0.9 * len(t))] if t else 0, "max": t[-1] if t else 0},
               "tasks": dict(self.tasks.most_common()), "langs": dict(self.langs)}
        if self.eval_facts:
            out["eval_facts"] = {str(k): v for k, v in sorted(self.eval_facts.items())}
        if self.probe_facts:
            out["probe_facts"] = {str(k): v for k, v in sorted(self.probe_facts.items())}
        return out


def count_tokens(convs: Sequence[list[dict[str, str]]], tokenizer: Any) -> list[int]:
    """Tokens of each conversation in the tokenizer's chat template (its default system prompt included)."""
    texts = [tokenizer.apply_chat_template(c, tokenize=False) for c in convs]
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def select_source(source: Source, records: Iterable[Record], tokenizer: Any, f: Filters, quota: int | None,
                  seen: set[bytes], eval_idx: NgramIndex | None, heldout_index: NgramIndex | None,
                  val_share: float, batch_size: int = 256, rules: Sequence[Rule] = (),
                  stats: SourceStats | None = None,
                  task_caps: dict[str, int] | None = None) -> tuple[list[dict[str, Any]], SourceStats]:
    """Kept examples of one source, in hash order, and its counts. `seen` is shared across sources.
    `rules` (the mix's) run after the checks of reject_reason, before the duplicate check; `task_caps`
    keeps at most that many examples of a task (counted as they pass every check but the length)."""
    stats = SourceStats() if stats is None else stats
    caps = task_caps or {}
    passed: Counter[str] = Counter()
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
            if source.dedup:
                seen.add(key)
            part = "val" if not source.train_only and hash_unit(f"val:{source.name}:{rec['id']}") < val_share else "train"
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
            reason = next((r for r in (rule(rec, msg_words) for rule in rules) if r), None)
        if reason is None:
            key = dedup_key(rec["messages"], msg_words)
            if source.dedup and (key in seen or key in pending_keys):
                reason = "duplicate"
            elif eval_idx is not None and any(eval_idx.hit_words(ws) for ws in msg_words):
                reason = "eval_overlap"
            elif heldout_index is not None and any(heldout_index.hit_words(ws) for ws in msg_words):
                reason = "heldout_overlap"
            elif rec["task"] in caps and passed[rec["task"]] >= caps[rec["task"]]:
                reason = "task_cap"
        if reason is not None:
            stats.rejected[reason] += 1
            continue
        passed[rec["task"]] += 1
        pending.append((rec, key))
        if source.dedup:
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
                     "multi_turn": sum(sum(m["role"] == "user" for m in e["messages"]) > 1 for e in rows)}
    return out


def add_system_prompts(examples: Sequence[dict[str, Any]], prompts: Sequence[str], share: float,
                       share_of: dict[str, float], tokenizer: Any, max_tokens: int) -> dict[str, Any]:
    """Put one of `prompts` in front of a share of the train examples (mix v5), chosen by a hash of the example's
    id; the rest keep the chat template's default system prompt, and val is left as it is. An example that the
    prompt would take over max_tokens keeps the default. Token counts are updated. Returns the counts."""
    picked = [e for e in examples if e["part"] == "train"
              and hash_unit("system:" + e["id"]) < share_of.get(e["source"], share)]
    convs = [[{"role": "system", "content": prompts[int(hash_unit("system-prompt:" + e["id"]) * len(prompts))]}, *e["messages"]]
             for e in picked]
    by_source: Counter[str] = Counter()
    too_long = 0
    for e, conv, n in zip(picked, convs, count_tokens(convs, tokenizer) if convs else []):
        if n > max_tokens:
            too_long += 1
            continue
        e["messages"], e["tokens"] = conv, n
        by_source[e["source"]] += 1
    return {"prompts": len(prompts), "share": share, "share_of": share_of, "examples": sum(by_source.values()),
            "by_source": dict(by_source), "kept_default_too_long": too_long}


def build(sources: Sequence[Source], quotas: dict[str, int | None], paths: dict[str, list[Path]], tokenizer: Any,
          f: Filters, out_dir: Path, eval_idx: NgramIndex | None, heldout_index: NgramIndex | None,
          val_share: float, limit: int | None = None, grounded: Collection[str] = (),
          facts: FactIndex | None = None, task_caps: dict[str, dict[str, int]] | None = None,
          probe: FactIndex | None = None, probe_sources: Collection[str] = (), teaches: Collection[str] = (),
          system: dict[str, Any] | None = None) -> dict[str, Any]:
    """Select every source, write train.jsonl and val.jsonl, and return the counts. `grounded` names the sources
    whose replies must be grounded in their prompts; with `facts`, no example may state an eval fact (mix v2),
    except in the sources named in `teaches` (mix v5). `system` (prompts, share, share_of) puts a system prompt on
    a share of the train examples."""
    seen: set[bytes] = set()
    examples: list[dict[str, Any]] = []
    per_source: dict[str, Any] = {}
    for s in sources:
        start = time.perf_counter()
        records: Iterable[Record] = s.load(paths[s.name])
        if limit:
            records = (r for i, r in zip(range(limit), records))
        records = list(records)
        stats = SourceStats()
        rules: list[Rule] = []
        if s.name in grounded:
            common = common_words(m["content"] for r in records for m in r["messages"] if m["role"] == "user")
            rules.append(grounded_rule(common))
            log.info("%s: replies grounded in their prompts; %d common words (in at least %.0f%% of the prompts)",
                     s.name, len(common), 100 * COMMON_SHARE)
        if facts is not None and s.name not in teaches:
            rules.append(fact_rule(facts, stats.eval_facts))
        if probe is not None and s.name in probe_sources:   # mix v4: the new source may not state a fact-probe fact
            rules.append(fact_rule(probe, stats.probe_facts, "probe_fact"))
        kept, stats = select_source(s, records, tokenizer, f, quotas[s.name], seen, eval_idx, heldout_index, val_share,
                                    rules=rules, stats=stats, task_caps=(task_caps or {}).get(s.name))
        if quotas[s.name] is not None and len(kept) < quotas[s.name]:
            log.warning("%s: only %d of the %d quota passed the filters", s.name, len(kept), quotas[s.name])
        examples += kept
        per_source[s.name] = {"repo": s.repo, "revision": s.revision, "files": list(s.files), "license": s.license,
                              "made_by": s.made_by, "group": s.group, "quota": quotas[s.name], **stats.summary()}
        if s.local:
            per_source[s.name].update(local=True, sha256=[sha256_file(p) for p in paths[s.name]])
        log.info("%s: kept %d (train %d, val %d) of %d examined in %.0f s; rejected %s", s.name, len(kept),
                 stats.kept["train"], stats.kept["val"], stats.examined, time.perf_counter() - start, dict(stats.rejected))
    system_counts = (add_system_prompts(examples, system["prompts"], system["share"], system["share_of"], tokenizer,
                                        f.max_tokens) if system else None)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = lambda e: hash_unit("order:" + e["id"])  # noqa: E731
    write_jsonl(out_dir / "train.jsonl", sorted((e for e in examples if e["part"] == "train"), key=order))
    write_jsonl(out_dir / "val.jsonl", sorted((e for e in examples if e["part"] == "val"), key=order))
    return {"sources": per_source, "totals": totals(examples), **({"system_prompts": system_counts} if system_counts else {})}


# Data card

def _how_many(n: int, first: bool) -> str:
    word = ("no", "one", "two", "three", "four", "five")[n] if n < 6 else str(n)
    return f"{word.capitalize()} {'source is' if n == 1 else 'sources are'}" if first else f"{word} {'is' if n == 1 else 'are'}"


def summary_names(mix: str) -> tuple[str, str]:
    """The summary and data card a final build of the mix writes, relative to the repo."""
    suffix = "" if mix == "v1" else f"_{mix}"
    return f"results/sft_data{suffix}.json", f"docs/sft_data_card{suffix}.md"


def data_card(meta: dict[str, Any]) -> str:
    """docs/sft_data_card.md (v2: sft_data_card_v2.md), generated from meta.json."""
    t = meta["totals"]
    mix = meta.get("mix", {}).get("name", "v1")
    lines = ["# SFT data card" + ("" if mix == "v1" else f" (mix {mix})"), "",
             f"Generated by `prep/build_sft_data.py` from `{summary_names(mix)[0]}`; do not edit by hand. "
             "The reasons behind each choice are in [decisions.md](decisions.md) (Step 6"
             + ("" if mix == "v1" else f", SFT {mix}") + ").", "",
             f"**Size.** train {t['train']['examples']:,} examples ({t['train']['tokens']:,} tokens), "
             f"val {t['val']['examples']:,} ({t['val']['tokens']:,} tokens). Urdu share of train: "
             f"{t['train']['urdu_share_examples']:.1%} of examples, {t['train']['urdu_share_tokens']:.1%} of tokens. "
             f"Multi-turn conversations in train: {t['train']['multi_turn']:,}. Tokens are counted in Qwen's chat template, "
             f"default system prompt included; at most {meta['filters']['max_tokens']:,} per example.", "",
             "| Source | Half | Licence | How it was made | Kept (train / val) | Tokens (total, p50) |",
             "|---|---|---|---|---|---|"]
    for name, s in meta["sources"].items():
        where = f"{s['repo']} (`{s['files'][0]}`)" if s.get("local") else f"[{s['repo']}](https://huggingface.co/datasets/{s['repo']})"
        lines.append(f"| {where} `{name}` | {s['group']} | {s['license']} | {s['made_by']} "
                     f"| {s['kept'].get('train', 0):,} / {s['kept'].get('val', 0):,} | {s['tokens']['total']:,}, {s['tokens']['p50']:,} |")
    if mix != "v1":
        m = meta["mix"]
        left_out = [n for n in MIXES["v1"].quotas if n not in m["quotas"]]
        rules = []
        for name in m["grounded"]:
            rej = meta["sources"].get(name, {}).get("rejected", {})
            rules.append(f"`{name}` replies grounded in their prompts: {rej.get('number_not_in_prompt', 0):,} dropped for a "
                         f"number and {rej.get('word_not_in_prompt', 0):,} for an uncommon word (in under "
                         f"{m['common_share']:.0%} of the source's prompts) that the prompt lacks")
        if m["eval_facts"]:
            by_pair: Counter[str] = Counter()
            for src in meta["sources"].values():
                by_pair.update(src.get("eval_facts", {}))
            detail = ", ".join(f"pair {k}: {v}" for k, v in sorted(by_pair.items(), key=lambda kv: int(kv[0])))
            rules.append(f"{sum(by_pair.values()):,} examples dropped for stating an eval fact"
                         + (f" ({detail})" if detail else ""))
        for name in m.get("probe_facts", []):
            n = meta["sources"].get(name, {}).get("rejected", {}).get("probe_fact", 0)
            rules.append(f"`{name}` may not state a fact of the fact probe (its subject and an answer, in either "
                         f"language; eval/fact_probe.json): {n:,} dropped")
        for name, caps in m.get("task_caps", {}).items():
            capped = meta["sources"].get(name, {}).get("rejected", {}).get("task_cap", 0)
            rules.append(f"`{name}` keeps at most " + ", ".join(f"{n:,} {task}" for task, n in caps.items())
                         + f" ({capped:,} more passed the other checks)")
        if m.get("teaches"):
            rules.append(", ".join(f"`{n}`" for n in m["teaches"]) + " may state an eval fact: the basic facts are "
                         "taught, in wordings other than the eval's (the eval's own questions are still removed)")
        repeated = [n for n in m["quotas"] if n in BY_NAME and not BY_NAME[n].dedup]
        if repeated:
            rules.append(", ".join(f"`{n}`" for n in repeated) + " repeat their question-answer pairs on purpose, so "
                         "they skip the duplicate check, and they go to train only (val is the earlier mixes' val)")
        if sp := meta.get("system_prompts"):
            rules.append(f"{sp['examples']:,} train examples carry one of {sp['prompts']} system prompts "
                         f"({sp['share']:.0%} of each source; "
                         + ", ".join(f"`{n}` {v:.0%}" for n, v in sp["share_of"].items())
                         + "); the others keep the template's default")
        lines += ["", f"**Mix {mix}.** Sources left out: {', '.join(f'`{n}`' for n in left_out) or 'none'}. "
                  + "; ".join(rules) + "."]
    lines += ["", "**Rejected, by reason and source.**", "", "| Source | Examined | Rejected |", "|---|---|---|"]
    for name, s in meta["sources"].items():
        rej = ", ".join(f"{k} {v:,}" for k, v in s["rejected"].items()) or "none"
        lines.append(f"| `{name}` | {s['examined']:,} | {rej} |")
    d = meta["decontamination"]
    names = set(meta["sources"])
    nc = list(dict.fromkeys(x for n, x in (("bactrian_ur", "Bactrian-X CC BY-NC 4.0"), ("bactrian_pairs", "Bactrian-X CC BY-NC 4.0"),
                                          ("xlsum_ur", "XL-Sum CC BY-NC-SA 4.0")) if n in names))
    sa = [x for n, x in (("urdu_instruct", "urdu-instruct"), ("xlsum_ur", "XL-Sum"), ("dolly", "Dolly")) if n in names]
    oa = [x for n, x in (("bactrian_ur", "Bactrian-X"), ("urdu_instruct", "urdu-instruct")) if n in names]
    terms = [f"{_how_many(len(nc), True)} non-commercial ({', '.join(nc)})"] if nc else []
    if sa:
        terms.append(f"{_how_many(len(sa), not terms)} share-alike ({', '.join(sa)})")
    licence_terms = " and ".join(terms) + ". " if terms else ""
    skipped = d["heldout"].get("skipped")
    checked = [name for g, name in HELDOUT_GROUPS.items() if not skipped or g not in skipped["groups"]]
    not_checked = (f" **Not checked against {', '.join(HELDOUT_GROUPS[g] for g in skipped['groups'])}:** "
                   f"{skipped['reason']}" if skipped else "")
    lines += ["", "**Decontamination.** "
              f"Eval prompts: {d['eval']['texts']:,} texts, word {d['eval']['n']}-grams. "
              f"Held-out text ({', '.join(checked)}): {d['heldout']['texts']:,} documents, word {d['heldout']['n']}-grams "
              f"sampled 1 in {d['heldout']['keep_mod']}.{not_checked}", "",
              "**Licences.** " + licence_terms + "The CPT corpus already restricts the model to research use (Makhzan), so the "
              "models trained on this data are released for research only, and their model cards list these licences."
              + (f" {' and '.join(oa)} replies were written by OpenAI models, whose terms also apply." if oa else ""), ""]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix", choices=list(MIXES), default="v1",
                   help="v1: the mix the Step 7 models were trained on; v2: see docs/decisions.md (SFT v2)")
    p.add_argument("--out-dir", type=Path, help="default data/sft (v1) or data/sft-<mix>")
    p.add_argument("--sources", nargs="+", choices=list(BY_NAME), help="a subset of the mix's sources (default: all of them)")
    p.add_argument("--quota", action="append", default=[], metavar="NAME=N",
                   help="override a source's quota (N or 'all'); the mixes' quotas give about 20k examples per language")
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
    p.add_argument("--skip-heldout", nargs="+", choices=list(HELDOUT_GROUPS), default=[],
                   help="held-out groups whose files cannot be had (a1: A1 val/test, english: FineWeb val/test); the build "
                        "stays final, and the skip and --skip-reason are recorded in meta.json and the data card")
    p.add_argument("--skip-reason", help="why the --skip-heldout files cannot be had (required with it)")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--tokenizer-revision", default="060db6499f32faf8b98477b0a26969ef7d8b9987")
    p.add_argument("--cache-dir", type=Path, help="Hugging Face cache for the source downloads (default: the usual cache)")
    p.add_argument("--summary", type=Path,
                   help="default results/sft_data.json (v1; v2: sft_data_v2.json) for a final build with the mix's quotas, else none")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    mix: Mix = MIXES[args.mix]
    if args.out_dir is None:
        args.out_dir = ROOT / "data" / ("sft" if mix.name == "v1" else f"sft-{mix.name}")
    names = args.sources or list(mix.quotas)
    if not_in_mix := [n for n in names if n not in mix.quotas]:
        raise SystemExit(f"--sources: {', '.join(not_in_mix)} not in mix {mix.name} ({', '.join(mix.quotas)})")
    sources = [BY_NAME[n] for n in mix.quotas if n in names]
    quotas: dict[str, int | None] = {s.name: mix.quotas[s.name] for s in sources}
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
    present, missing, skipped = heldout_plan(heldout_groups(args.a1_dir, args.english_dir), args.skip_heldout,
                                             args.skip_reason, args.allow_missing_heldout)
    if skipped:
        log.warning("no held-out check against %s: %s", ", ".join(skipped["files"]), skipped["reason"])
    heldout_index = NgramIndex(13, keep_mod=4).add_all(heldout_texts(present)) if present else None
    log.info("held-out text: %s", heldout_index.describe() if heldout_index else "none")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    paths = {s.name: fetch(s, args.cache_dir) for s in sources}

    facts = FactIndex() if mix.eval_facts else None
    probe = FactIndex(probe_facts()) if mix.probe_facts else None
    system = None
    if mix.system_share or mix.system_share_of:
        from prep.basics import system_prompts
        system = {"prompts": system_prompts("train"), "share": mix.system_share, "share_of": mix.system_share_of}
    result = build(sources, quotas, paths, tok, f, args.out_dir, eval_idx, heldout_index, args.val_share, args.limit,
                   grounded=mix.grounded, facts=facts, task_caps=mix.task_caps, probe=probe, probe_sources=mix.probe_facts,
                   teaches=mix.teaches, system=system)
    final = eval_idx is not None and not missing and args.limit is None
    meta: dict[str, Any] = {
        "step": 6, "final": final,
        "mix": {"name": mix.name, "quotas": mix.quotas, "grounded": list(mix.grounded), "common_share": COMMON_SHARE,
                "eval_facts": mix.eval_facts, "task_caps": mix.task_caps,
                **({"probe_facts": list(mix.probe_facts)} if mix.probe_facts else {}),
                **({"teaches": list(mix.teaches)} if mix.teaches else {})},
        "filters": asdict(f), "val_share": args.val_share,
        "tokenizer": {"name": args.tokenizer, "revision": args.tokenizer_revision,
                      "count": "chat template with its default system prompt"},
        **result,
        "decontamination": {
            "eval": {"file": str(args.eval_prompts.relative_to(ROOT)) if args.eval_prompts.is_relative_to(ROOT) else str(args.eval_prompts),
                     "sha256": sha256_file(args.eval_prompts) if eval_idx else None,
                     **(eval_idx.describe() if eval_idx else {"n": 13, "keep_mod": 1, "texts": 0, "ngrams": 0, "short_texts": 0})},
            "heldout": {"files": [f"{'a1' if h.parent == args.a1_dir else 'english'}/{h.name}" for h in present], "missing": missing,
                        "skipped": skipped,
                        **(heldout_index.describe() if heldout_index else {"n": 13, "keep_mod": 4, "texts": 0, "ngrams": 0, "short_texts": 0})},
        },
        "files": {n: {"file": n, "sha256": sha256_file(args.out_dir / n)} for n in ("train.jsonl", "val.jsonl")},
        "command": " ".join(sys.argv), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = args.summary
    if summary is None and final and quotas == mix.quotas:
        summary_file, card_file = summary_names(mix.name)
        summary = ROOT / summary_file
        (ROOT / card_file).write_text(data_card(meta), encoding="utf-8")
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
