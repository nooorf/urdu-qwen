"""Step 9: LLM-as-a-judge over the generation files, with an open model on a free GPU.

    python eval/judge.py run --mode pointwise --models base instruct sft-direct cpt-sft
    python eval/judge.py run --mode pairwise --pairs cpt-sft:sft-direct
    CUDA_VISIBLE_DEVICES=1 python eval/judge.py run ... --shard 1/2         # second T4 takes every other judgment
    python eval/judge.py summarize                                           # results/judge/*.jsonl -> results/judge_scores.json

Judge: google/gemma-4-12B-it at a pinned revision (Apache-2.0, not gated), loaded in 4-bit (bitsandbytes NF4)
with fp32 compute: 12B parameters fit a 16 GB T4, and fp32 avoids the fp16 overflow Gemma models are known for
(the T4 has no bf16). Not a Qwen model, so it has no reason to prefer the Qwen models it judges. Greedy decoding,
thinking off. --judge-model, --quant and --compute choose another setup; the judge's identity is recorded with
every judgment.

Blind: the judge sees the task as the model saw it, the reference, and the answer, never a model name.
  pointwise  each answer alone: accuracy, fluency, instruction following (1-5 each) and a hallucination flag.
             Accuracy for summaries is faithfulness to the article, not agreement with XL-Sum's reference, which
             can hold facts the article lacks (decisions, Step 8). An empty answer gets 1s without a judge call.
  pairwise   two models' answers to the same prompt, shown in both orders (A/B, then B/A), so position bias cancels:
             a model wins an item if it wins more of the two orders than it loses.

Memory: in 4-bit, the weights that stay unquantized (embeddings, norms) are fp32 and fill most of a T4, so long
prompts in a batch can run out of memory (session4). Prompts are batched shortest first, a batch that runs out
of memory is split in two down to one prompt, and a prompt that does not fit alone is recorded with
error "out of memory" and no verdict, so the summary counts it unparsed and the next run tries it again.

Resumable: each judgment is keyed by a hash of the judge, the prompt version and the full judge prompt, and a run
skips the units that already have a verdict in --out-dir, so a dead session continues where it stopped, and new
models add only their own judgments. The key holds no model name, so a model whose reply to a prompt is the same as
one already judged gets a copy of that verdict, marked reused_from, without a judge call (run_units). Writes
<out-dir>/<mode>[.shard<i>of<n>].jsonl, one judgment per line with the judge's raw reply.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("judge")

PROMPTS_FILE = ROOT / "eval" / "prompts.jsonl"
JUDGE_MODEL = "google/gemma-4-12B-it"
JUDGE_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
PROMPT_VERSION = "v1"
CRITERIA = ("accuracy", "fluency", "instructions")
LANGUAGE = {"ur": "Urdu", "en": "English"}

SYSTEM = ("You are a careful, strict and impartial evaluator of answers written by AI assistants in Urdu and "
          "English. You read both languages fluently.")

TASK = {
    "qa": "answer a question",
    "summarization": "summarize a news article in one or two sentences",
    "translation": "translate a text",
}
ACCURACY = {
    "qa": "Is the answer factually correct, and does it answer the question? The reference answer shows the correct "
          "answer; an answer that is correct but worded differently, or that adds correct detail, is fine.",
    "summarization": "Is the summary faithful to the article, and does it give the article's main point? Every claim "
                     "must be supported by the article. Judge against the article itself: the reference summary was "
                     "written separately and may contain facts that are not in the article, so do not penalize a "
                     "summary for leaving those out, and count such facts as unsupported if the answer states them.",
    "translation": "Does the translation keep the full meaning of the source text, with nothing added, left out or "
                   "mistranslated? Names may stay in Latin script. The reference is one correct translation; others "
                   "can be equally good.",
}
FLUENCY = ("Is the answer natural, grammatical {language}? Penalize garbled or broken text, unnatural word-for-word "
           "phrasing, and repetition.")
INSTRUCTIONS = {
    "qa": "Does the answer do what was asked, in {language}, at a fitting length, without unrelated extra text (for "
          "example new questions and answers, or comments about the task)?",
    "summarization": "Is it a summary of one or two sentences, in {language}, without unrelated extra text (for "
                     "example comments about the task, or a continuation of the article)?",
    "translation": "Is it only the translation, in {language}, without unrelated extra text (for example "
                   "explanations, or the source text repeated)?",
}
HALLUCINATION = {
    "qa": "Does the answer state something false?",
    "summarization": "Does the summary state something that the article does not support?",
    "translation": "Does the translation add content that is not in the source text?",
}

POINTWISE = """You are evaluating one answer from an AI assistant. The assistant was asked to {task}. The answer must be in {language}.

[Task given to the assistant]
{prompt}
[End of task]

[Reference answer]
{reference}
[End of reference answer]

[Assistant's answer]
{answer}
[End of assistant's answer]

Score the answer on three criteria, each from 1 to 5 (1 = fails completely, 2 = poor, 3 = partly acceptable, 4 = good with minor problems, 5 = fully meets the criterion).
- Accuracy: {accuracy}
- Fluency: {fluency}
- Instructions: {instructions}
An answer that is not in {language}, or only partly, gets at most 2 for Fluency and at most 2 for Instructions.
Also answer this question with yes or no. Hallucination: {hallucination}

Reply in exactly this format and nothing else:
Rationale: <two or three sentences>
Accuracy: <1-5>
Fluency: <1-5>
Instructions: <1-5>
Hallucination: <yes or no>"""

PAIRWISE = """You are comparing two answers from AI assistants to the same task. The assistants were asked to {task}. The answer must be in {language}.

[Task given to the assistants]
{prompt}
[End of task]

[Reference answer]
{reference}
[End of reference answer]

[Answer A]
{answer_a}
[End of answer A]

[Answer B]
{answer_b}
[End of answer B]

Which answer is better? Consider, in this order of importance:
1. Accuracy: {accuracy}
2. Whether it is in {language} and does what was asked: {instructions}
3. Fluency: {fluency}
The order in which the answers are shown says nothing about their quality, and a longer answer is not better for being longer. If they are equally good or equally bad, say tie.

Reply in exactly this format and nothing else:
Rationale: <two or three sentences>
Winner: <A, B or tie>"""


# ---------------------------------------------------------------- prompts and parsing

def criteria_text(task: str, lang: str) -> dict[str, str]:
    language = LANGUAGE[lang]
    return {"task": TASK[task], "language": language, "accuracy": ACCURACY[task],
            "fluency": FLUENCY.format(language=language), "instructions": INSTRUCTIONS[task].format(language=language),
            "hallucination": HALLUCINATION[task]}


def pointwise_prompt(item: dict[str, Any], answer: str) -> str:
    return POINTWISE.format(prompt=item["prompt"], reference=item["reference"], answer=answer,
                            **criteria_text(item["task"], item["lang"]))


def pairwise_prompt(item: dict[str, Any], answer_a: str, answer_b: str) -> str:
    text = criteria_text(item["task"], item["lang"])
    text.pop("hallucination")
    return PAIRWISE.format(prompt=item["prompt"], reference=item["reference"], answer_a=answer_a, answer_b=answer_b,
                           **text)


def _last(pattern: str, text: str) -> str | None:
    found = re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return found[-1] if found else None


def parse_pointwise(raw: str) -> dict[str, Any] | None:
    """Scores from the judge's reply (the last line of each kind wins; markdown bold tolerated); None if any is
    missing."""
    out: dict[str, Any] = {}
    for name in CRITERIA:
        value = _last(rf"^[\s*#-]*{name}[\s*]*[:：][\s*]*([1-5])\b", raw)
        if value is None:
            return None
        out[name] = int(value)
    hall = _last(r"^[\s*#-]*hallucination[\s*]*[:：][\s*]*(yes|no)\b", raw)
    if hall is None:
        return None
    out["hallucination"] = hall.lower() == "yes"
    out["overall"] = round(sum(out[c] for c in CRITERIA) / len(CRITERIA), 4)
    return out


def parse_pairwise(raw: str) -> str | None:
    """'A', 'B' or 'tie'; None if the reply has no verdict. 'Winner: Answer B' counts as B (Gemma writes it so)."""
    value = _last(r"^[\s*#-]*winner[\s*]*[:：][\s*]*(?:answer[\s*]+)?(A|B|tie)\b", raw)
    if value is None:
        return None
    return "tie" if value.lower() == "tie" else value.upper()


# ---------------------------------------------------------------- work units

@dataclass(frozen=True)
class Unit:
    mode: str
    item: dict[str, Any]
    models: tuple[str, ...]          # pointwise: (model,); pairwise: (shown as A, shown as B)
    answers: tuple[str, ...]
    pair: tuple[str, str] | None = None   # pairwise: the pair as asked for (first, second), for the summary

    @property
    def prompt(self) -> str:
        if self.mode == "pointwise":
            return pointwise_prompt(self.item, self.answers[0])
        return pairwise_prompt(self.item, *self.answers)


def judge_id(model: str, revision: str | None, quant: str, compute: str) -> str:
    return f"{model}@{revision or 'main'}|{quant}|{compute}"


def unit_key(unit: Unit, judge: str) -> str:
    return hashlib.sha256("\n".join([judge, PROMPT_VERSION, SYSTEM, unit.prompt]).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_generations(gen_dir: Path, model: str, prompts: dict[str, dict[str, Any]]) -> dict[str, str]:
    path = gen_dir / f"{model}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found: run eval/generate.py --models {model} first")
    gens = {g["id"]: g["output"] for g in read_jsonl(path)}
    missing = sorted(set(prompts) - set(gens))
    if missing:
        raise SystemExit(f"{path}: no reply for {len(missing)} prompts (e.g. {missing[0]}); was it a --limit run?")
    return gens


def pointwise_units(prompts: dict[str, dict[str, Any]], gens: dict[str, dict[str, str]]) -> list[Unit]:
    return [Unit("pointwise", item, (model,), (gens[model][iid],))
            for model in gens for iid, item in prompts.items()]


def pairwise_units(prompts: dict[str, dict[str, Any]], gens: dict[str, dict[str, str]],
                   pairs: Sequence[tuple[str, str]]) -> list[Unit]:
    units = []
    for a, b in pairs:
        for iid, item in prompts.items():
            units.append(Unit("pairwise", item, (a, b), (gens[a][iid], gens[b][iid]), (a, b)))
            units.append(Unit("pairwise", item, (b, a), (gens[b][iid], gens[a][iid]), (a, b)))
    return units


def shard_of(units: list[Unit], shard: tuple[int, int]) -> list[Unit]:
    i, n = shard
    return units[i::n]


def verdict(rec: dict[str, Any]) -> Any:
    """A record's verdict, parsed again from its stored reply, so a parser fix applies to judgments already made;
    records with no reply (empty answers, out of memory) keep theirs."""
    if not rec.get("raw"):
        return rec.get("parsed")
    return parse_pointwise(rec["raw"]) if rec["mode"] == "pointwise" else parse_pairwise(rec["raw"])


def slot_of(models: Sequence[str], pair: Sequence[str] | None, item_id: str) -> tuple[Any, ...]:
    """Where a judgment counts: the model (pointwise) or the order shown and the pair as asked for (pairwise),
    and the prompt."""
    return (tuple(models), tuple(pair or ()), item_id)


def answered_records(out_dir: Path, mode: str) -> dict[str, list[dict[str, Any]]]:
    """The records in out_dir's `mode` files that are final, by key: the judge's reply is stored, parsed or not, or
    the answer was empty. A reply the parser cannot read stays unparsed (a judge format failure, decisions Step 9):
    greedy decoding would give the same reply again. Only a prompt that ran out of memory has no reply and is
    judged again."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(out_dir.glob(f"{mode}*.jsonl")):
        for r in read_jsonl(path):
            if r.get("raw") is not None:
                by_key.setdefault(r["key"], []).append(r)
    return by_key


# ---------------------------------------------------------------- the judge model

class TransformersJudge:
    """A chat model from the Hub answering judge prompts: greedy, thinking off, batched with left padding."""

    def __init__(self, model: str = JUDGE_MODEL, revision: str | None = JUDGE_REVISION, quant: str = "4bit",
                 compute: str = "fp32", max_new_tokens: int = 320, batch_size: int = 4, cpu: bool = False) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: dict[str, Any] = {"revision": revision}
        if quant == "4bit":
            if cpu or not torch.cuda.is_available():
                raise SystemExit("--quant 4bit needs a CUDA GPU; use --quant none on the CPU")
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=dtypes[compute])
            kwargs["device_map"] = {"": 0}
            kwargs["dtype"] = dtypes[compute]
        else:
            kwargs["dtype"] = dtypes[compute]
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if quant != "4bit":
            self.model.to("cuda" if not cpu and torch.cuda.is_available() else "cpu")
        self.model.eval()
        if torch.cuda.is_available() and not cpu:
            log.info("judge loaded: %.2f GB of GPU memory allocated", torch.cuda.memory_allocated() / 1e9)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size

    def _encode(self, user: str) -> dict[str, Any]:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                  return_dict=True, enable_thinking=False)

    def __call__(self, prompts: Sequence[str]) -> list[str | None]:
        encoded = [self._encode(p) for p in prompts]
        return batched_shortest_first(encoded, lambda e: len(e["input_ids"]), self._generate, self.batch_size)

    def _generate(self, batch: list[dict[str, Any]]) -> list[str]:
        import torch
        enc = self.tokenizer.pad([{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}
                                  for b in batch], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tokenizer.pad_token_id, top_p=None, top_k=None,
                                      temperature=None)
        return [self.tokenizer.decode(row, skip_special_tokens=True).strip()
                for row in gen[:, enc["input_ids"].shape[1]:]]


def is_out_of_memory(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "out of memory" in str(exc).lower()


def batched_shortest_first(items: Sequence[Any], length: Callable[[Any], int],
                           generate: Callable[[list[Any]], list[str]], batch_size: int) -> list[str | None]:
    """generate() over items in batches of similar length (shortest first), in the input order. A batch that runs
    out of memory is split in two, down to one item; an item that does not fit alone gets None."""
    out: list[str | None] = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: length(items[i]))
    stack = [order[s:s + batch_size] for s in range(0, len(order), batch_size)][::-1]
    while stack:
        idx = stack.pop()
        oom = False
        try:
            replies = generate([items[i] for i in idx])
        except Exception as exc:       # noqa: BLE001 -- re-raised unless it is an out-of-memory error
            if not is_out_of_memory(exc):
                raise
            oom = True
        if oom:                        # outside the except block, so the failed batch's tensors can be freed
            free_cuda_cache()
            if len(idx) == 1:
                log.warning("out of memory on one %d-token prompt alone: left unjudged", length(items[idx[0]]))
                continue
            half = len(idx) // 2
            log.warning("out of memory on a batch of %d (longest %d tokens): splitting it", len(idx),
                        max(length(items[i]) for i in idx))
            stack += [idx[half:], idx[:half]]
            continue
        for i, reply in zip(idx, replies):
            out[i] = reply
    return out


def free_cuda_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------- run

def new_record(u: Unit, key: str, judge: str) -> dict[str, Any]:
    rec = {"key": key, "mode": u.mode, "prompt_version": PROMPT_VERSION, "judge": judge, "id": u.item["id"],
           "task": u.item["task"], "lang": u.item["lang"], "models": list(u.models), "time": time.time()}
    if u.pair:
        rec["pair"] = list(u.pair)
    return rec


def append_records(out_path: Path, records: list[dict[str, Any]]) -> None:
    with open(out_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_units(units: list[Unit], backend: Callable[[Sequence[str]], list[str | None]], judge: str, out_path: Path,
              done: dict[str, list[dict[str, Any]]], chunk: int = 16) -> dict[str, int]:
    """Judges the units not judged yet, appending each chunk's records to out_path as soon as it is ready.

    `done` holds the final records, by key (answered_records). A key covers the judge and the judge prompt, which
    shows the answers but no model names, so models (or pairs) that gave the same reply to a prompt share it. A
    unit with a record under its key in its own slot (slot_of) is skipped. One whose key has records only in other
    slots gets a copy of one (parsed first, then newest, as latest picks), marked reused_from, and the judge is not
    asked: it would see the same prompt.
    (Skipping those instead would leave the model with no judgment for that prompt.)"""
    counts = {"total": len(units), "skipped": 0, "reused": 0, "judged": 0, "empty": 0, "unparsed": 0,
              "out_of_memory": 0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    todo: list[Unit] = []
    reused: list[dict[str, Any]] = []
    for u in units:
        key = unit_key(u, judge)
        have = done.get(key, [])
        here = slot_of(u.models, u.pair, u.item["id"])
        if any(slot_of(r["models"], r.get("pair"), r["id"]) == here for r in have):
            counts["skipped"] += 1
        elif have:
            src = max(have, key=lambda r: (verdict(r) is not None, r.get("time", 0.0)))
            rec = new_record(u, key, judge)
            rec.update(raw=src["raw"], parsed=verdict(src),
                       reused_from={k: src[k] for k in ("models", "pair", "id", "time") if k in src})
            if src.get("empty"):
                rec["empty"] = True
            reused.append(rec)
        else:
            todo.append(u)
    if reused:
        append_records(out_path, reused)
        counts["reused"] = len(reused)
        log.info("%d judgments reused: the same judge prompt was judged for another model, pair or prompt id",
                 len(reused))
    t0 = time.perf_counter()
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        records: list[dict[str, Any]] = []
        to_ask = []
        for u in part:
            rec = new_record(u, unit_key(u, judge), judge)
            if u.mode == "pointwise" and not u.answers[0].strip():
                rec.update(empty=True, raw="", parsed={**{c: 1 for c in CRITERIA}, "hallucination": False,
                                                       "overall": 1.0})
                counts["empty"] += 1
            else:
                to_ask.append((u, rec))
            records.append(rec)
        replies = backend([u.prompt for u, _ in to_ask]) if to_ask else []
        for (u, rec), raw in zip(to_ask, replies):
            if raw is None:
                rec.update(raw=None, parsed=None, error="out of memory")
                counts["out_of_memory"] += 1
                continue
            rec["raw"] = raw
            rec["parsed"] = parse_pointwise(raw) if u.mode == "pointwise" else parse_pairwise(raw)
            counts["judged"] += 1
            counts["unparsed"] += rec["parsed"] is None
        append_records(out_path, records)
        log.info("%d/%d judged (%.0f s); %d unparsed, %d out of memory so far", min(start + chunk, len(todo)),
                 len(todo), time.perf_counter() - t0, counts["unparsed"], counts["out_of_memory"])
    return counts


def parse_pairs(values: Iterable[str]) -> list[tuple[str, str]]:
    pairs = []
    for v in values:
        a, sep, b = v.partition(":")
        if not sep or not a or not b or a == b:
            raise SystemExit(f"bad pair {v!r}; expected first:second, e.g. cpt-sft:sft-direct")
        pairs.append((a, b))
    return pairs


def cmd_run(args: argparse.Namespace, backend: Callable[[Sequence[str]], list[str | None]] | None = None) -> dict[str, int]:
    prompts = {p["id"]: p for p in read_jsonl(args.prompts)}
    if args.limit is not None:
        prompts = dict(list(prompts.items())[:args.limit])
    if args.mode == "pointwise":
        if not args.models:
            raise SystemExit("--mode pointwise needs --models")
        gens = {m: load_generations(args.generations, m, prompts) for m in args.models}
        units = pointwise_units(prompts, gens)
    else:
        if not args.pairs:
            raise SystemExit("--mode pairwise needs --pairs")
        pairs = parse_pairs(args.pairs)
        gens = {m: load_generations(args.generations, m, prompts) for pair in pairs for m in pair}
        units = pairwise_units(prompts, gens, pairs)
    i, n = (int(x) for x in args.shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"bad --shard {args.shard}; expected i/n with 0 <= i < n")
    units = shard_of(units, (i, n))
    judge = judge_id(args.judge_model, args.judge_revision, args.quant, args.compute)
    if backend is None:
        # before CUDA starts: lets the allocator grow segments instead of failing on fragmentation
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        loaded: list[TransformersJudge] = []

        def load_on_first_call(prompts: Sequence[str]) -> list[str | None]:   # a run with nothing to ask loads nothing
            if not loaded:
                loaded.append(TransformersJudge(args.judge_model, args.judge_revision, args.quant, args.compute,
                                                args.max_new_tokens, args.batch_size, args.cpu))
            return loaded[0](prompts)

        backend = load_on_first_call
    suffix = f".shard{i}of{n}" if n > 1 else ""
    counts = run_units(units, backend, judge, args.out_dir / f"{args.mode}{suffix}.jsonl",
                       answered_records(args.out_dir, args.mode))
    log.info("%s: %s", args.mode, counts)
    return counts


# ---------------------------------------------------------------- summarize

def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0) -> list[float] | None:
    """95% percentile bootstrap interval of the mean, over items."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)]


def sign_test(wins: int, losses: int) -> float | None:
    """Two-sided exact binomial test of wins vs losses (ties left out), p = 0.5."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


@lru_cache(maxsize=None)
def factual_ids(prompts: Path = PROMPTS_FILE) -> frozenset[str]:
    """The ids of the evaluation's factual questions (source.kind "factual": nine facts, each asked in both
    languages)."""
    return frozenset(item["id"] for item in read_jsonl(prompts) if item.get("source", {}).get("kind") == "factual")


def cell_keys(rec: dict[str, Any]) -> list[str]:
    """The cells a judgment counts in: all, its task, its language, both; and "factual" (the factual questions) or
    "other" (every other prompt), alone and by language. SFT mix v5 teaches the nine facts of the factual questions
    in other wordings, so its models are also compared on the prompts that no training data answers ("other")."""
    part = "factual" if rec["id"] in factual_ids() else "other"
    return ["all", rec["task"], rec["lang"], f"{rec['task']}/{rec['lang']}", part, f"{part}/{rec['lang']}"]


def latest(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One judgment per model (or ordered pair) and prompt: the newest parsed one, else the newest. Regenerated
    replies get new judgments under new keys, and their old judgments stay in the files; this drops them."""
    best: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in records:
        slot = (r["mode"], *slot_of(r["models"], r.get("pair"), r["id"]))
        old = best.get(slot)
        rank = (r.get("parsed") is not None, r.get("time", 0.0))
        if old is None or rank >= (old.get("parsed") is not None, old.get("time", 0.0)):
            best[slot] = r
    return list(best.values())


def summarize_pointwise(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in records:
        for cell in cell_keys(r):
            groups.setdefault(r["models"][0], {}).setdefault(cell, []).append(r)
    out: dict[str, Any] = {}
    for model, cells in sorted(groups.items()):
        out[model] = {}
        for cell, rows in cells.items():
            ok = [r["parsed"] for r in rows if r["parsed"] is not None]
            entry: dict[str, Any] = {"n": len(rows), "unparsed": len(rows) - len(ok),
                                     "empty": sum(bool(r.get("empty")) for r in rows)}
            for name in (*CRITERIA, "overall"):
                entry[name] = round(statistics.fmean(p[name] for p in ok), 4) if ok else None
            entry["overall_ci95"] = bootstrap_ci([p["overall"] for p in ok])
            entry["hallucination_rate"] = round(sum(p["hallucination"] for p in ok) / len(ok), 4) if ok else None
            out[model][cell] = entry
    return out


def summarize_pairwise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per pair (first, second) and item: +1 for each order the first wins, -1 for each it loses."""
    items: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in records:
        pair = tuple(r["pair"])
        item = items.setdefault(pair, {}).setdefault(r["id"], {"task": r["task"], "lang": r["lang"], "verdicts": []})
        verdict = r["parsed"]
        if verdict is None:
            continue
        winner = None if verdict == "tie" else (r["models"][0] if verdict == "A" else r["models"][1])
        item["verdicts"].append(0 if winner is None else (1 if winner == pair[0] else -1))
    out: dict[str, Any] = {}
    for (a, b), by_item in sorted(items.items()):
        cells: dict[str, dict[str, Any]] = {}
        for iid, it in by_item.items():
            v = it["verdicts"]
            rec = {"id": iid, "task": it["task"], "lang": it["lang"]}
            for cell in cell_keys(rec):
                c = cells.setdefault(cell, {"items": 0, "wins": 0, "ties": 0, "losses": 0, "incomplete": 0,
                                            "orders_agree": 0})
                c["items"] += 1
                if len(v) < 2:
                    c["incomplete"] += 1
                    continue
                score = sum(v)
                c["wins" if score > 0 else "losses" if score < 0 else "ties"] += 1
                c["orders_agree"] += v[0] == v[1]
        for c in cells.values():
            complete = c["items"] - c["incomplete"]
            c["win_rate"] = round(c["wins"] / complete, 4) if complete else None
            c["order_agreement_rate"] = round(c["orders_agree"] / complete, 4) if complete else None
            c["sign_test_p"] = sign_test(c["wins"], c["losses"])
        out[f"{a} vs {b}"] = {"first": a, "second": b, "cells": cells}
    return out


def load_judgments(out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None, str | None]:
    """The judgments in out_dir as the summary counts them: (pointwise, pairwise, judge, prompt version). Each
    verdict is parsed again from its stored reply, so a parser fix applies to judgments already made; records with
    no reply (empty answers, out of memory) keep theirs. Then one judgment per model (or ordered pair) and prompt."""
    point = [r for p in sorted(out_dir.glob("pointwise*.jsonl")) for r in read_jsonl(p)]
    pair = [r for p in sorted(out_dir.glob("pairwise*.jsonl")) for r in read_jsonl(p)]
    judges = sorted({r["judge"] for r in point + pair})
    versions = sorted({r["prompt_version"] for r in point + pair})
    if len(judges) > 1 or len(versions) > 1:
        raise SystemExit(f"{out_dir} mixes judges {judges} or prompt versions {versions}; keep one per folder")
    for r in point + pair:
        r["parsed"] = verdict(r)
    return (latest(point), latest(pair), judges[0] if judges else None, versions[0] if versions else None)


def summary(out_dir: Path) -> dict[str, Any]:
    point, pair, judge_id, version = load_judgments(out_dir)
    return {"judge": judge_id, "prompt_version": version,
            "criteria": list(CRITERIA), "scale": "1-5; overall = mean of the three criteria",
            "cells": "all, task, language, task/language; factual: the factual questions (source.kind in "
                     f"eval/prompts.jsonl, {len(factual_ids())} prompts); other: every other prompt",
            "pointwise": summarize_pointwise(point), "pairwise": summarize_pairwise(pair)}


def cmd_summarize(args: argparse.Namespace) -> dict[str, Any]:
    from train.runinfo import write_json
    result = summary(args.out_dir)
    write_json(args.summary, result)
    for model, cells in result["pointwise"].items():
        a = cells["all"]
        print(f"{model}: overall {a['overall']} {a['overall_ci95']} (n {a['n']}, unparsed {a['unparsed']}), "
              f"hallucination {a['hallucination_rate']}")
    for name, p in result["pairwise"].items():
        c = p["cells"]["all"]
        print(f"{name}: {c['wins']} wins, {c['ties']} ties, {c['losses']} losses; sign test p {c['sign_test_p']}; "
              f"orders agree {c['order_agreement_rate']}")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "summarize"):
        s = sub.add_parser(name, formatter_class=argparse.RawDescriptionHelpFormatter)
        s.add_argument("--out-dir", type=Path, default=ROOT / "results" / "judge", help="judgment JSONL files")
        if name == "summarize":
            s.add_argument("--summary", type=Path, default=ROOT / "results" / "judge_scores.json")
            continue
        s.add_argument("--mode", choices=["pointwise", "pairwise"], required=True)
        s.add_argument("--models", nargs="+", help="pointwise: generation files to judge (results/generations/<name>)")
        s.add_argument("--pairs", nargs="+", help="pairwise: first:second, e.g. cpt-sft:sft-direct")
        s.add_argument("--generations", type=Path, default=ROOT / "results" / "generations")
        s.add_argument("--prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl")
        s.add_argument("--judge-model", default=JUDGE_MODEL)
        s.add_argument("--judge-revision", default=JUDGE_REVISION, help="'' for none (a local folder)")
        s.add_argument("--quant", choices=["4bit", "none"], default="4bit")
        s.add_argument("--compute", choices=["fp32", "fp16", "bf16"], default="fp32")
        s.add_argument("--max-new-tokens", type=int, default=320)
        s.add_argument("--batch-size", type=int, default=4)
        s.add_argument("--shard", default="0/1", help="i/n: judge every n-th unit from the i-th (one process per GPU)")
        s.add_argument("--limit", type=int, help="first N prompts only (smoke tests)")
        s.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)
    if args.command == "run":
        args.judge_revision = args.judge_revision or None
    return args


def main(argv: list[str] | None = None, backend: Callable[[Sequence[str]], list[str | None]] | None = None) -> Any:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return cmd_run(args, backend) if args.command == "run" else cmd_summarize(args)


if __name__ == "__main__":
    main()
