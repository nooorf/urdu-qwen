"""Step 9: each model's replies to the eval prompts (eval/prompts.jsonl), with fixed decoding settings.

    python eval/generate.py --models base instruct sft-direct cpt-sft
    python eval/generate.py --models cpt-sft=/kaggle/input/urdu-qwen-runs/cpt-sft/merged --out-dir /kaggle/working/results/generations

Prompting: the prompt is the single user turn, in each model's own chat template with the template's default system
prompt. For base, sft-direct and cpt-sft (Qwen2.5-0.5B's tokenizer) that is "You are a helpful assistant."; for
Qwen2.5-0.5B-Instruct its own default ("You are Qwen, created by Alibaba Cloud. ..."), so each model is prompted the
way it was trained. The base model has no chat training: it gets the same ChatML prompt, as a reference point.

Decoding, the same for every model: greedy (one deterministic reply per prompt), repetition penalty 1.1 (the value
Qwen2.5-0.5B-Instruct ships with; without it greedy decoding of a 0.5B model loops), at most 512 new tokens, stop at
<|im_end|> or <|endoftext|>. One prompt at a time: transformers' repetition penalty also counts padding, and the pad
token is <|endoftext|>, so batching would make a reply depend on its batch.

Writes <out-dir>/<model>.jsonl (one line per prompt, in prompts.jsonl order: id, task, lang, output, new_tokens,
finish = stop | length) and <model>.meta.json (model, system prompt, decoding settings, prompts sha256, versions).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.models import DTYPES, device, load, resolve, run_info  # noqa: E402
from train.sft import default_system_prompt  # noqa: E402

log = logging.getLogger("generate")

DECODING = {"do_sample": False, "repetition_penalty": 1.1, "max_new_tokens": 512}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="model IDs or name=path[@revision] (eval/models.py)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="where trained runs are (<name>/merged)")
    p.add_argument("--prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "generations")
    p.add_argument("--max-new-tokens", type=int, default=DECODING["max_new_tokens"])
    p.add_argument("--limit", type=int, help="first N prompts only (smoke tests)")
    p.add_argument("--overwrite", action="store_true", help="regenerate a model whose results file exists")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--dtype", choices=DTYPES, default="auto",
                   help="auto: bf16 on GPUs with native bf16, else fp32 (session5 ran fp32 on the T4)")
    return p.parse_args(argv)


def read_prompts(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit is not None else rows


def stop_ids(tokenizer: Any) -> list[int]:
    """<|im_end|> and <|endoftext|> by name: Instruct's eos_token is <|im_end|>, the base tokenizer's <|endoftext|>."""
    ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    return [i for i in dict.fromkeys(ids) if i is not None and i != tokenizer.unk_token_id]


def generate_one(model: Any, tokenizer: Any, prompt: str, decoding: dict[str, Any], stops: list[int],
                 dev: str) -> dict[str, Any]:
    import torch
    enc = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                        tokenize=True, return_dict=True, return_tensors="pt")
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, **decoding, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id,
                             top_p=None, top_k=None, temperature=None)
    new = out[0, enc["input_ids"].shape[1]:].tolist()
    stopped = bool(new) and new[-1] in stops
    if stopped:
        new = new[:-1]
    return {"output": tokenizer.decode(new, skip_special_tokens=True).strip(), "new_tokens": len(new),
            "prompt_tokens": int(enc["input_ids"].shape[1]), "finish": "stop" if stopped else "length"}


def main(argv: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from transformers import set_seed
    from train.runinfo import environment, write_json
    prompts = read_prompts(args.prompts, args.limit)
    prompts_sha = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    decoding = {**DECODING, "max_new_tokens": args.max_new_tokens}
    dev = device(args.cpu)
    results = {}
    for spec in [resolve(m, args.runs_dir) for m in args.models]:
        out = args.out_dir / f"{spec.name}.jsonl"
        if out.exists() and not args.overwrite:
            log.info("%s exists; skipping %s (--overwrite to regenerate)", out, spec.name)
            continue
        set_seed(0)
        model, tokenizer = load(spec, args.cpu, args.dtype)
        stops = stop_ids(tokenizer)
        rows, t0 = [], time.perf_counter()
        for i, item in enumerate(prompts, 1):
            r = generate_one(model, tokenizer, item["prompt"], decoding, stops, dev)
            rows.append({"id": item["id"], "task": item["task"], "lang": item["lang"], **r})
            if i % 12 == 0:
                log.info("%s: %d/%d prompts", spec.name, i, len(prompts))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        meta = {"model": run_info(spec, model), "system_prompt": default_system_prompt(tokenizer), "decoding": decoding,
                "stop_token_ids": stops, "prompts": {"file": str(args.prompts.name), "sha256": prompts_sha,
                                                     "n": len(prompts), "limit": args.limit},
                "finish": {k: sum(r["finish"] == k for r in rows) for k in ("stop", "length")},
                "seconds": round(time.perf_counter() - t0, 1), "environment": environment()}
        write_json(args.out_dir / f"{spec.name}.meta.json", meta)
        log.info("%s: %d replies, %d hit the token limit", spec.name, len(rows), meta["finish"]["length"])
        results[spec.name] = rows
        del model
    return results


if __name__ == "__main__":
    main()
