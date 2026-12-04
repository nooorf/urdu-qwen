"""Step 4: continual pre-training (next-token prediction) of Qwen2.5-0.5B on one CPT mix, LoRA or full.

    python train/cpt.py --mix u75                                        # data/cpt/u75/train.bin -> runs/cpt-u75/
    python train/cpt.py --mix u75 --max-steps 30 --run-name bench-u75    # throughput benchmark (Kaggle)
    accelerate launch --num_processes 2 train/cpt.py --mix u75           # 2 GPUs (Kaggle T4 x2), same global batch
    python train/cpt.py --mix u75 --resume                               # continue from the last checkpoint

One epoch over the mix's fixed-length blocks. The global batch is fixed in tokens (--global-batch-tokens),
so gradient accumulation adapts to the number of GPUs and the micro-batch, and every Q1 run takes the
same optimizer steps on the same number of tokens.

Validation: Urdu (A1 val.txt) and English (FineWeb val) loss, on the first --val-blocks blocks of each,
at step 0 (the base model) and every --eval-every steps; reported as eval_ur_loss / eval_en_loss and
their perplexities.

Writes runs/<run-name>/:
    config.json     arguments, derived settings, data sha256, versions, GPU, git commit
    log.jsonl       every training and eval log line as it happens (the loss curves)
    metrics.json    final losses, perplexities, tokens seen, training throughput, peak GPU memory
    final/          the LoRA adapter (or, with --mode full, the whole model in bf16)
    merged/         with --merge: base + adapter merged, bf16, loadable without peft (SFT starts from it)
    checkpoint-*/   Trainer checkpoints for --resume (the last --save-total-limit)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from train.data import PackedBlocks  # noqa: E402
from train.runinfo import JsonlLogger, environment, pick_precision, write_json  # noqa: E402

log = logging.getLogger("cpt")

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
BASE_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cpt")
    d.add_argument("--mix", default="u75", help="subfolder of --data-dir holding train.bin")
    d.add_argument("--train-bin", type=Path, help="overrides <data-dir>/<mix>/train.bin")
    d.add_argument("--val-ur", type=Path, help="default <data-dir>/heldout/val_ur.bin")
    d.add_argument("--val-en", type=Path, help="default <data-dir>/heldout/val_en.bin")
    d.add_argument("--val-blocks", type=int, default=200, help="blocks of each val stream per evaluation")
    m = p.add_argument_group("model")
    m.add_argument("--model", default=BASE_MODEL, help="hub id or local folder")
    m.add_argument("--revision", default=BASE_REVISION, help="hub revision ('' for a local folder)")
    m.add_argument("--mode", choices=["lora", "full"], default="lora")
    m.add_argument("--lora-r", type=int, default=64)
    m.add_argument("--lora-alpha", type=int, default=128)
    m.add_argument("--lora-dropout", type=float, default=0.05)
    m.add_argument("--lora-targets", nargs="+", default=LORA_TARGETS)
    o = p.add_argument_group("optimization")
    o.add_argument("--seq-len", type=int, default=1024)
    o.add_argument("--global-batch-tokens", type=int, default=65_536, help="tokens per optimizer step, all GPUs")
    o.add_argument("--micro-batch", type=int, default=4,
                   help="sequences per GPU per forward pass (8 runs out of memory on a 16 GB T4: the 152k-word logits)")
    o.add_argument("--lr", type=float, help="default 2e-4 (lora) or 2e-5 (full)")
    o.add_argument("--warmup-frac", type=float, default=0.03)
    o.add_argument("--weight-decay", type=float, default=0.0)
    o.add_argument("--max-steps", type=int, default=-1, help="stop early (benchmarks, smoke tests)")
    o.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    o.add_argument("--no-grad-checkpointing", action="store_true")
    o.add_argument("--seed", type=int, default=1337)
    r = p.add_argument_group("run")
    r.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    r.add_argument("--run-name", help="default cpt-<mix>")
    r.add_argument("--eval-every", type=int, default=50)
    r.add_argument("--save-every", type=int, default=100)
    r.add_argument("--save-total-limit", type=int, default=2)
    r.add_argument("--logging-steps", type=int, default=5)
    r.add_argument("--num-workers", type=int, default=2)
    r.add_argument("--merge", action="store_true", help="also save base + adapter merged (LoRA only)")
    r.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the run folder")
    r.add_argument("--cpu", action="store_true", help="force CPU (smoke tests)")
    args = p.parse_args(argv)
    args.run_name = args.run_name or f"cpt-{args.mix}"
    args.train_bin = args.train_bin or args.data_dir / args.mix / "train.bin"
    args.val_ur = args.val_ur or args.data_dir / "heldout" / "val_ur.bin"
    args.val_en = args.val_en or args.data_dir / "heldout" / "val_en.bin"
    args.lr = args.lr if args.lr is not None else (2e-4 if args.mode == "lora" else 2e-5)
    return args


def grad_accumulation(global_batch_tokens: int, micro_batch: int, seq_len: int, world_size: int) -> int:
    per_pass = micro_batch * seq_len * world_size
    if global_batch_tokens % per_pass:
        raise SystemExit(f"--global-batch-tokens {global_batch_tokens} is not a multiple of micro-batch x seq-len x "
                         f"GPUs = {micro_batch} x {seq_len} x {world_size} = {per_pass}")
    return global_batch_tokens // per_pass


def data_manifest_entry(data_dir: Path, mix: str) -> dict[str, Any] | None:
    path = data_dir / "manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entry = manifest.get("mixes", {}).get(mix)
    return {"manifest_created_utc": manifest.get("created_utc"), "budget": manifest.get("budget"),
            "mix": entry, "heldout": {k: v.get("sha256") for k, v in manifest.get("heldout", {}).items()}}


def load_model(args: argparse.Namespace) -> tuple[Any, dict[str, int]]:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision or None, dtype=torch.float32,
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha,
                                                 lora_dropout=args.lora_dropout, target_modules=args.lora_targets,
                                                 bias="none"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, {"trainable": trainable, "total": total}


def last_checkpoint(run_dir: Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint
    return get_last_checkpoint(str(run_dir)) if run_dir.exists() else None


def checkpoint_step(checkpoint: str) -> int:
    state = json.loads((Path(checkpoint) / "trainer_state.json").read_text(encoding="utf-8"))
    return int(state["global_step"])


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

    run_dir = args.out_dir / args.run_name
    if (run_dir / "final").exists() and not args.resume:
        raise SystemExit(f"{run_dir}/final exists; choose another --run-name or delete the run")
    resume_from = last_checkpoint(run_dir) if args.resume else None
    if args.resume and resume_from is None:
        log.warning("--resume: no checkpoint in %s, starting from scratch", run_dir)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = grad_accumulation(args.global_batch_tokens, args.micro_batch, args.seq_len, world)
    precision = "fp32" if args.cpu else pick_precision(args.precision)
    set_seed(args.seed)

    train_ds = PackedBlocks(args.train_bin, args.seq_len)
    eval_ds = {"ur": PackedBlocks(args.val_ur, args.seq_len, args.val_blocks),
               "en": PackedBlocks(args.val_en, args.seq_len, args.val_blocks)}
    steps_per_epoch = (len(train_ds) // (args.micro_batch * world)) // accum
    total_steps = min(steps_per_epoch, args.max_steps) if args.max_steps > 0 else steps_per_epoch
    if total_steps < 1:
        raise SystemExit(f"{len(train_ds)} blocks are less than one optimizer step")
    warmup = math.ceil(args.warmup_frac * total_steps)
    resumed_step = checkpoint_step(resume_from) if resume_from else 0
    finished = resumed_step >= total_steps   # e.g. a session that died while saving final/

    model, params = load_model(args)
    config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "derived": {"world_size": world, "grad_accumulation": accum, "precision": precision,
                    "train_blocks": len(train_ds), "train_tokens_in_blocks": train_ds.n_tokens,
                    "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "warmup_steps": warmup,
                    "tokens_per_step": args.global_batch_tokens, "val_tokens": {k: v.n_tokens for k, v in eval_ds.items()},
                    "parameters": params},
        "data": data_manifest_entry(args.data_dir, args.mix),
        "environment": environment(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / ("config.json" if resume_from is None else "config.resume.json"), config)
    log.info("run %s: %d steps x %s tokens, accumulation %d, %s, trainable %s of %s parameters", args.run_name,
             total_steps, f"{args.global_batch_tokens:,}", accum, precision, f"{params['trainable']:,}", f"{params['total']:,}")

    targs = TrainingArguments(
        output_dir=str(run_dir), run_name=args.run_name, seed=args.seed, data_seed=args.seed,
        num_train_epochs=1, max_steps=total_steps,
        per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=warmup, weight_decay=args.weight_decay,
        max_grad_norm=1.0, optim="adamw_torch",
        fp16=precision == "fp16", bf16=precision == "bf16",
        activation_checkpointing=not args.no_grad_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=args.eval_every, eval_on_start=resume_from is None,
        logging_strategy="steps", logging_steps=args.logging_steps, logging_first_step=True,
        save_strategy="steps", save_steps=args.save_every, save_total_limit=args.save_total_limit,
        report_to="none", dataloader_num_workers=0 if args.cpu else args.num_workers,
        ddp_find_unused_parameters=False if world > 1 else None,
        include_num_input_tokens_seen=True, use_cpu=args.cpu, disable_tqdm=False,
    )
    logger = JsonlLogger(run_dir / "log.jsonl", args.global_batch_tokens)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=default_data_collator, callbacks=[logger])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if finished:
        # Trainer.train would take one step past max_steps when resumed at the end, so load the weights instead.
        from transformers import TrainerState
        log.info("%s already reached step %d of %d: loading it, no training", resume_from, resumed_step, total_steps)
        trainer._load_from_checkpoint(resume_from)
        trainer.state = TrainerState.load_from_json(str(Path(resume_from) / "trainer_state.json"))
        result = None
    else:
        result = trainer.train(resume_from_checkpoint=resume_from)
    final_eval = trainer.evaluate()

    metrics: dict[str, Any] = {
        "run": args.run_name, "mix": args.mix, "steps": trainer.state.global_step,
        "train_tokens": trainer.state.global_step * args.global_batch_tokens,
        "train_loss_mean": result.training_loss if result else None,
        "train_seconds_pure": round(logger.train_seconds, 1), "steps_timed": logger.steps_timed,
        "train_tokens_per_second": round(logger.steps_timed * args.global_batch_tokens / logger.train_seconds, 1)
        if logger.train_seconds else None,
        "runtime_seconds": result.metrics.get("train_runtime") if result else None,
        "resumed_from_step": resumed_step,
        "final_eval": {k: v for k, v in final_eval.items() if k.endswith("_loss")},
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
    }
    for key, value in list(metrics["final_eval"].items()):
        metrics["final_eval"][key.removesuffix("_loss") + "_ppl"] = math.exp(min(50.0, value))

    if trainer.is_world_process_zero():
        final = run_dir / "final"
        if args.mode == "lora":
            trainer.model.save_pretrained(final)
        else:
            trainer.model.to(torch.bfloat16).save_pretrained(final)
        if args.merge and args.mode == "lora":
            merged = trainer.model.merge_and_unload()
            merged.config.use_cache = True
            merged.to(torch.bfloat16).save_pretrained(run_dir / "merged")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision or None)
            for folder in ("final", "merged"):
                if (run_dir / folder).exists():
                    tok.save_pretrained(run_dir / folder)
        except OSError:
            log.warning("no tokenizer for %s; saved weights only", args.model)
        write_json(run_dir / "metrics.json", metrics)
        print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
