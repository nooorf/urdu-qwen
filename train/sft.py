"""Step 7: supervised fine-tuning (SFT) of a base or CPT model into a bilingual chat model, with TRL, LoRA or full.

    python train/sft.py                                                     # Qwen2.5-0.5B -> runs/sft-direct/ (Q2)
    python train/sft.py --model runs/cpt-u75/merged --run-name cpt-sft      # the chosen CPT checkpoint (Q2, final)
    accelerate launch --num_processes 2 train/sft.py ...                    # 2 GPUs (Kaggle T4 x2), same global batch
    python train/sft.py --max-steps 20 --run-name bench-sft                 # throughput benchmark
    python train/sft.py ... --resume                                        # continue from the last checkpoint

Data: data/sft/{train,val}.jsonl from prep/build_sft_data.py, one conversation per line ("messages" with user and
assistant turns, no system turn). Their sha256 must match data/sft/meta.json. Qwen's own chat template (ChatML) adds
its default system prompt, "You are a helpful assistant.", to every example: the same text Step 6 counted tokens
with, and the one evaluation and the demo use.

Loss on assistant turns only: TRL's assistant_only_loss with its training copy of the Qwen2.5 template, which marks
each reply and its closing <|im_end|> as {% generation %}, so the model learns when to stop. The training copy
renders the same token ids as Qwen's template.

ChatML tokens trained too (--train-tokens): in Qwen2.5-0.5B (base) the embedding rows of <|im_start|> and <|im_end|>
were never trained. <|im_end|>'s row points the same way as about 5,000 other untrained rows (cosine 1.0) and is
shorter than many of them, and the output layer is tied to the embeddings. LoRA on the projections cannot change
those rows, so a model that learned where a reply ends still ranks junk tokens such as "FilterWhere" above
<|im_end|> and never stops (session4, decisions.md). So these rows are trained as well (2 x 896 parameters):
the embedding matrix is trainable, but a gradient mask zeroes every other row, and with no weight decay Adam leaves a
row with zero gradient exactly as it was. The output layer is the same tensor, so TRL's fused loss trains the rows
on the output side too. (PEFT's trainable_token_indices would wrap lm_head, which TRL's fused loss does not
support.) The rows are saved as token_rows.safetensors in final/ and in each checkpoint (--resume restores them),
and merged/ holds them in its embeddings.

Nothing is truncated: an example longer than --max-length stops the
run (Step 6 already drops them).

Batches: --global-batch conversations per optimizer step, on all GPUs; gradient accumulation adapts to the number of
GPUs and the micro-batch. Batches are grouped by length to save padding (padding-free training needs flash
attention, which the T4 does not have). The loss is the mean over all trained tokens of the step.

Validation: loss on the Urdu and English halves of val.jsonl (eval_ur_loss, eval_en_loss, and perplexities), at
step 0 (the starting model) and every --eval-every steps.

Writes runs/<run-name>/:
    config.json     arguments, derived settings, data sha256 and token counts, starting model, versions, GPU, git
    log.jsonl       every training and eval log line as it happens (the loss curves)
    metrics.json    final losses, perplexities, tokens seen, throughput, peak GPU memory
    final/          the LoRA adapter and token_rows.safetensors (or, with --mode full, the whole model in bf16),
                    tokenizer, generation config
    merged/         with --merge: start model + adapter merged, bf16, loadable without peft
    checkpoint-*/   Trainer checkpoints for --resume (the last --save-total-limit)
"""

from __future__ import annotations

import argparse
import hashlib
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

from train.cpt import BASE_MODEL, BASE_REVISION, LORA_TARGETS, checkpoint_step, last_checkpoint, load_model  # noqa: E402
from train.runinfo import JsonlLogger, environment, pick_precision, write_json  # noqa: E402

log = logging.getLogger("sft")

LANGS = ("ur", "en")
TRAIN_TOKENS = ("<|im_start|>", "<|im_end|>")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sft", help="holds train.jsonl, val.jsonl, meta.json")
    d.add_argument("--max-length", type=int, default=1024, help="longest example in tokens; longer stops the run")
    d.add_argument("--limit", type=int, help="first N train examples only (smoke tests)")
    d.add_argument("--val-limit", type=int, help="first N val examples per language only")
    m = p.add_argument_group("model")
    m.add_argument("--model", default=BASE_MODEL, help="hub id, or a local folder such as runs/cpt-u75/merged")
    m.add_argument("--revision", help=f"hub revision; default {BASE_REVISION[:12]} for {BASE_MODEL}, none otherwise")
    m.add_argument("--mode", choices=["lora", "full"], default="lora")
    m.add_argument("--lora-r", type=int, default=64)
    m.add_argument("--lora-alpha", type=int, default=128)
    m.add_argument("--lora-dropout", type=float, default=0.05)
    m.add_argument("--lora-targets", nargs="+", default=LORA_TARGETS)
    m.add_argument("--train-tokens", nargs="*", default=list(TRAIN_TOKENS),
                   help="special tokens whose embedding rows LoRA also trains; give none for the plain adapter")
    o = p.add_argument_group("optimization")
    o.add_argument("--epochs", type=float, default=2.0)
    o.add_argument("--global-batch", type=int, default=64, help="conversations per optimizer step, all GPUs")
    o.add_argument("--micro-batch", type=int, default=4,
                   help="conversations per GPU per forward pass (8 risks running out of memory on a T4)")
    o.add_argument("--lr", type=float, help="default 2e-4 (lora) or 2e-5 (full)")
    o.add_argument("--warmup-frac", type=float, default=0.03)
    o.add_argument("--weight-decay", type=float, default=0.0)
    o.add_argument("--max-steps", type=int, default=-1, help="stop early (benchmarks, smoke tests)")
    o.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    o.add_argument("--no-grad-checkpointing", action="store_true")
    o.add_argument("--seed", type=int, default=1337)
    r = p.add_argument_group("run")
    r.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    r.add_argument("--run-name", default="sft-direct", help="sft-direct (from the base) or cpt-sft (from CPT)")
    r.add_argument("--eval-every", type=int, default=100)
    r.add_argument("--save-every", type=int, default=200)
    r.add_argument("--save-total-limit", type=int, default=2)
    r.add_argument("--logging-steps", type=int, default=10)
    r.add_argument("--num-workers", type=int, default=2)
    r.add_argument("--merge", action="store_true", help="also save start model + adapter merged (LoRA only)")
    r.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the run folder")
    r.add_argument("--cpu", action="store_true", help="force CPU (smoke tests)")
    args = p.parse_args(argv)
    if args.revision is None:
        args.revision = BASE_REVISION if args.model == BASE_MODEL else ""
    args.lr = args.lr if args.lr is not None else (2e-4 if args.mode == "lora" else 2e-5)
    return args


def grad_accumulation(global_batch: int, micro_batch: int, world_size: int) -> int:
    per_pass = micro_batch * world_size
    if global_batch % per_pass:
        raise SystemExit(f"--global-batch {global_batch} is not a multiple of micro-batch x GPUs = "
                         f"{micro_batch} x {world_size} = {per_pass}")
    return global_batch // per_pass


def steps_per_epoch(n_examples: int, micro_batch: int, world_size: int, accum: int) -> int:
    """Optimizer steps in one epoch, as the Trainer counts them: every example is used, so the last micro-batch
    may be short, and the last step may accumulate fewer micro-batches. The loss is a mean over trained tokens,
    so a short step is not weighted up."""
    batches = math.ceil(n_examples / (micro_batch * world_size))
    return math.ceil(batches / accum)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_data(data_dir: Path) -> dict[str, Any]:
    """sha256 of train.jsonl and val.jsonl, checked against the builder's meta.json when there is one."""
    files = {name: sha256_file(data_dir / name) for name in ("train.jsonl", "val.jsonl")}
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        log.warning("%s missing: the SFT data's provenance is not checked", meta_path)
        return {"sha256": files, "meta": None}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for name, digest in files.items():
        expected = meta.get("files", {}).get(name, {}).get("sha256")
        if expected != digest:
            raise SystemExit(f"{data_dir / name}: sha256 {digest[:12]} does not match meta.json ({str(expected)[:12]})")
    if not meta.get("final"):
        raise SystemExit(f"{meta_path}: not a final build (test builds skip decontamination); rebuild without "
                         "--allow-no-eval / --allow-missing-heldout")
    if skipped := meta.get("decontamination", {}).get("heldout", {}).get("skipped"):
        log.warning("%s: built without the held-out check against %s (%s)", meta_path, ", ".join(skipped["files"]),
                    skipped["reason"])
    return {"sha256": files, "meta": {k: meta.get(k) for k in ("created_utc", "totals", "decontamination")}}


def load_split(path: Path, limit: int | None = None) -> Any:
    from datasets import load_dataset
    ds = load_dataset("json", data_files=str(path), split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def by_language(ds: Any, limit: int | None = None) -> dict[str, Any]:
    out = {}
    for lang in LANGS:
        part = ds.filter(lambda ex, lang=lang: ex["lang"] == lang)
        if limit is not None:
            part = part.select(range(min(limit, len(part))))
        if len(part):
            out[lang] = part.select_columns(["messages"])
    return out


def token_stats(ds: Any, max_length: int, name: str) -> dict[str, Any]:
    """Counts over a dataset SFTTrainer has prepared (input_ids, and labels that are -100 outside the assistant
    turns); refuses examples that are too long or have nothing to train on."""
    lengths = [len(x) for x in ds["input_ids"]]
    trained = [sum(t != -100 for t in x) for x in ds["labels"]]
    too_long = sum(n > max_length for n in lengths)
    if too_long:
        raise SystemExit(f"{name}: {too_long} examples longer than --max-length {max_length} (longest {max(lengths)}); "
                         "they would be truncated. Rebuild the SFT data or raise --max-length")
    if min(trained) == 0:
        raise SystemExit(f"{name}: {trained.count(0)} examples have no assistant tokens to train on")
    s = sorted(lengths)
    return {"examples": len(lengths), "tokens": sum(lengths), "trained_tokens": sum(trained),
            "length_p50": s[len(s) // 2], "length_max": s[-1]}


def start_model_info(model: str, revision: str) -> dict[str, Any]:
    """What SFT starts from. For a CPT run's merged/ folder, also that run's name and final metrics."""
    info: dict[str, Any] = {"model": model, "revision": revision or None}
    parent_metrics = Path(model).parent / "metrics.json"
    if Path(model).is_dir() and parent_metrics.exists():
        metrics = json.loads(parent_metrics.read_text(encoding="utf-8"))
        info["cpt_run"] = metrics.get("run")
        info["cpt_final_eval"] = metrics.get("final_eval")
        info["cpt_train_tokens"] = metrics.get("train_tokens")
    return info


def default_system_prompt(tokenizer: Any) -> str | None:
    """The system prompt the chat template adds when a conversation has none."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False)
    head = "<|im_start|>system\n"
    return text[len(head):text.index("<|im_end|>")] if text.startswith(head) else None


def stop_ids(tokenizer: Any) -> list[int]:
    """Generation stops at <|im_end|> (end of an assistant turn) or <|endoftext|>."""
    ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    return [i for i in dict.fromkeys(ids) if i is not None and i != tokenizer.unk_token_id]


def token_ids(tokenizer: Any, tokens: list[str]) -> dict[str, int]:
    """Each token's id; it must be a single known token of the vocabulary."""
    ids = {}
    for tok in tokens:
        i = tokenizer.convert_tokens_to_ids(tok)
        if i is None or (tokenizer.unk_token_id is not None and i == tokenizer.unk_token_id) \
                or tokenizer.convert_ids_to_tokens(i) != tok:
            raise SystemExit(f"--train-tokens: {tok!r} is not a single token of this tokenizer")
        ids[tok] = i
    return ids


ROWS_FILE = "token_rows.safetensors"


class TokenRows:
    """Trains only some rows of the (tied) input embedding: the whole matrix requires grad, and a gradient hook zeroes
    every other row before the gradient is accumulated (and, with DDP, reduced). Saved and loaded as
    token_rows.safetensors: ids and the trained rows."""

    def __init__(self, model: Any, ids: list[int]) -> None:
        self.weight = model.get_input_embeddings().weight
        out = model.get_output_embeddings()
        self.tied = out is not None and out.weight is self.weight
        if not self.tied:
            raise SystemExit("--train-tokens expects tied input and output embeddings (Qwen2.5-0.5B)")
        self.ids = torch.tensor(sorted(set(ids)), dtype=torch.long)
        self.mask = torch.zeros(self.weight.shape[0], 1, dtype=self.weight.dtype)
        self.mask[self.ids] = 1.0
        self.weight.requires_grad_(True)
        self.weight.register_hook(self._masked)
        self.size = len(self.ids) * self.weight.shape[1]

    def _masked(self, grad: torch.Tensor) -> torch.Tensor:
        if self.mask.device != grad.device or self.mask.dtype != grad.dtype:
            self.mask = self.mask.to(device=grad.device, dtype=grad.dtype)
        return grad * self.mask

    def rows(self) -> torch.Tensor:
        return self.weight.detach()[self.ids.to(self.weight.device)].float().cpu().contiguous()

    def save(self, folder: Path) -> None:
        from safetensors.torch import save_file
        folder.mkdir(parents=True, exist_ok=True)
        save_file({"ids": self.ids.clone(), "rows": self.rows()}, str(folder / ROWS_FILE))

    def load(self, folder: Path) -> None:
        from safetensors.torch import load_file
        path = folder / ROWS_FILE
        if not path.exists():
            raise SystemExit(f"{path} is missing: this checkpoint was not trained with --train-tokens")
        data = load_file(str(path))
        if not torch.equal(data["ids"], self.ids):
            raise SystemExit(f"{path} holds token ids {data['ids'].tolist()}, not {self.ids.tolist()}")
        with torch.no_grad():
            self.weight[self.ids.to(self.weight.device)] = data["rows"].to(self.weight.device, self.weight.dtype)
        log.info("loaded the trained rows of token ids %s from %s", self.ids.tolist(), path)


def rows_callback(rows: TokenRows) -> Any:
    """Writes the trained rows into each checkpoint folder, next to the adapter the Trainer saves there."""
    from transformers import TrainerCallback

    class SaveRows(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if state.is_world_process_zero:
                rows.save(Path(args.output_dir) / f"checkpoint-{state.global_step}")

    return SaveRows()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from transformers import AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    run_dir = args.out_dir / args.run_name
    if (run_dir / "final").exists() and not args.resume:
        raise SystemExit(f"{run_dir}/final exists; choose another --run-name or delete the run")
    resume_from = last_checkpoint(run_dir) if args.resume else None
    if args.resume and resume_from is None:
        log.warning("--resume: no checkpoint in %s, starting from scratch", run_dir)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = grad_accumulation(args.global_batch, args.micro_batch, world)
    precision = "fp32" if args.cpu else pick_precision(args.precision)
    set_seed(args.seed)

    data = check_data(args.data_dir)
    train_raw = load_split(args.data_dir / "train.jsonl", args.limit).select_columns(["messages"])
    eval_raw = by_language(load_split(args.data_dir / "val.jsonl"), args.val_limit)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision or None)
    model, params = load_model(args)
    train_tokens = token_ids(tokenizer, args.train_tokens) if args.mode == "lora" else {}
    rows = TokenRows(model, list(train_tokens.values())) if train_tokens else None
    if rows is not None:
        params["trainable"] += rows.size
        if resume_from:
            rows.load(Path(resume_from))

    targs = SFTConfig(
        output_dir=str(run_dir), run_name=args.run_name, seed=args.seed, data_seed=args.seed,
        num_train_epochs=args.epochs, max_steps=-1,          # max_steps and warmup are set below, once lengths are known
        per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0, weight_decay=args.weight_decay,
        max_grad_norm=1.0, optim="adamw_torch",
        fp16=precision == "fp16", bf16=precision == "bf16",
        activation_checkpointing=not args.no_grad_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=args.eval_every, eval_on_start=resume_from is None,
        logging_strategy="steps", logging_steps=args.logging_steps, logging_first_step=True,
        save_strategy="steps", save_steps=args.save_every, save_total_limit=args.save_total_limit,
        report_to="none", dataloader_num_workers=0 if args.cpu else args.num_workers,
        ddp_find_unused_parameters=False if world > 1 else None,
        include_num_input_tokens_seen="non_padding", use_cpu=args.cpu, disable_tqdm=False,
        # SFT
        assistant_only_loss=True, max_length=None, packing=False, padding_free=False,
        train_sampling_strategy="group_by_length", dataset_num_proc=None,
    )
    logger = JsonlLogger(run_dir / "log.jsonl", None)
    trainer = SFTTrainer(model=model, args=targs, train_dataset=train_raw, eval_dataset=eval_raw,
                         processing_class=tokenizer,
                         callbacks=[logger] + ([rows_callback(rows)] if rows is not None else []))

    tokens = {"train": token_stats(trainer.train_dataset, args.max_length, "train")}
    for lang, ds in trainer.eval_dataset.items():
        tokens[f"val_{lang}"] = token_stats(ds, args.max_length, f"val_{lang}")
    per_epoch = steps_per_epoch(tokens["train"]["examples"], args.micro_batch, world, accum)
    epoch_steps = math.ceil(args.epochs * per_epoch)
    total_steps = min(epoch_steps, args.max_steps) if args.max_steps > 0 else epoch_steps
    if per_epoch < 1:
        raise SystemExit(f"{tokens['train']['examples']} examples are less than one optimizer step")
    warmup = math.ceil(args.warmup_frac * total_steps)
    trainer.args.max_steps = total_steps
    trainer.args.warmup_steps = warmup
    resumed_step = checkpoint_step(resume_from) if resume_from else 0
    finished = resumed_step >= total_steps   # e.g. a session that died while saving final/

    config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "derived": {"world_size": world, "grad_accumulation": accum, "precision": precision,
                    "steps_per_epoch": per_epoch, "epoch_steps": epoch_steps, "total_steps": total_steps,
                    "warmup_steps": warmup, "examples_per_step": args.global_batch, "parameters": params,
                    "loss": "assistant turns only (TRL assistant_only_loss, Qwen2.5 training template)",
                    "system_prompt": default_system_prompt(tokenizer), "stop_token_ids": stop_ids(tokenizer),
                    "sampler": "group_by_length", "trained_token_rows": train_tokens},
        "tokens": tokens,
        "data": data,
        "start_model": start_model_info(args.model, args.revision),
        "environment": environment(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / ("config.json" if resume_from is None else "config.resume.json"), config)
    log.info("run %s: %d steps (%d per epoch) x %d conversations, accumulation %d, %s; %s train examples, "
             "%s trained tokens; trainable %s of %s parameters", args.run_name, total_steps, per_epoch,
             args.global_batch, accum, precision, f"{tokens['train']['examples']:,}",
             f"{tokens['train']['trained_tokens']:,}", f"{params['trainable']:,}", f"{params['total']:,}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if finished:
        # Trainer.train would take one step past max_steps when resumed at the end, so load the weights instead.
        from transformers import TrainerState
        log.info("%s already reached step %d of %d: loading it, no training", resume_from, resumed_step, total_steps)
        trainer._load_from_checkpoint(resume_from)
        if rows is not None:
            rows.load(Path(resume_from))
        trainer.state = TrainerState.load_from_json(str(Path(resume_from) / "trainer_state.json"))
        result = None
    else:
        result = trainer.train(resume_from_checkpoint=resume_from)
    final_eval = trainer.evaluate()

    seen = int(trainer.state.num_input_tokens_seen or 0)
    metrics: dict[str, Any] = {
        "run": args.run_name, "start_model": args.model, "steps": trainer.state.global_step,
        "epochs": trainer.state.epoch, "train_input_tokens_seen": seen,
        "train_loss_mean": result.training_loss if result else None,
        "train_seconds_pure": round(logger.train_seconds, 1), "steps_timed": logger.steps_timed,
        "train_tokens_per_second": round(logger.tokens_timed(trainer.state) / logger.train_seconds, 1)
        if logger.train_seconds else None,
        "runtime_seconds": result.metrics.get("train_runtime") if result else None,
        "resumed_from_step": resumed_step,
        "final_eval": {k: v for k, v in final_eval.items() if k.endswith("_loss")},
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
    }
    for key, value in list(metrics["final_eval"].items()):
        metrics["final_eval"][key.removesuffix("_loss") + "_ppl"] = math.exp(min(50.0, value))

    if trainer.is_world_process_zero():
        save(trainer, tokenizer, run_dir, args, rows)
        write_json(run_dir / "metrics.json", metrics)
        print(json.dumps(metrics, indent=2))
    return metrics


def save(trainer: Any, tokenizer: Any, run_dir: Path, args: argparse.Namespace, rows: TokenRows | None = None) -> None:
    """final/ (and merged/) with the tokenizer, whose template is Qwen's own (the training copy only adds
    generation markers), and a generation config that stops at the end of an assistant turn."""
    model = trainer.model
    gen = model.generation_config
    gen.eos_token_id = stop_ids(tokenizer)
    gen.pad_token_id = tokenizer.pad_token_id
    final = run_dir / "final"
    if args.mode == "lora":
        model.save_pretrained(final)
        if rows is not None:
            rows.save(final)   # the adapter alone lacks them; merged/ has them in its embeddings
    else:
        model.to(torch.bfloat16).save_pretrained(final)
    gen.save_pretrained(final)
    tokenizer.save_pretrained(final)
    if args.merge and args.mode == "lora":
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        merged.generation_config = gen
        merged.to(torch.bfloat16).save_pretrained(run_dir / "merged")
        tokenizer.save_pretrained(run_dir / "merged")


if __name__ == "__main__":
    main()
