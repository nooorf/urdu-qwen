"""What a run records about where it ran: versions, GPU, git commit; and a JSONL log callback."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback


def environment() -> dict[str, Any]:
    import peft
    import transformers
    info: dict[str, Any] = {
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "peft": peft.__version__, "cuda": torch.version.cuda, "platform": platform.platform(),
    }
    try:
        import trl
        info["trl"] = trl.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["bf16_native"] = native_bf16()
    root = Path(__file__).resolve().parents[1]
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                            check=True).stdout.strip()
        info["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                                text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        info["git_commit"] = None
    return info


def native_bf16() -> bool:
    """True only on GPUs with bf16 in hardware (compute capability 8.0+: A100, L4, RTX 30xx and later).
    torch.cuda.is_bf16_supported() also says True on a T4 (7.5), where bf16 is emulated: slow for evaluation and
    refused by cuBLAS in training ("bf16 gemm not supported"), as Kaggle session1 showed."""
    if not torch.cuda.is_available():
        return False
    return all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(torch.cuda.device_count()))


def pick_precision(requested: str) -> str:
    """auto: bf16 on GPUs with native bf16, else fp16 on CUDA (T4, P100: autocast over fp32 weights), else fp32."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "bf16" if native_bf16() else "fp16"
    return "fp32"


class JsonlLogger(TrainerCallback):
    """Appends every log entry (train loss, lr, eval losses) to a JSONL file as it happens, so the loss curves
    survive a session that dies mid-run; also times the training steps alone (no evaluation, no saving) and
    stops the run if the training loss is not finite.

    tokens_per_step: the fixed tokens of one optimizer step (CPT). None when steps vary in length (SFT): the
    throughput then comes from the Trainer's own count (include_num_input_tokens_seen), from this session's start."""

    def __init__(self, path: Path, tokens_per_step: int | None) -> None:
        self.path = Path(path)
        self.tokens_per_step = tokens_per_step
        self.train_seconds = 0.0
        self.steps_timed = 0
        self.tokens_at_start = 0
        self._t: float | None = None

    def on_train_begin(self, args, state, control, **kw):  # noqa: ANN001
        self.tokens_at_start = int(state.num_input_tokens_seen or 0)

    def tokens_timed(self, state) -> int:  # noqa: ANN001
        if self.tokens_per_step is not None:
            return self.steps_timed * self.tokens_per_step
        return int(state.num_input_tokens_seen or 0) - self.tokens_at_start

    def _sync(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_step_begin(self, args, state, control, **kw):  # noqa: ANN001
        self._sync()
        self._t = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):  # noqa: ANN001
        if self._t is not None:
            self._sync()
            self.train_seconds += time.perf_counter() - self._t
            self.steps_timed += 1
            self._t = None

    def on_log(self, args, state, control, logs=None, **kw):  # noqa: ANN001
        logs = dict(logs or {})
        if "loss" in logs and not math.isfinite(float(logs["loss"])):
            control.should_training_stop = True
            logs["stopped"] = "non-finite training loss"
        for key in [k for k in logs if k.startswith("eval_") and k.endswith("_loss")]:
            logs[key.removesuffix("_loss") + "_ppl"] = math.exp(min(50.0, logs[key]))
        if self.steps_timed and self.train_seconds:
            logs["train_tokens_per_second"] = round(self.tokens_timed(state) / self.train_seconds, 1)
        if state.is_world_process_zero:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, "epoch": state.epoch, "time": time.time(), **logs}) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
