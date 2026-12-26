"""The models Step 9 and 10 compare, and how to load them.

A model is named on the command line by its ID from docs/plan.md:
    base, instruct        the Hub models, pinned to a revision
    cpt-u75, cpt-sft, ... a trained run: <runs-dir>/<name>/merged (train/cpt.py or train/sft.py with --merge)
    name=path[@revision]  any other folder or Hub id under that name, e.g. cpt-sft=/kaggle/input/runs/cpt-sft/merged

Precision: bf16 where the GPU has it, else fp32. Never fp16: a T4 would run fp16, where Qwen2.5 activations can
overflow, and fp32 for a 0.5B model fits easily.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.cpt import BASE_MODEL, BASE_REVISION  # noqa: E402

INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
INSTRUCT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
HUB = {"base": (BASE_MODEL, BASE_REVISION), "instruct": (INSTRUCT_MODEL, INSTRUCT_REVISION)}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: str
    revision: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "path": self.path, "revision": self.revision}


def resolve(spec: str, runs_dir: Path) -> ModelSpec:
    """'base', 'instruct', a run name, or 'name=path[@revision]'. A run name is runs/<name>/merged, or
    runs/<name>/final when that holds a whole model (a full fine-tuning run) rather than a LoRA adapter."""
    if "=" in spec:
        name, target = spec.split("=", 1)
        path, _, revision = target.partition("@")
        if not name or not path:
            raise SystemExit(f"bad model spec {spec!r}; expected name=path[@revision]")
        return ModelSpec(name, path, revision or None)
    if spec in HUB:
        return ModelSpec(spec, *HUB[spec])
    folder = runs_dir / spec / "merged"
    if folder.is_dir():
        return ModelSpec(spec, str(folder))
    full = runs_dir / spec / "final"   # a train/cpt.py --mode full run: final/ is the whole model, not an adapter
    if (full / "config.json").is_file() and not (full / "adapter_config.json").exists():
        return ModelSpec(spec, str(full))
    raise SystemExit(f"model {spec!r}: {folder} not found; give it as {spec}=<folder>")


DTYPES = ("auto", "fp32", "bf16")


def pick_dtype(cpu: bool = False, requested: str = "auto") -> Any:
    """auto: bf16 only on GPUs with native bf16; fp32 elsewhere (a T4 emulates bf16, slowly, and fp16 risks overflow
    in Qwen2.5's activations). fp32 or bf16 when asked: session5 evaluated in fp32 on the T4, so on the RTX 4090 the
    evaluation asks for fp32 to keep new models comparable. The dtype goes into every results file (run_info)."""
    import torch
    from train.runinfo import native_bf16
    if requested not in DTYPES:
        raise SystemExit(f"dtype {requested!r}: expected one of {', '.join(DTYPES)}")
    if requested != "auto":
        return torch.float32 if requested == "fp32" or cpu else torch.bfloat16
    if not cpu and native_bf16():
        return torch.bfloat16
    return torch.float32


def device(cpu: bool = False) -> str:
    import torch
    return "cuda" if not cpu and torch.cuda.is_available() else "cpu"


def load(spec: ModelSpec, cpu: bool = False, dtype: str = "auto") -> tuple[Any, Any]:
    """Model (eval mode, on the device) and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec.path, revision=spec.revision)
    model = AutoModelForCausalLM.from_pretrained(spec.path, revision=spec.revision, dtype=pick_dtype(cpu, dtype),
                                                 attn_implementation="sdpa")
    model.to(device(cpu)).eval()
    return model, tokenizer


def run_info(spec: ModelSpec, model: Any) -> dict[str, Any]:
    """Where a model came from, for the results files: its spec, dtype, and for a trained run its run name."""
    info = {**spec.as_dict(), "dtype": str(model.dtype).removeprefix("torch.")}
    metrics = Path(spec.path).parent / "metrics.json"
    if Path(spec.path).is_dir() and metrics.exists():
        import json
        info["run"] = json.loads(metrics.read_text(encoding="utf-8")).get("run")
    return info
