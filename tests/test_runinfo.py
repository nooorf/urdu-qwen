"""Tests for the precision choice in train/runinfo.py and eval/models.py. The GPUs are faked: a T4 (compute
capability 7.5) says yes to torch.cuda.is_bf16_supported() but has no bf16 in hardware, which broke Kaggle
session1, so bf16 must come only from capability 8.0 and up."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from eval.models import pick_dtype  # noqa: E402
from train.runinfo import native_bf16, pick_precision  # noqa: E402


def fake_gpus(monkeypatch, *capabilities: tuple[int, int]) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(capabilities))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: capabilities[i])
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)   # what a T4 really answers


@pytest.mark.parametrize("gpus, native, precision, dtype", [
    ([(7, 5), (7, 5)], False, "fp16", torch.float32),   # Kaggle T4 x2
    ([(6, 0)], False, "fp16", torch.float32),           # P100
    ([(8, 0)], True, "bf16", torch.bfloat16),           # A100
    ([(8, 9), (7, 5)], False, "fp16", torch.float32),   # mixed: the weakest GPU decides
    ([], False, "fp32", torch.float32),                 # no GPU
])
def test_bf16_only_in_hardware(monkeypatch, gpus, native, precision, dtype) -> None:
    fake_gpus(monkeypatch, *gpus)
    assert native_bf16() is native
    assert pick_precision("auto") == precision
    assert pick_dtype() == dtype


def test_explicit_choices_win(monkeypatch) -> None:
    fake_gpus(monkeypatch, (7, 5))
    assert pick_precision("bf16") == "bf16" and pick_precision("fp32") == "fp32"
    fake_gpus(monkeypatch, (8, 0))
    assert pick_dtype(cpu=True) == torch.float32
