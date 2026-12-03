"""Fixed-length blocks over a flat token stream (prep/build_cpt_data.py's .bin files: uint32 little-endian).

Block i is tokens [i*L, (i+1)*L); the tail shorter than L is dropped. Blocks cross document boundaries
(standard packing): documents are separated by <|endoftext|>, and attention is not reset between them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DTYPE = np.dtype("<u4")


class PackedBlocks(Dataset):
    def __init__(self, path: Path | str, seq_len: int, max_blocks: int | None = None) -> None:
        self.path = Path(path)
        self.seq_len = seq_len
        self.tokens = np.memmap(self.path, dtype=DTYPE, mode="r")
        n = len(self.tokens) // seq_len
        self.n_blocks = n if max_blocks is None else min(n, max_blocks)
        if self.n_blocks == 0:
            raise ValueError(f"{self.path}: {len(self.tokens)} tokens, fewer than one block of {seq_len}")

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if not 0 <= i < self.n_blocks:
            raise IndexError(i)
        block = torch.from_numpy(np.asarray(self.tokens[i * self.seq_len:(i + 1) * self.seq_len], dtype=np.int64))
        return {"input_ids": block, "labels": block.clone(), "attention_mask": torch.ones_like(block)}

    @property
    def n_tokens(self) -> int:
        return self.n_blocks * self.seq_len
