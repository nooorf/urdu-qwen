"""Read the Assignment 1 corpus: data/a1/{train,val,test}.txt, manifest.json and SHA256SUMS.

Each split file is the documents' UTF-8 text, each followed by <|endoftext|> and nothing else
(A1 clean/split.py). Files are streamed in chunks; a document is never split across two yields.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

EOT = "<|endoftext|>"
EOT_BYTES = EOT.encode("utf-8")
SPLITS = ("train", "val", "test")
CHUNK_SIZE = 1 << 22


class DocReader:
    """Iterate a split file's documents as bytes.

    After a complete pass, `sha256` and `bytes` describe the whole file and `trailing` holds any
    bytes after the last <|endoftext|> (empty for a well-formed file). They are None until then.
    """

    def __init__(self, path: Path, chunk_size: int = CHUNK_SIZE) -> None:
        self.path = Path(path)
        self.chunk_size = chunk_size
        self.sha256: str | None = None
        self.bytes: int | None = None
        self.trailing: bytes | None = None

    def __iter__(self) -> Iterator[bytes]:
        h = hashlib.sha256()
        size = 0
        tail = b""
        with open(self.path, "rb") as f:
            while chunk := f.read(self.chunk_size):
                h.update(chunk)
                size += len(chunk)
                parts = (tail + chunk).split(EOT_BYTES)
                tail = parts.pop()
                yield from parts
        self.sha256, self.bytes, self.trailing = h.hexdigest(), size, tail


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(corpus_dir: Path) -> dict[str, Any] | None:
    path = Path(corpus_dir) / "manifest.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_sha256sums(corpus_dir: Path) -> dict[str, str] | None:
    """SHA256SUMS (sha256sum format: '<hex>  <name>') as {name: hex}, or None if absent."""
    path = Path(corpus_dir) / "SHA256SUMS"
    if not path.exists():
        return None
    sums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*").strip()] = digest
    return sums
