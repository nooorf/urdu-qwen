"""How a Hugging Face tokenizer covers a text sample: bytes, characters and words per token.

`partial_char_token_share` is the share of tokens whose bytes are not complete UTF-8 characters:
pieces of a character the vocabulary has no whole token for. It measures how well a byte-level
vocabulary represents a script (near 0 for English).
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table that byte-level BPE vocabularies (Qwen2 included) use."""
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    byte_values = list(printable)
    chars = list(printable)
    extra = 0
    for b in range(256):
        if b not in byte_values:
            byte_values.append(b)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(byte_values, chars)}


def token_bytes(token: str) -> bytes:
    """The bytes a byte-level vocabulary entry stands for."""
    table = byte_decoder()
    return bytes(table[ch] for ch in token)


def _percentile(sorted_values: Sequence[int], q: float) -> int:
    if not sorted_values:
        return 0
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def token_stats(texts: Iterable[str], tokenizer: Any, batch_size: int = 64, block: int = 1024) -> dict[str, Any]:
    """Tokenize every text (no special tokens added; special-token strings in the text stay plain text)."""
    partial: dict[int, bool] = {}
    doc_tokens: list[int] = []
    n_docs = n_bytes = n_chars = n_words = n_partial = 0
    batch: list[str] = []

    def flush() -> None:
        nonlocal n_partial
        if not batch:
            return
        encoded = tokenizer(batch, add_special_tokens=False, split_special_tokens=True)["input_ids"]
        for ids in encoded:
            doc_tokens.append(len(ids))
            for i in ids:
                if i not in partial:
                    try:
                        token_bytes(tokenizer.convert_ids_to_tokens(i)).decode("utf-8")
                        partial[i] = False
                    except (UnicodeDecodeError, KeyError):
                        partial[i] = True
                n_partial += partial[i]
        batch.clear()

    for text in texts:
        n_docs += 1
        n_bytes += len(text.encode("utf-8"))
        n_chars += len(text)
        n_words += len(text.split())
        batch.append(text)
        if len(batch) >= batch_size:
            flush()
    flush()

    n_tokens = sum(doc_tokens)
    ordered = sorted(doc_tokens)
    return {
        "docs": n_docs, "bytes": n_bytes, "chars": n_chars, "words": n_words, "tokens": n_tokens,
        "bytes_per_token": round(n_bytes / n_tokens, 4) if n_tokens else None,
        "chars_per_token": round(n_chars / n_tokens, 4) if n_tokens else None,
        "tokens_per_word": round(n_tokens / n_words, 4) if n_words else None,
        "partial_char_token_share": round(n_partial / n_tokens, 4) if n_tokens else None,
        "distinct_tokens": len(partial),
        "doc_tokens": {"mean": round(statistics.fmean(ordered), 1) if ordered else 0,
                       "median": _percentile(ordered, 0.5), "p90": _percentile(ordered, 0.9),
                       "p99": _percentile(ordered, 0.99), "max": ordered[-1] if ordered else 0},
        f"share_docs_over_{block}_tokens": round(sum(t > block for t in ordered) / len(ordered), 4) if ordered else 0,
    }


def describe_tokenizer(tokenizer: Any) -> dict[str, Any]:
    return {"name": tokenizer.name_or_path, "vocab_size": len(tokenizer),
            "revision": tokenizer.init_kwargs.get("_commit_hash")}
