"""Word n-gram decontamination: does a training text overlap held-out text?

Texts are compared as words: normalize() (so Urdu letter variants and digits agree), casefold, then
runs of letters, marks and digits (regex \\w+). A training text is contaminated if it shares any
word n-gram with the index, or, for indexed texts shorter than n words, if it is word-for-word one
of them.

Two uses (docs/decisions.md, Step 6):
- eval prompts: n = 8 and every n-gram kept. Eval prompts are short, and one shared 8-gram is
  enough to call an SFT example a copy;
- held-out corpora (A1 val/test, FineWeb val/test): n = 13, the usual window for long documents,
  and only n-grams whose hash is 0 mod `keep_mod` are kept and looked up, to bound memory. The same
  rule applies on both sides: a shared passage of n + 15 words has 16 n-grams, and all of them are
  skipped with probability (1 - 1/keep_mod)^16, 1% for keep_mod = 4. Copied documents, the real
  risk, share hundreds.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402

WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")


def words(text: str) -> list[str]:
    """The comparison words of a text."""
    return WORD.findall(normalize(text).casefold())


def _hash(gram: Iterable[str]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(gram).encode("utf-8"), digest_size=8).digest(), "little")


def ngram_hashes(ws: list[str], n: int, keep_mod: int = 1) -> Iterator[int]:
    """Hashes of the word n-grams of `ws` that pass the sampling rule (hash % keep_mod == 0).

    An n-gram with fewer than n/2 words that are not plain numbers is skipped: runs of numbers
    ("11 12 13 ... 24") are common to unrelated texts.
    """
    wordy = [0] + [int(not w.isdigit()) for w in ws]
    for k in range(1, len(wordy)):
        wordy[k] += wordy[k - 1]
    for i in range(len(ws) - n + 1):
        if 2 * (wordy[i + n] - wordy[i]) < n:
            continue
        h = _hash(ws[i:i + n])
        if h % keep_mod == 0:
            yield h


class NgramIndex:
    """Word n-grams of held-out texts, and the held-out texts shorter than n words."""

    def __init__(self, n: int, keep_mod: int = 1) -> None:
        if n < 1 or keep_mod < 1:
            raise ValueError("n and keep_mod must be at least 1")
        self.n = n
        self.keep_mod = keep_mod
        self.grams: set[int] = set()
        self.short: set[str] = set()
        self.texts = 0

    def add(self, text: str) -> None:
        ws = words(text)
        if not ws:
            return
        self.texts += 1
        if len(ws) < self.n:
            self.short.add(" ".join(ws))
        else:
            self.grams.update(ngram_hashes(ws, self.n, self.keep_mod))

    def add_all(self, texts: Iterable[str]) -> "NgramIndex":
        for t in texts:
            self.add(t)
        return self

    def hit(self, text: str) -> bool:
        """True if `text` shares an indexed n-gram, or is word-for-word an indexed short text."""
        return self.hit_words(words(text))

    def hit_words(self, ws: list[str]) -> bool:
        """hit() for a text already split by words()."""
        if not ws:
            return False
        if self.short and " ".join(ws) in self.short:
            return True
        if len(ws) < self.n or not self.grams:
            return False
        return any(h in self.grams for h in ngram_hashes(ws, self.n, self.keep_mod))

    def describe(self) -> dict[str, int]:
        return {"n": self.n, "keep_mod": self.keep_mod, "texts": self.texts,
                "ngrams": len(self.grams), "short_texts": len(self.short)}
