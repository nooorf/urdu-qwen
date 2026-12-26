"""The eval's 9 facts, and whether a text states one of them: the fact-level decontamination of SFT v2.

The n-gram decontamination (prep/decontam.py) removes SFT examples that copy an eval prompt. It does not remove an
example that states an eval fact in other words, such as a reply saying that Islamabad is the capital of Pakistan.
A model trained on that example could answer the eval question from it, and the 9 factual questions would no longer
measure whether the model can bring what it knows into Urdu. prep/eval_facts.json gives each fact as groups of cues in
English and Urdu (Pakistan + capital + Islamabad); a text states the fact when it holds a cue from every group.

Cues are compared as words, the words prep/decontam.py compares (normalize(), case folded, split at anything that
is not a letter, mark or digit): "Bang-e-Dra" matches "Bang e Dra", and a cue never matches inside a longer word,
so the Urdu cue for K2 does not match the start of an ordinary word that follows the same postposition. A cue of
several Urdu words also matches with the words written together.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import regex

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep.decontam import words  # noqa: E402

FACTS_FILE = Path(__file__).with_name("eval_facts.json")
ARABIC = regex.compile(r"\p{Script=Arabic}")


PROBE_FILE = ROOT / "eval" / "fact_probe.json"
PROBE_SOURCE = ROOT / "data" / "crosslingual" / "facts.json"


def probe_facts(probe_file: Path = PROBE_FILE, source_file: Path = PROBE_SOURCE) -> list[dict[str, Any]]:
    """The fact probe's facts (eval/fact_probe.json) in FactIndex form: a text states one when it names the subject and
    gives one of the accepted answers, in either language. The subject's names come from the Wikidata facts the probe
    was made from (data/crosslingual/facts.json, written by prep/crosslingual.py fetch); "pair" is the item's index."""
    if not source_file.exists():
        raise SystemExit(f"{source_file} is missing: run prep/crosslingual.py fetch (the subjects of the probe's facts)")
    names = {f["id"]: (f["s_en"], f["s_ur"])
             for rel in json.loads(source_file.read_text(encoding="utf-8"))["relations"].values() for f in rel["facts"]}
    out = []
    for i, item in enumerate(json.loads(probe_file.read_text(encoding="utf-8"))["items"]):
        if item["id"] not in names:
            raise SystemExit(f"{item['id']}: not in {source_file}")
        out.append({"pair": i, "id": item["id"], "fact": item["en"]["question"],
                    "all_of": [list(names[item["id"]]), [*item["en"]["answers"], *item["ur"]["answers"]]]})
    return out


@lru_cache(maxsize=1)
def eval_facts() -> list[dict[str, Any]]:
    """The facts of prep/eval_facts.json (pair, fact, all_of)."""
    return json.loads(FACTS_FILE.read_text(encoding="ascii"))["facts"]


class FactIndex:
    """Which eval facts a text states. Built once; `stated` takes the text's words (prep.decontam.words)."""

    def __init__(self, facts: Sequence[dict[str, Any]] | None = None) -> None:
        self.facts = list(eval_facts() if facts is None else facts)
        # Per fact, per group: single-word cues (a set) and multi-word cues (" w1 w2 ", found in " text words ").
        self.groups: list[tuple[int, list[tuple[frozenset[str], tuple[str, ...]]]]] = []
        for fact in self.facts:
            groups = []
            for cues in fact["all_of"]:
                single: set[str] = set()
                multi: list[str] = []
                for cue in cues:
                    ws = words(cue)
                    if not ws:
                        raise ValueError(f"pair {fact['pair']}: cue {cue!r} has no words")
                    if len(ws) == 1:
                        single.add(ws[0])
                    else:
                        multi.append(" " + " ".join(ws) + " ")
                        if ARABIC.search(cue):
                            single.add("".join(ws))      # the same words written together
                groups.append((frozenset(single), tuple(multi)))
            self.groups.append((fact["pair"], groups))

    def stated(self, text_words: Iterable[Sequence[str]]) -> list[int]:
        """The pairs whose fact the texts state together (for example the turns of one conversation)."""
        lists = [list(ws) for ws in text_words]
        vocab = {w for ws in lists for w in ws}
        joined = " " + " | ".join(" ".join(ws) for ws in lists) + " "
        out = []
        for pair, groups in self.groups:
            if all(single & vocab or any(m in joined for m in multi) for single, multi in groups):
                out.append(pair)
        return out

    def stated_in(self, texts: Iterable[str]) -> list[int]:
        return self.stated(words(t) for t in texts)
