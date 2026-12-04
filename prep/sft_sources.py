"""Step 6: the SFT sources, pinned to a Hub revision, and a loader for each.

A loader reads the source's downloaded files and yields raw records:
    {"id": str, "task": str, "messages": [{"role": "user" | "assistant", "content": str}, ...]}
plus "drop": reason for a record the source itself rules out (counted, never kept). Instructions
that arrive as a system prompt are folded into the first user turn, so every example has the same
shape and Step 7 decides the system prompt. Licences and the reasons for each choice are in
docs/decisions.md (Step 6).
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import tarfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep.english_replay import hash_unit  # noqa: E402

TEXT_FILE = Path(__file__).with_name("sft_text.json")
MAGPIE_QUALITY = frozenset({"good", "excellent"})

Record = dict[str, Any]
Loader = Callable[[Sequence[Path]], Iterator[Record]]


@lru_cache(maxsize=1)
def urdu_text() -> dict[str, Any]:
    """The Urdu strings (templates, labels), stored as \\u escapes in prep/sft_text.json."""
    return json.loads(TEXT_FILE.read_text(encoding="ascii"))


def turn(role: str, content: str | None) -> dict[str, str]:
    return {"role": role, "content": content or ""}


def join_parts(*parts: str | None) -> str:
    """Non-empty parts, stripped, separated by a blank line."""
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def parquet_rows(path: Path, columns: list[str] | None = None) -> Iterator[Record]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
        yield from batch.to_pylist()


def rewrite_labels(text: str, labels: Sequence[dict[str, str]]) -> str:
    """Replace English answer labels at the start of a line (urdu-instruct's "Reasoning:", "Answer:")."""
    for label in labels:
        text = re.sub(rf"(?m)^([ \t]*){re.escape(label['from'])}[ \t]*", rf"\g<1>{label['to']} ", text)
    return text


def xlsum_prompt(article: str, doc_id: str, templates: Sequence[dict[str, str]]) -> str:
    """An Urdu summarization instruction around the article; the template is chosen by the id's hash."""
    t = templates[int(hash_unit("xlsum-template:" + doc_id) * len(templates))]
    return join_parts(t["text"], article) if t["position"] == "before" else join_parts(article, t["text"])


# Loaders, one per source. `paths` follows Source.files.

def load_aya_ur(paths: Sequence[Path]) -> Iterator[Record]:
    for i, row in enumerate(parquet_rows(paths[0], ["inputs", "targets", "language"])):
        if row["language"] == "Urdu":
            yield {"id": str(i), "task": "open", "messages": [turn("user", row["inputs"]), turn("assistant", row["targets"])]}


def load_urdu_instruct(paths: Sequence[Path]) -> Iterator[Record]:
    labels = urdu_text()["reasoning_labels"]
    for i, row in enumerate(parquet_rows(paths[0], ["instruction", "output", "category"])):
        output = rewrite_labels(row["output"] or "", labels) if row["category"] == "reasoning" else row["output"]
        yield {"id": str(i), "task": row["category"], "messages": [turn("user", row["instruction"]), turn("assistant", output)]}


def load_bactrian(paths: Sequence[Path]) -> Iterator[Record]:
    with gzip.open(paths[0], "rt", encoding="utf-8") as f:
        rows = json.load(f)
    for row in rows:
        yield {"id": str(row["id"]), "task": "general",
               "messages": [turn("user", join_parts(row["instruction"], row.get("input"))), turn("assistant", row["output"])]}


def load_xlsum_ur(paths: Sequence[Path]) -> Iterator[Record]:
    """XL-Sum Urdu train only: its val and test splits stay unused, so Step 8 may draw on them."""
    templates = urdu_text()["xlsum_templates"]
    with tarfile.open(paths[0], "r:bz2") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("urdu_train.jsonl"))
        f = tar.extractfile(member)
        assert f is not None
        for line in f:
            row = json.loads(line)
            yield {"id": str(row["id"]), "task": "summarization",
                   "messages": [turn("user", xlsum_prompt(row["text"], str(row["id"]), templates)), turn("assistant", row["summary"])]}


def load_dolly(paths: Sequence[Path]) -> Iterator[Record]:
    with open(paths[0], encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            yield {"id": str(i), "task": row["category"],
                   "messages": [turn("user", join_parts(row["instruction"], row.get("context"))), turn("assistant", row["response"])]}


def load_magpie(paths: Sequence[Path]) -> Iterator[Record]:
    """First exchange of each conversation; quality below "good" is dropped."""
    for i, row in enumerate(parquet_rows(paths[0], ["messages", "category", "quality"])):
        rec: Record = {"id": str(i), "task": row["category"], "messages": [turn(m["role"], m["content"]) for m in row["messages"][:2]]}
        if row["quality"] not in MAGPIE_QUALITY:
            rec["drop"] = "low_quality"
        yield rec


def fold_system(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Move a leading system message into the first user turn."""
    msgs = [turn(m["role"], m["content"]) for m in messages]
    if len(msgs) > 1 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user":
        msgs[1]["content"] = join_parts(msgs[0]["content"], msgs[1]["content"])
        msgs = msgs[1:]
    return msgs


def load_smoltalk(paths: Sequence[Path]) -> Iterator[Record]:
    for i, row in enumerate(parquet_rows(paths[0], ["messages"])):
        yield {"id": str(i), "task": "", "messages": fold_system(row["messages"])}


def load_smol_summarize(paths: Sequence[Path]) -> Iterator[Record]:
    for rec in load_smoltalk(paths):
        yield {**rec, "task": "summarization"}


def load_everyday(paths: Sequence[Path]) -> Iterator[Record]:
    """A conversation that ends on a user turn (about 11% of them) loses that unanswered turn."""
    for rec in load_smoltalk(paths):
        msgs = rec["messages"]
        if len(msgs) > 2 and msgs[-1]["role"] == "user":
            msgs = msgs[:-1]
        yield {**rec, "task": "conversation", "messages": msgs}


@dataclass(frozen=True)
class Source:
    name: str
    group: str  # "ur" or "en": the half of the mix it fills; "ur" text goes through normalize()
    repo: str
    revision: str
    files: tuple[str, ...]
    license: str
    made_by: str
    quota: int | None  # examples to keep (train + val); None keeps every one that passes
    load: Loader


SOURCES: tuple[Source, ...] = (
    Source("aya_ur", "ur", "CohereLabs/aya_dataset", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
           ("data/train-00000-of-00001.parquet",), "Apache-2.0",
           "written by human annotators (Aya community), Urdu rows only", None, load_aya_ur),
    Source("urdu_instruct", "ur", "large-traversaal/urdu-instruct", "ef3bd1c37d13702335f57801d459f8c3818152c7",
           ("data/train-00000-of-00001.parquet",), "CC-BY-SA-4.0",
           "GPT-4o, self-instruct from Urdu seed tasks (Alif project); 7 task types incl. translation", 9000, load_urdu_instruct),
    Source("bactrian_ur", "ur", "MBZUAI/Bactrian-X", "3698480a001cb3f62c61c314d4acb181eb31e983",
           ("data/ur.json.gz",), "CC-BY-NC-4.0",
           "Alpaca + Dolly prompts machine-translated to Urdu (Google Translate), answered by gpt-3.5-turbo", 8000, load_bactrian),
    Source("xlsum_ur", "ur", "csebuetnlp/xlsum", "30fece425f9a3866e04321773ca7a80056d55ca6",
           ("data/urdu_XLSum_v2.0.tar.bz2",), "CC-BY-NC-SA-4.0",
           "BBC Urdu articles with their professional summaries (train split), in our Urdu instruction templates", 2500, load_xlsum_ur),
    Source("dolly", "en", "databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
           ("databricks-dolly-15k.jsonl",), "CC-BY-SA-3.0",
           "written by Databricks employees; QA, closed QA, extraction, summarization, brainstorming", 7000, load_dolly),
    Source("magpie_ultra", "en", "HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
           ("data/smol-magpie-ultra/train-00000-of-00006.parquet",), "Apache-2.0",
           "Llama-3.1-405B-Instruct (Magpie), first exchange only, quality good or excellent; shard 1 of 6", 8000, load_magpie),
    Source("smol_summarize", "en", "HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
           ("data/smol-summarize/train-00000-of-00001.parquet",), "Apache-2.0",
           "synthetic email and news summarization (SmolTalk); system instruction folded into the user turn", 3000, load_smol_summarize),
    Source("everyday", "en", "HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
           ("data/everyday-conversations/train-00000-of-00001.parquet",), "Apache-2.0",
           "short synthetic multi-turn everyday conversations (SmolTalk): the multi-turn examples", None, load_everyday),
)

BY_NAME = {s.name: s for s in SOURCES}


def fetch(source: Source, cache_dir: Path | None = None) -> list[Path]:
    """Download the source's files at its pinned revision (Hugging Face cache) and return their paths."""
    from huggingface_hub import hf_hub_download

    return [Path(hf_hub_download(source.repo, f, repo_type="dataset", revision=source.revision, cache_dir=cache_dir))
            for f in source.files]
