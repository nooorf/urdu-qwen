"""Step 6: the SFT sources, pinned to a Hub revision, and a loader for each.

A loader reads the source's downloaded files and yields raw records:
    {"id": str, "task": str, "messages": [{"role": "user" | "assistant", "content": str}, ...]}
plus "drop": reason for a record the source itself rules out (counted, never kept), and "reply_langs": the
language each reply must be in, where the prompt asks for the other one (the cross-lingual facts). Instructions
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
from dataclasses import dataclass, field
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


ARABIC_LETTER = re.compile(r"[\u0620-\u064A\u066E-\u06D3\u06D5\u06EE\u06EF\u06FA-\u06FC\u06FF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
CODE_LIKE = re.compile(r"[{}<>`\\|]|https?://|www\.|\bdef\b|\breturn\b|\w\(\)|\w+\.\w+\(|==|;\s*$", re.M)
PAIR_WORDS = (4, 120)   # least and most words on the English side


def letter_share(text: str) -> float | None:
    """Arabic-script letters / (Arabic-script + Latin letters); None if the text has neither."""
    ur, lat = len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
    return ur / (ur + lat) if ur + lat else None


def pair_drop(en_text: str, ur_text: str) -> str | None:
    """Why an English/Urdu prompt pair is not a usable translation exercise, or None."""
    if not PAIR_WORDS[0] <= len(en_text.split()) <= PAIR_WORDS[1]:
        return "pair_length"
    if CODE_LIKE.search(en_text) or CODE_LIKE.search(ur_text):
        return "pair_code"
    en_share, ur_share = letter_share(en_text), letter_share(ur_text)
    if en_share is None or en_share > 0.02:
        return "pair_english_side"
    if ur_share is None or ur_share < 0.8:
        return "pair_untranslated"
    return None


def pair_prompt(text: str, template: dict[str, str]) -> str:
    return join_parts(template["text"], text) if template["position"] == "before" else join_parts(text, template["text"])


def load_bactrian_pairs(paths: Sequence[Path]) -> Iterator[Record]:
    """English<->Urdu translation exercises from Bactrian-X's parallel prompts. Bactrian-X gives each Alpaca or Dolly
    prompt (instruction, plus input when there is one) in English, as written, and in Urdu, machine-translated with
    Google Translate, under the same id, so the two prompts are a translation pair (the replies are not: each language's
    was generated on its own, and they are not used). A hash of the id sends half the pairs English->Urdu and half
    Urdu->English, each under one of our request templates (prep/sft_text.json, translation_templates; worded unlike
    the eval's instructions). A pair is dropped if either side looks like code or a URL, if the English side is under
    4 or over 120 words or holds Arabic script, or if the Urdu side is mostly Latin letters (left untranslated)."""
    with gzip.open(paths[0], "rt", encoding="utf-8") as f:
        english = {str(row["id"]): join_parts(row["instruction"], row.get("input")) for row in json.load(f)}
    with gzip.open(paths[1], "rt", encoding="utf-8") as f:
        urdu_rows = json.load(f)
    templates = urdu_text()["translation_templates"]
    for row in urdu_rows:
        rid = str(row["id"])
        ur_text = join_parts(row["instruction"], row.get("input"))
        en_text = english.get(rid)
        to_ur = hash_unit("pair-direction:" + rid) < 0.5
        choices = templates["to_ur" if to_ur else "to_en"]
        template = choices[int(hash_unit("pair-template:" + rid) * len(choices))]
        source, target = (en_text, ur_text) if to_ur else (ur_text, en_text)
        rec: Record = {"id": rid, "task": "translation", "reply_langs": ["ur" if to_ur else "en"],
                       "messages": [turn("user", pair_prompt(source or "", template)), turn("assistant", target)]}
        reason = "pair_missing" if en_text is None else pair_drop(en_text, ur_text)
        if reason:
            rec["drop"] = reason
        yield rec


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


def load_crosslingual(paths: Sequence[Path]) -> Iterator[Record]:
    """Conversations written by a script of this repo, one JSON object per line with the language each reply is
    due in: prep/crosslingual.py build's facts (asked and answered in Urdu and English, and across them) and
    prep/basics.py build's four sources (mix v5)."""
    with open(paths[0], encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield {"id": row["id"], "task": row["task"], "messages": row["messages"], "reply_langs": row["reply_langs"]}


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
    group: str  # "ur" or "en": the half of the mix it fills; "ur" text goes through normalize(); "x": both languages,
                # written already normalized by the script that made it
    repo: str
    revision: str
    files: tuple[str, ...]
    license: str
    made_by: str
    quota: int | None  # examples to keep (train + val); None keeps every one that passes
    load: Loader
    local: bool = False  # files are made in this repo (paths relative to it), not downloaded from the Hub
    since: str = "v1"    # the first mix that uses the source (v1 is every source with since="v1")
    dedup: bool = True   # False: the duplicate check is skipped (prep/basics.py repeats its pairs on purpose)
    train_only: bool = False   # True: no example goes to val, so val stays the earlier mixes' val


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
    Source("crosslingual", "x", "Wikidata", "local", ("data/crosslingual/sft.jsonl",), "CC0-1.0",
           "Wikidata facts both start models answer in English, asked and answered in Urdu and English and across "
           "them, from our templates (prep/crosslingual.py)", None, load_crosslingual, local=True, since="v3"),
    Source("bactrian_pairs", "ur", "MBZUAI/Bactrian-X", "3698480a001cb3f62c61c314d4acb181eb31e983",
           ("data/en.json.gz", "data/ur.json.gz"), "CC-BY-NC-4.0",
           "English-Urdu translation pairs: Bactrian-X's English prompts (Alpaca's, written by text-davinci-003, and "
           "Dolly's, by people) and their Urdu machine translations (Google Translate), half each way, in our request "
           "templates; the replies are not used",
           8000, load_bactrian_pairs, since="v4"),
    Source("basics", "x", "hand-written", "local", ("data/basics/basics.jsonl",), "CC0-1.0",
           "basic facts written for this project (Pakistan, days and numbers, the world, science, religion, Urdu "
           "literature), each asked several ways in Urdu and English and repeated (prep/basics.py)",
           None, load_crosslingual, local=True, since="v5", dedup=False, train_only=True),
    Source("identity", "x", "hand-written", "local", ("data/basics/identity.jsonl",), "CC0-1.0",
           "who the model is, what it can do, greetings and thanks, written for this project in Urdu and English "
           "and repeated (prep/basics.py)", None, load_crosslingual, local=True, since="v5", dedup=False, train_only=True),
    Source("facts_repeat", "x", "Wikidata", "local", ("data/basics/facts_repeat.jsonl",), "CC0-1.0",
           "16 more Urdu question-answer pairs for each fact of `crosslingual`, from the same templates "
           "(prep/basics.py)", None, load_crosslingual, local=True, since="v5", dedup=False, train_only=True),
    Source("unsure", "x", "Wikidata", "local", ("data/basics/unsure.jsonl",), "CC0-1.0",
           "Wikidata facts outside `crosslingual` and the fact probe, asked in Urdu: \"not sure\" where cpt2-sft-v3 "
           "answers wrongly with every wording, the answer where it is right with every wording (prep/basics.py)",
           None, load_crosslingual, local=True, since="v5", dedup=False, train_only=True),
)

BY_NAME = {s.name: s for s in SOURCES}


@dataclass(frozen=True)
class Mix:
    """A named SFT data mix: the sources it uses, in build order, with their quotas, and the rules it adds.

    v1 is the mix the Step 7 models were trained on (each Source's quota). v2 is the mix decided after the
    factual-accuracy analysis (docs/decisions.md, "SFT v2"): Bactrian-X out, its 8,000 examples taken from
    urdu-instruct instead (with no more ethics refusals than v1 had), XL-Sum summaries grounded in their
    articles, and no example that states an eval fact.
    """
    name: str
    quotas: dict[str, int | None]        # source name -> examples to keep (None: every one that passes)
    grounded: tuple[str, ...] = ()       # sources whose replies may hold no number, and no uncommon word, that the prompt lacks
    eval_facts: bool = False             # drop an example that states one of the eval's 9 facts (prep/eval_facts.py)
    task_caps: dict[str, dict[str, int]] = field(default_factory=dict)   # source -> task -> most examples kept
    probe_facts: tuple[str, ...] = ()    # sources whose examples may not state a fact of the fact probe (eval/fact_probe.json)
    teaches: tuple[str, ...] = ()        # sources that may state an eval fact (v5: `basics` teaches them, in other wordings)
    system_share: float = 0.0            # share of the train examples that get one of prep/basics.py's system prompts
    system_share_of: dict[str, float] = field(default_factory=dict)   # the same, for the sources named


MIXES: dict[str, Mix] = {
    "v1": Mix("v1", {s.name: s.quota for s in SOURCES if s.since == "v1"}),
    "v2": Mix("v2", {"aya_ur": None, "urdu_instruct": 17000, "xlsum_ur": 2500, "dolly": 7000, "magpie_ultra": 8000,
                     "smol_summarize": 3000, "everyday": None}, grounded=("xlsum_ur",), eval_facts=True,
              task_caps={"urdu_instruct": {"ethics": 1599}}),   # v1 kept 1,599 ethics refusals
}
MIXES["v3"] = Mix("v3", {**MIXES["v2"].quotas, "crosslingual": None}, grounded=MIXES["v2"].grounded, eval_facts=True,
                  task_caps=MIXES["v2"].task_caps)    # v2 + the cross-lingual facts
MIXES["v4"] = Mix("v4", {**MIXES["v3"].quotas, "bactrian_pairs": BY_NAME["bactrian_pairs"].quota},
                  grounded=MIXES["v3"].grounded, eval_facts=True, task_caps=MIXES["v3"].task_caps,
                  probe_facts=("bactrian_pairs",))  # v3 + translation pairs; the new pairs keep the fact probe held out
# v5 (docs/decisions.md, "SFT v5"): v3 plus basic facts and identity (taught with repeats), more Urdu repeats of v3's
# facts, and "not sure" for facts the model cannot answer; a system prompt on a tenth of the examples.
MIXES["v5"] = Mix("v5", {**MIXES["v3"].quotas, "basics": None, "identity": None, "facts_repeat": None, "unsure": None},
                  grounded=MIXES["v3"].grounded, eval_facts=True, task_caps=MIXES["v3"].task_caps,
                  probe_facts=("facts_repeat", "unsure"), teaches=("basics", "identity"),
                  system_share=0.10, system_share_of={"basics": 0.30, "identity": 0.30})


def fetch(source: Source, cache_dir: Path | None = None) -> list[Path]:
    """Download the source's files at its pinned revision (Hugging Face cache) and return their paths; a local
    source's files must exist already."""
    if source.local:
        paths = [ROOT / f for f in source.files]
        if missing := [str(p) for p in paths if not p.exists()]:
            raise SystemExit(f"{source.name}: {', '.join(missing)} missing; see {source.made_by}")
        return paths
    from huggingface_hub import hf_hub_download

    return [Path(hf_hub_download(source.repo, f, repo_type="dataset", revision=source.revision, cache_dir=cache_dir))
            for f in source.files]
