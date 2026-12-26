"""Cross-lingual facts: SFT data that ties what the model knows in English to Urdu answers (mix v3), and a fact
probe with held-out facts (eval/fact_probe.json). The facts come from Wikidata (CC0).

    python prep/crosslingual.py fetch      # Wikidata (via QLever) -> data/crosslingual/facts.json (network)
    python prep/crosslingual.py known      # which facts the two start models answer in English (GPU)
    python prep/crosslingual.py build      # data/crosslingual/sft.jsonl, eval/fact_probe.json, results/crosslingual.json

Why (docs/decisions.md, "Why the models get easy facts wrong"): every model answers most of the eval's factual
questions in English and none in Urdu, and nothing in training ties an English fact to its Urdu answer. Here each fact
is asked and answered in both languages, and across them:
    ur      Urdu question -> Urdu answer               en      English question -> English answer
    en>ur   English question + "Answer in Urdu."       ur>en   Urdu question + "Answer in English."
            -> Urdu answer                                     -> English answer
    en+ur   English question -> English answer, then "Now give the same answer in Urdu." -> the Urdu answer
    ur+en   the same the other way round
The instructions that ask for the other language are in English or in Urdu (prep/crosslingual_text.json). Only facts
that both start models (Qwen2.5-0.5B and cpt-u75) already answer in English, from the knowledge probe's few-shot prompt,
go into SFT: fine-tuning on facts a model does not know teaches it to guess. The 9 eval facts (prep/eval_facts.py) and
the probe's own few-shot facts are left out, and the templates avoid the eval's question frames.

Relations. Six are trained on: capital, official_language, currency, continent (sovereign states), author (literary
works) and birth_country (people). A hash of the fact sends 80% of their facts to SFT and 20% to the probe (trained
relation, unseen fact). Two relations are never trained on, so the probe can tell whether the link carries over to
other kinds of fact: director (films: a person, as for author) and place_country (mountains and World Heritage Sites:
a country, as for capital). Painter was dropped: only 25 paintings on Wikidata have an Urdu label and a creator with
one, 6 of them in 20 or more Wikipedias.
A fact is kept if its subject has exactly one object, both have English and Urdu labels (the Urdu in Arabic script,
normalize()d; a trailing disambiguation in brackets is removed), neither name contains the other (Mexico / Mexico
City), and neither is a contested state (CONTESTED: Israel, Palestine and Jerusalem, and the states of limited
recognition; Wikidata's answers there, such as "Mahmoud Abbas was born in Israel", take a side that Pakistan and the
UN do not). SFT takes at most MAX_SFT_FACTS facts per relation (hash order), so that no relation dominates
(birth_country has 375 known facts, currency 62). The probe uses the facts the base model answers in English.

The queries go to QLever's Wikidata endpoint (University of Freiburg: the complete Wikidata dump, kept up to date with
Wikidata's edits), not to query.wikidata.org: there the query for people timed out on every try (HTTP 500 after 60 s),
while QLever answers it in a second. Both returned the same 211 country-capital pairs. The rows of each query are kept
in data/crosslingual/raw/ with the endpoint and time, and facts.json records the snapshot QLever reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import regex

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from normalize import normalize  # noqa: E402
from prep.decontam import words  # noqa: E402
from prep.english_replay import hash_unit  # noqa: E402
from prep.eval_facts import FactIndex  # noqa: E402

log = logging.getLogger("crosslingual")

TEXT_FILE = Path(__file__).with_name("crosslingual_text.json")
DATA_DIR = ROOT / "data" / "crosslingual"
PROBE_FILE = ROOT / "eval" / "fact_probe.json"
SUMMARY_FILE = ROOT / "results" / "crosslingual.json"
FEWSHOT_FILE = ROOT / "eval" / "knowledge_probe.json"
ENDPOINT = "https://qlever.dev/api/wikidata"
PREFIXES = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> "
            "PREFIX wikibase: <http://wikiba.se/ontology#> PREFIX schema: <http://schema.org/> "
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#> ")
USER_AGENT = "urdu-qwen-research/0.1 (academic project)"
PROBE_SHARE = 0.2
MAX_SFT_FACTS = 150                 # per relation
MIN_ALIAS = 4                       # shorter English aliases ("US", "UK") match ordinary words
COMBOS = ("ur", "en", "en>ur", "ur>en", "en+ur", "ur+en")
KNOWN_MODELS = ("base", "cpt-u75")
SEX = {"Q6581097": "m", "Q6581072": "f"}
ARABIC = regex.compile(r"\p{Script=Arabic}")
LATIN = regex.compile(r"\p{Script=Latin}")
BRACKETS = re.compile(r"\s*\([^()]*\)\s*$")

Fact = dict[str, Any]


@dataclass(frozen=True)
class Relation:
    name: str
    trained: bool                 # False: probe only
    bodies: tuple[str, ...]       # SPARQL patterns binding ?s and ?o; their results are merged
    gender: bool = False          # the Urdu templates agree with the subject's gender (P21)


SOVEREIGN = "wdt:P31 wd:Q3624078"
RELATIONS: tuple[Relation, ...] = (
    Relation("capital", True, (f"?s {SOVEREIGN}; wdt:P36 ?o.",)),
    Relation("official_language", True, (f"?s {SOVEREIGN}; wdt:P37 ?o.",)),
    Relation("currency", True, (f"?s {SOVEREIGN}; wdt:P38 ?o.",)),
    Relation("continent", True, (f"?s {SOVEREIGN}; wdt:P30 ?o.",)),
    Relation("author", True, ("?s wdt:P31 wd:Q7725634; wikibase:sitelinks ?sl; wdt:P50 ?o. FILTER(?sl >= 25)",)),
    Relation("birth_country", True, ("?s wdt:P31 wd:Q5; wikibase:sitelinks ?sl. FILTER(?sl >= 100) "
                                     f"?s wdt:P19 ?b. ?b wdt:P17 ?o. ?o {SOVEREIGN}.",), gender=True),
    Relation("director", False, ("?s wdt:P31 wd:Q11424; wikibase:sitelinks ?sl; wdt:P57 ?o. FILTER(?sl >= 50)",)),
    Relation("place_country", False, (f"?s wdt:P31 wd:Q8502; wikibase:sitelinks ?sl; wdt:P17 ?o. ?o {SOVEREIGN}. FILTER(?sl >= 40)",
                                      f"?s wdt:P1435 wd:Q9259; wikibase:sitelinks ?sl; wdt:P17 ?o. ?o {SOVEREIGN}. FILTER(?sl >= 40)")),
)
BY_NAME = {r.name: r for r in RELATIONS}
FEWSHOT_FACTS = {("capital", "France"), ("author", "Romeo and Juliet")}   # eval/knowledge_probe.json's few-shot
# Israel, Palestine, Jerusalem; Taiwan, Kosovo, Abkhazia, South Ossetia, Northern Cyprus, Somaliland, Sahrawi Republic,
# Transnistria: a fact with one of them as subject or object is left out.
CONTESTED = frozenset({"Q801", "Q219060", "Q1218", "Q865", "Q1246", "Q23334", "Q23427", "Q23681", "Q34754", "Q40362",
                       "Q907112"})


@lru_cache(maxsize=1)
def text() -> dict[str, Any]:
    """The templates, stored as \\u escapes in prep/crosslingual_text.json."""
    return json.loads(TEXT_FILE.read_text(encoding="ascii"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- fetch

def query(body: str, gender: bool) -> str:
    g = " ?g" if gender else ""
    return (f"{PREFIXES}SELECT ?s ?o ?sEn ?oEn ?sUr ?oUr{g} (GROUP_CONCAT(DISTINCT ?aEn; separator=\"|\") AS ?altEn) "
            f"(GROUP_CONCAT(DISTINCT ?aUr; separator=\"|\") AS ?altUr) WHERE {{ {body} "
            "?s rdfs:label ?sEn FILTER(lang(?sEn) = \"en\"). ?o rdfs:label ?oEn FILTER(lang(?oEn) = \"en\"). "
            "?s rdfs:label ?sUr FILTER(lang(?sUr) = \"ur\"). ?o rdfs:label ?oUr FILTER(lang(?oUr) = \"ur\"). "
            "OPTIONAL { ?o skos:altLabel ?aEn FILTER(lang(?aEn) = \"en\") } "
            "OPTIONAL { ?o skos:altLabel ?aUr FILTER(lang(?aUr) = \"ur\") }"
            + (" OPTIONAL { ?s wdt:P21 ?g }" if gender else "")
            + f" }} GROUP BY ?s ?o ?sEn ?oEn ?sUr ?oUr{g}")


def run_query(q: str, tries: int = 7, wait: float = 10.0) -> list[dict[str, str]]:
    """The query's rows, as {variable: value}; retried with backoff on rate limits, gateway errors and cut-off replies."""
    data = urllib.parse.urlencode({"query": q}).encode()
    headers = {"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json",
               "Content-Type": "application/x-www-form-urlencoded"}
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(ENDPOINT, data=data, headers=headers), timeout=180) as r:
                rows = json.loads(r.read().decode("utf-8"), strict=False)["results"]["bindings"]
            return [{k: v["value"] for k, v in row.items()} for row in rows]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as e:
            if attempt == tries - 1:
                raise
            log.warning("SPARQL endpoint: %s; retry %d in %.0f s", e, attempt + 1, wait)
            time.sleep(wait)
            wait *= 2
    return []


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def clean_label(label: str, lang: str) -> str | None:
    """The label without a trailing disambiguation in brackets; None if it is not in the language's script."""
    label = BRACKETS.sub("", label.strip()).strip()
    if lang == "ur":
        label = normalize(label)
        return label if ARABIC.search(label) and not LATIN.search(label) else None
    return label if LATIN.search(label) and not ARABIC.search(label) else None


def aliases(joined: str, lang: str, label: str) -> list[str]:
    out = []
    for a in joined.split("|") if joined else []:
        a = clean_label(a, lang)
        if a and a != label and a not in out and (lang == "ur" or len(a) >= MIN_ALIAS):
            out.append(a)
    return out


def assemble(relation: Relation, rows: Iterable[dict[str, str]], facts_index: FactIndex) -> tuple[list[Fact], Counter]:
    """Facts from the rows of a relation's queries, and the count of subjects dropped, by reason."""
    by_subject: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_subject[qid(row["s"])].append(row)
    facts: list[Fact] = []
    dropped: Counter = Counter()
    for s, srows in sorted(by_subject.items()):
        objects = {qid(r["o"]) for r in srows}
        if len(objects) != 1:
            dropped["several_objects"] += 1
            continue
        r = srows[0]
        fact: Fact = {"id": f"{relation.name}:{s}", "relation": relation.name, "s": s, "o": qid(r["o"]),
                      "s_en": clean_label(r["sEn"], "en"), "o_en": clean_label(r["oEn"], "en"),
                      "s_ur": clean_label(r["sUr"], "ur"), "o_ur": clean_label(r["oUr"], "ur")}
        if not all(fact[k] for k in ("s_en", "o_en", "s_ur", "o_ur")):
            dropped["label_script"] += 1
            continue
        fact["alt_en"] = aliases("|".join(x.get("altEn", "") for x in srows), "en", fact["o_en"])
        fact["alt_ur"] = aliases("|".join(x.get("altUr", "") for x in srows), "ur", fact["o_ur"])
        if relation.gender:
            sexes = {SEX.get(qid(x.get("g", ""))) for x in srows}
            if len(sexes) != 1 or None in sexes:
                dropped["gender"] += 1
                continue
            fact["gender"] = sexes.pop()
        if name_in_name(fact):
            dropped["name_in_name"] += 1
            continue
        if fact["s"] in CONTESTED or fact["o"] in CONTESTED:
            dropped["contested"] += 1
            continue
        if (relation.name, fact["s_en"]) in FEWSHOT_FACTS:
            dropped["fewshot_fact"] += 1
            continue
        if any(facts_index.stated_in([question(fact, lang, k), answer(fact, lang, k)])
               for lang in ("en", "ur") for k in range(len(templates(fact, lang, "q")))):
            dropped["eval_fact"] += 1
            continue
        facts.append(fact)
    return facts, dropped


def name_in_name(fact: Fact) -> bool:
    """Whether one name's words are all in the other's (Mexico / Mexico City), in either language."""
    for lang in ("en", "ur"):
        s, o = set(words(fact[f"s_{lang}"])), set(words(fact[f"o_{lang}"]))
        if s <= o or o <= s:
            return True
    return False


def snapshot() -> str | None:
    """The Wikidata dump the endpoint was built from, as QLever reports it."""
    try:
        req = urllib.request.Request(ENDPOINT + "?cmd=stats", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8")).get("name-index")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        log.warning("no snapshot information: %s", e)
        return None


def fetch_main(args: argparse.Namespace) -> None:
    out: dict[str, Any] = {"source": ENDPOINT, "snapshot": snapshot(),
                           "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "relations": {}}
    index = FactIndex()
    raw_dir = args.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for rel in RELATIONS:
        rows: list[dict[str, str]] = []
        queries = [query(body, rel.gender) for body in rel.bodies]
        for i, q in enumerate(queries):
            cache = raw_dir / f"{rel.name}-{i}.json"     # a query's rows, kept so a rerun skips what it has
            old = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() and not args.refresh else {}
            if old.get("query") == q and old.get("endpoint") == ENDPOINT:
                got = old["rows"]
                log.info("%s: %d rows from %s", rel.name, len(got), cache)
            else:
                start = time.time()
                got = run_query(q)
                log.info("%s: %d rows in %.0f s", rel.name, len(got), time.time() - start)
                write_json(cache, {"endpoint": ENDPOINT, "query": q,
                                   "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": got})
                time.sleep(args.pause)
            rows += got
        facts, dropped = assemble(rel, rows, index)
        log.info("%s: %d facts (%d subjects dropped: %s)", rel.name, len(facts), sum(dropped.values()), dict(dropped))
        out["relations"][rel.name] = {"trained": rel.trained, "queries": queries, "rows": len(rows),
                                      "subjects": len({r["s"] for r in rows}), "dropped": dict(dropped), "facts": facts}
    write_json(args.data_dir / "facts.json", out)
    print(f"wrote {args.data_dir / 'facts.json'}: " + ", ".join(f"{k} {len(v['facts'])}" for k, v in out["relations"].items()))


# ---------------------------------------------------------------- templates

def templates(fact: Fact, lang: str, kind: str) -> list[str]:
    t = text()["relations"][fact["relation"]][f"{lang}_{kind}"]
    return t[fact["gender"]] if isinstance(t, dict) else t


def render(template: str, fact: Fact, lang: str) -> str:
    o = fact[f"o_{lang}"]
    return template.replace("{s}", fact[f"s_{lang}"]).replace("{O}", o[:1].upper() + o[1:]).replace("{o}", o)


def question(fact: Fact, lang: str, k: int = 0) -> str:
    t = templates(fact, lang, "q")
    return render(t[k % len(t)], fact, lang)


def answer(fact: Fact, lang: str, k: int = 0) -> str:
    t = templates(fact, lang, "a")
    return render(t[k % len(t)], fact, lang)


def answers(fact: Fact, lang: str) -> list[str]:
    """What counts as a right answer in the language: the label, its aliases, and the label before a comma."""
    label = fact[f"o_{lang}"]
    out = [label, *fact.get(f"alt_{lang}", [])]
    head = label.split("," if lang == "en" else "\u060c")[0].strip()
    if head != label and (lang == "ur" or len(head) >= MIN_ALIAS):
        out.append(head)
    return list(dict.fromkeys(out))


def pick(key: str, n: int) -> int:
    return int(hash_unit(key) * n)


# ---------------------------------------------------------------- known

def batched_fewshot(model: Any, tokenizer: Any, prompts: Sequence[str], dev: str, batch_size: int = 32,
                    max_new_tokens: int = 24) -> list[str]:
    """Greedy continuation of each plain-text prompt to the end of its first line, in left-padded batches."""
    import torch

    from eval.generate import stop_ids
    tokenizer.padding_side = "left"
    out: list[str] = [""] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                                 stop_strings=["\n"], tokenizer=tokenizer, pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=stop_ids(tokenizer), top_p=None, top_k=None, temperature=None)
        for j, i in enumerate(idx):
            reply = tokenizer.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out[i] = reply.strip("\n").split("\n")[0].strip()
    return out


def all_facts(facts_file: dict[str, Any]) -> list[Fact]:
    return [f for rel in facts_file["relations"].values() for f in rel["facts"]]


def known_main(args: argparse.Namespace) -> None:
    from eval.knowledge_probe import fewshot_prompt, has_answer, read_data
    from eval.models import device, load, resolve, run_info

    facts_path = args.data_dir / "facts.json"
    facts = all_facts(json.loads(facts_path.read_text(encoding="utf-8")))
    shots = read_data(FEWSHOT_FILE)
    prompts = [fewshot_prompt(shots, "en", question(f, "en")) for f in facts]
    out: dict[str, Any] = {"facts_sha256": sha256(facts_path), "fewshot": str(FEWSHOT_FILE.relative_to(ROOT)),
                           "question": "template 0 of each relation, English", "models": {}}
    dev = device(args.cpu)
    for name in args.models:
        spec = resolve(name, args.runs_dir)
        model, tokenizer = load(spec, args.cpu, args.dtype)
        start = time.time()
        replies = batched_fewshot(model, tokenizer, prompts, dev, args.batch_size)
        known = {f["id"]: has_answer(r, answers(f, "en")) for f, r in zip(facts, replies)}
        out["models"][name] = {"run": run_info(spec, model), "dtype": args.dtype,
                               "known": sum(known.values()), "of": len(facts),
                               "replies": {f["id"]: {"reply": r, "known": known[f["id"]]} for f, r in zip(facts, replies)}}
        log.info("%s: knows %d of %d facts in English (%.0f s)", name, sum(known.values()), len(facts), time.time() - start)
        del model
    write_json(args.data_dir / "known.json", out)
    print(f"wrote {args.data_dir / 'known.json'}")


# ---------------------------------------------------------------- build

def split_of(fact: Fact) -> str:
    if not BY_NAME[fact["relation"]].trained:
        return "probe"
    return "probe" if hash_unit("crosslingual-split:" + fact["id"]) < PROBE_SHARE else "train"


def sft_facts(facts: Sequence[Fact], known: dict[str, set[str]]) -> list[Fact]:
    """The SFT split's facts that every start model knows, at most MAX_SFT_FACTS per relation (in hash order)."""
    out: list[Fact] = []
    taken: Counter = Counter()
    for f in sorted(facts, key=lambda f: hash_unit("crosslingual-cap:" + f["id"])):
        if split_of(f) == "train" and all(f["id"] in k for k in known.values()) and taken[f["relation"]] < MAX_SFT_FACTS:
            out.append(f)
            taken[f["relation"]] += 1
    return sorted(out, key=lambda f: f["id"])


def examples(fact: Fact) -> list[dict[str, Any]]:
    """The six SFT conversations of one fact (COMBOS); the phrasing of each is chosen by a hash."""
    t = text()
    out = []
    for combo in COMBOS:
        key = f"{fact['id']}:{combo}"
        first = combo[:2]
        q = question(fact, first, pick(key + ":q", len(templates(fact, first, "q"))))
        k = pick(key + ":a", len(templates(fact, "en", "a")))          # the same answer form in both languages
        if combo in ("ur", "en"):
            msgs, langs = [("user", q), ("assistant", answer(fact, first, k))], [first]
        elif combo in ("en>ur", "ur>en"):
            other = combo[3:]
            ask = t["answer_in"][other][pick(key + ":i", len(t["answer_in"][other]))]
            msgs, langs = [("user", f"{q} {ask}"), ("assistant", answer(fact, other, k))], [other]
        else:
            other = combo[3:]
            then = t["then_in"][other][pick(key + ":i", len(t["then_in"][other]))]
            msgs = [("user", q), ("assistant", answer(fact, first, k)), ("user", then), ("assistant", answer(fact, other, k))]
            langs = [first, other]
        out.append({"id": key, "task": f"crosslingual {combo}", "relation": fact["relation"], "fact": fact["id"],
                    "messages": [{"role": r, "content": c} for r, c in msgs], "reply_langs": langs})
    return out


def wrong_objects(fact: Fact, pool: Sequence[Fact], n: int = 3) -> list[Fact]:
    """n facts of the relation with other objects (and other labels, in both languages), in a hash order fixed by
    the fact: their objects are the probe's wrong options."""
    seen = {fact["o_en"], fact["o_ur"]}
    out: list[Fact] = []
    for f in sorted(pool, key=lambda f: hash_unit(f"options:{fact['id']}:{f['o']}")):
        if f["o"] != fact["o"] and f["o_en"] not in seen and f["o_ur"] not in seen:
            out.append(f)
            seen |= {f["o_en"], f["o_ur"]}
            if len(out) == n:
                return out
    raise ValueError(f"{fact['relation']}: fewer than {n + 1} different objects")


def probe_item(fact: Fact, pool: Sequence[Fact]) -> dict[str, Any]:
    wrong = wrong_objects(fact, pool)
    return {"id": fact["id"], "relation": fact["relation"], "trained": BY_NAME[fact["relation"]].trained,
            **{lang: {"question": question(fact, lang), "answers": answers(fact, lang),
                      "options": [fact[f"o_{lang}"], *(w[f"o_{lang}"] for w in wrong)]} for lang in ("en", "ur")}}


def build_main(args: argparse.Namespace) -> None:
    facts_path, known_path = args.data_dir / "facts.json", args.data_dir / "known.json"
    facts_file = json.loads(facts_path.read_text(encoding="utf-8"))
    known_file = json.loads(known_path.read_text(encoding="utf-8"))
    if known_file["facts_sha256"] != sha256(facts_path):
        raise SystemExit(f"{known_path} was made from another facts.json: run `known` again")
    missing = [m for m in KNOWN_MODELS if m not in known_file["models"]]
    if missing:
        raise SystemExit(f"{known_path} lacks {', '.join(missing)}")
    known = {m: {k for k, v in known_file["models"][m]["replies"].items() if v["known"]} for m in KNOWN_MODELS}
    facts = all_facts(facts_file)
    by_relation: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        by_relation[f["relation"]].append(f)

    chosen = sft_facts(facts, known)
    sft = [e for f in chosen for e in examples(f)]
    probe = [probe_item(f, by_relation[f["relation"]]) for f in facts
             if split_of(f) == "probe" and f["id"] in known["base"]]
    args.data_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.data_dir / "sft.jsonl"
    with open(sft_path, "w", encoding="utf-8") as fh:
        for e in sft:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    write_json(args.probe, {"note": "Held-out facts for eval/fact_probe.py, made by prep/crosslingual.py build from "
                                    "Wikidata (CC0). trained: the relation is in the cross-lingual SFT data (not the fact).",
                            "fewshot": str(FEWSHOT_FILE.relative_to(ROOT)), "items": probe})

    summary: dict[str, Any] = {"facts": {"file": "data/crosslingual/facts.json", "sha256": sha256(facts_path),
                                         "fetched_utc": facts_file["fetched_utc"]},
                               "known": {m: {"knows": len(known[m]), "of": len(facts)} for m in KNOWN_MODELS},
                               "relations": {}, "sft": {"file": "data/crosslingual/sft.jsonl", "sha256": sha256(sft_path),
                                                        "examples": len(sft), "facts": len(chosen),
                                                        "max_facts_per_relation": MAX_SFT_FACTS, "combos": list(COMBOS)},
                               "probe": {"file": str(args.probe.relative_to(ROOT)) if args.probe.is_relative_to(ROOT) else str(args.probe),
                                         "sha256": sha256(args.probe), "items": len(probe)}}
    for name, rel in facts_file["relations"].items():
        fs = by_relation[name]
        both = [f for f in fs if all(f["id"] in known[m] for m in KNOWN_MODELS)]
        summary["relations"][name] = {
            "trained": rel["trained"], "rows": rel["rows"], "subjects": rel["subjects"], "dropped": rel["dropped"],
            "facts": len(fs), **{f"known_{m}": sum(f["id"] in known[m] for f in fs) for m in KNOWN_MODELS},
            "known_both": len(both), "known_both_train_split": sum(split_of(f) == "train" for f in both),
            "sft_facts": sum(f["relation"] == name for f in chosen),
            "probe_items": sum(split_of(f) == "probe" and f["id"] in known["base"] for f in fs)}
    write_json(args.summary, summary)
    print(f"{len(sft):,} SFT examples from {len(sft) // len(COMBOS):,} facts -> {sft_path}; {len(probe)} probe items -> {args.probe}")
    for name, r in summary["relations"].items():
        print(f"  {name:18} facts {r['facts']:4}  known base {r['known_base']:4} cpt {r['known_cpt-u75']:4} both {r['known_both']:4}"
              f"  sft {r['sft_facts']:4}  probe {r['probe_items']:4}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["fetch", "known", "build"])
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--pause", type=float, default=3.0, help="fetch: seconds between queries")
    p.add_argument("--refresh", action="store_true", help="fetch: query again even where data/crosslingual/raw/ has the rows")
    p.add_argument("--models", nargs="+", default=list(KNOWN_MODELS), help="known: the start models (eval/models.py names)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--dtype", default="fp32")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--probe", type=Path, default=PROBE_FILE)
    p.add_argument("--summary", type=Path, default=SUMMARY_FILE)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"fetch": fetch_main, "known": known_main, "build": build_main}[args.command](args)


if __name__ == "__main__":
    main()
