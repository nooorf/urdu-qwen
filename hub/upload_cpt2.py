"""The final chat model (cpt2-sft-v5) on the Hugging Face Hub, with a model card made from results/ (CLAUDE.md
rule 4). The v1 repos of hub/upload.py are left as they are: the report describes them (Section 4.5).

    python hub/upload_cpt2.py stage --user <hf-user>   # -> runs/hub-cpt2/<repo>/ (weights, config, README.md)
    python hub/upload_cpt2.py check                    # the staged weights are the evaluated ones; replies stop
    hf auth login                                      # once, with a write token
    python hub/upload_cpt2.py push --user <hf-user>    # create the repo (public) and upload runs/hub-cpt2/
    python hub/upload_cpt2.py push --user <hf-user> --only README.md   # a card update

One repo: <user>/qwen2.5-0.5b-urdu-en-chat-cpt2, runs/cpt2-sft-v5/merged (bf16): Qwen2.5-0.5B after full-parameter
CPT on the rebuilt A1 corpus with English replay (cpt2-u75), then LoRA SFT on the v5 mix (v3 plus basic facts,
identity and "not sure" examples), merged. It loads with transformers alone. The CPT model itself is not published.
Public, for research use only (decisions.md: Makhzan in the CPT corpus; non-commercial SFT sources).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hub import upload  # noqa: E402
from hub.upload import BASE, CHAT_USAGE, MERGED_FILES, about, f2, front_matter, read_json, sha256  # noqa: E402

log = logging.getLogger("hub-cpt2")

# RUN is the published model; DIRECT_RUN the same SFT from the base model (Q2); BEFORE_RUN the same CPT model with the
# SFT mix that came before the basic facts.
RUN, CPT_RUN, DIRECT_RUN, BEFORE_RUN = "cpt2-sft-v5", "cpt2-u75", "sft-direct-v5", "cpt2-sft-v3"
DATA = "sft_data_v5"                      # results file of the SFT data RUN was trained on
COMPARISON = "q2_v5"                      # RUN against DIRECT_RUN: the same SFT, the start model differs
REPO = "qwen2.5-0.5b-urdu-en-chat-cpt2"
STAGE = ROOT / "runs" / "hub-cpt2"
# Rows of the card's table: (run, label)
ROWS = (("base", f"{BASE} (base)"), ("instruct", "Qwen2.5-0.5B-Instruct"),
        ("cpt-sft", "our first chat model (LoRA CPT, first SFT data)"),
        (BEFORE_RUN, "the same CPT, SFT data without the basic facts"),
        (DIRECT_RUN, "the same SFT data, no CPT"), (RUN, "**this model**"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage", help="build runs/hub-cpt2/<repo>/ with the weights and the model card")
    s.add_argument("--user", required=True, help="Hugging Face user or organization")
    s.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    s.add_argument("--results", type=Path, default=ROOT / "results")
    s.add_argument("--out", type=Path, default=STAGE)
    s.add_argument("--code-url", default="", help="link to the code repository, if public")
    c = sub.add_parser("check", help="the staged weights are the evaluated ones, and the replies stop")
    c.add_argument("--stage", type=Path, default=STAGE)
    c.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    c.add_argument("--out", type=Path, default=ROOT / "results" / "hub_check_cpt2.json")
    u = sub.add_parser("push", help="create the repo and upload the staged folder")
    u.add_argument("--user", required=True)
    u.add_argument("--stage", type=Path, default=STAGE)
    u.add_argument("--private", action="store_true", help="create the repo private (default: public)")
    u.add_argument("--only", nargs="+", help="upload only these files, e.g. README.md (a card update)")
    return p.parse_args(argv)


def repo_id(user: str) -> str:
    return f"{user}/{REPO}"


# ---------------------------------------------------------------- facts for the card

def facts(results: Path, runs_dir: Path) -> dict[str, Any]:
    """Every number the card shows, read from results/ and the run's config. Perplexities must all be on the
    test text results/cpt2.json names."""
    cpt2 = read_json(results / "cpt2.json")
    shas = cpt2["control"]["ppl_test_sha256"]
    ppl = {}
    for run, _ in ROWS:
        record = read_json(results / "ppl_rebuild" / f"{run}.json")
        got = {lang: v["sha256"] for lang, v in record["languages"].items()}
        if got != shas:
            raise SystemExit(f"results/ppl_rebuild/{run}.json scored other text than results/cpt2.json: {got}")
        ppl[run] = {lang: v["ppl"] for lang, v in record["languages"].items()}
    comparison = read_json(results / f"{COMPARISON}.json")
    if (comparison["comparison"]["first"], comparison["comparison"]["second"]) != (RUN, DIRECT_RUN):
        raise SystemExit(f"results/{COMPARISON}.json does not compare {RUN} with {DIRECT_RUN}")
    if comparison["control"]["ppl_test_sha256"] != shas:
        raise SystemExit(f"results/{COMPARISON}.json scored other text than results/cpt2.json")
    probe = read_json(results / "basics_probe.json")["models"]
    for run in (RUN, BEFORE_RUN):
        s = probe[run]["summary"]
        if s["eval_replies"] is None or s["fact_probe"] is None:
            raise SystemExit(f"results/basics_probe.json: {run} was not rescored after its replies and fact probe")
    return {"cpt2": cpt2, "ppl": ppl, "comparison": comparison, "sft_data": read_json(results / f"{DATA}.json"),
            "replay": read_json(results / "english_replay_cpt2.json"), "cpt_data": read_json(results / "cpt_data.json"),
            "rebuild": read_json(results / "a1_rebuild.json"), "basics": read_json(results / "basics.json"),
            "probe": probe,
            "judge": read_json(results / "judge_scores.json")["pointwise"],
            "auto": read_json(results / "auto_metrics.json")["models"],
            "fact_probe": read_json(results / "fact_probe.json"),
            "sft_cfg": read_json(runs_dir / RUN / "config.json")}


def training_section(f: dict[str, Any]) -> str:
    run, data = f["cpt2"]["run"], f["cpt2"]["data"]
    sft_a, sft_run, b = f["sft_cfg"]["args"], f["comparison"]["sft"][RUN], f["basics"]
    tot = f["sft_data"]["totals"]["train"]
    own = f["rebuild"]["missing_sources"]["own_scrape"]
    return f"""## How it was made

**1. Continual pre-training (CPT)** of [{BASE}](https://huggingface.co/{BASE}), all weights trained, next-token
prediction on {run['train_tokens'] / 1e6:.0f}M tokens: {data['urdu']['tokens'] / 1e6:.1f}M Urdu tokens
({data['urdu']['docs']:,} documents) from our Assignment 1 Urdu corpus and {data['english']['tokens'] / 1e6:.1f}M English
tokens of replay from [{f['replay']['dataset']}](https://huggingface.co/datasets/{f['replay']['dataset']}). The corpus
was rebuilt from its public sources with Assignment 1's code; our own crawl ({100 * own['share_of_bytes']:.1f}% of it)
is missing. Sequence length {run['seq_len']}; {run['global_batch_tokens']:,} tokens per step for {run['steps']:,}
steps; AdamW, learning rate {run['lr']:g}, {run['schedule']}, {run['warmup_steps']} warm-up steps; seed {run['seed']};
{run['precision']} autocast over fp32 weights on one RTX 4090 ({run['runtime_hours']:.1f} h).

**2. Supervised fine-tuning (SFT)** of that model with LoRA on {tot['examples']:,} bilingual chat examples
({tot['tokens'] / 1e6:.2f}M tokens, {100 * tot['urdu_share_tokens']:.0f}% Urdu by tokens, {tot['multi_turn']:,} multi-turn) in
Qwen's ChatML template, loss on the assistant turns only: open instruction sets, and examples made for this project
(the table at the end lists every source). The examples made here are {b['facts']['taught']} hand-written basic facts
(Pakistan, the calendar and numbers, the world, science, religion, Urdu literature), each asked several ways and
repeated so that the model sees it {b['facts']['urdu_exposures']} times in Urdu and {b['facts']['english_exposures']} in
English; questions about the model itself, greetings and thanks; Wikidata facts asked in both languages; and
{b['unsure']['train']['unsure unknown']:,} Urdu questions the model could not answer, answered with "I am not sure".
LoRA r {sft_a['lora_r']}, alpha {sft_a['lora_alpha']},
dropout {sft_a['lora_dropout']} on {', '.join(sft_a['lora_targets'])}; {sft_a['epochs']:g} epoch, {sft_a['global_batch']}
conversations per step ({sft_run['steps']} steps), learning rate {sft_a['lr']}, max length {sft_a['max_length']}, seed
{sft_a['seed']} ({sft_run['runtime_hours'] * 60:.0f} min). The embedding rows of `<|im_start|>` and `<|im_end|>` were
trained too, so the model ends its turn. The adapter was merged into the weights (bf16). No SFT example shares a
13-word sequence with an evaluation prompt or with the held-out test text. The basic facts do state, in other
wordings, the nine facts that 18 of our 72 evaluation prompts ask for, so the table below also gives the judge's
score without those prompts.
"""


def p_text(x: float) -> str:
    """A sign test's p-value after the letter p: "= 0.02", or "< 0.001" below that."""
    return "< 0.001" if x < 0.001 else f"= {x:.2g}"


def rsw(c: dict[str, int]) -> str:
    """A basics-probe cell in words."""
    return f"{c['right']} right, {c['unsure']} \"not sure\", {c['wrong']} wrong"


def results_section(f: dict[str, Any]) -> str:
    rows = []
    for run, label in ROWS:
        j = f["judge"].get(run)
        judge = [f"{f2(j[lang]['overall'])} / {f2(j[f'other/{lang}']['overall'])}" if j else "-" for lang in ("ur", "en")]
        cell = f["fact_probe"]["models"].get(run)
        fact = cell["summary"]["chat"]["ur"]["all"] if cell else None
        facts_text = f"{fact['correct']} ({fact['chance']:.0f})" if fact else "-"
        rows.append(f"| {label} | {f['ppl'][run]['ur']:.2f} | {f['ppl'][run]['en']:.2f} | {' | '.join(judge)} | "
                    f"{facts_text} |")
    comp = f["comparison"]["comparison"]
    pair, pw = comp["judge_overall_paired"], comp["judge_pairwise"]
    judge_name = f["comparison"]["control"]["judge"]["model"].split("@")[0]
    n_facts = f["fact_probe"]["items"]["n"]
    n_other = f["judge"][RUN]["other/ur"]["n"]
    now, before = f["probe"][RUN]["summary"], f["probe"][BEFORE_RUN]["summary"]
    taught, control = now["facts"]["taught"], now["facts"]["control"]["ur"]
    ident = now["identity"]["default_system"]
    return f"""## Evaluation

Test perplexity on held-out text, 1M tokens each, fp32: Urdu, the rebuilt corpus's test split (without the documents
that share text with any SFT set); English, held-out FineWeb. Judge: [{judge_name}](https://huggingface.co/{judge_name})
(4-bit) scoring replies to 72 prompts (question answering, summarization and translation; 36 Urdu, 36 English) for
accuracy, fluency and instruction following, 1-5, averaged; "other" is the score over the {n_other} prompts per
language that are not factual questions (this model's SFT data teaches the facts those ask for). Urdu facts: right
Urdu answers among {n_facts} Wikidata facts the base model answers in English, with what a random answer of the
right kind would get in brackets. Greedy decoding, up to 512 new tokens.

| Model | Urdu PPL | English PPL | Judge, Urdu: all / other | Judge, English: all / other | Urdu facts (chance) |
|---|---|---|---|---|---|
{chr(10).join(rows)}

**Does the CPT help?** Against the same SFT from the base model, the judge's paired difference per prompt is
{pair['ur']['mean_difference']:+.2f} on Urdu (95% interval {pair['ur']['ci95'][0]:+.2f} to {pair['ur']['ci95'][1]:+.2f},
sign test p {p_text(pair['ur']['sign_test_p'])}; pairwise {pw['ur']['wins']} wins, {pw['ur']['ties']} ties,
{pw['ur']['losses']} losses), {pair['other/ur']['mean_difference']:+.2f} on the Urdu prompts that are not factual
questions ({pair['other/ur']['ci95'][0]:+.2f} to {pair['other/ur']['ci95'][1]:+.2f}) and
{pair['en']['mean_difference']:+.2f} on English ({pair['en']['ci95'][0]:+.2f} to {pair['en']['ci95'][1]:+.2f}); Urdu
perplexity is {-100 * comp['test_ppl_change']['ur']:.0f}% lower.

**What the basic facts bought.** We asked each of the {taught['ur']['n']} taught facts in a wording that no training
example uses: the model answers {taught['ur']['right']} in Urdu and {taught['en']['right']} in English (the same CPT
model without these examples: {before['facts']['taught']['ur']['right']} and
{before['facts']['taught']['en']['right']}). Of {ident['ur']['n']} Urdu questions about itself and greetings it
answers {ident['ur']['right']} as intended (before: {before['identity']['default_system']['ur']['right']}). Of
{control['n']} basic facts it was not taught, asked in Urdu: {rsw(control)} (before:
{rsw(before['facts']['control']['ur'])}). Of {now['unseen']['all']['n']} Wikidata facts kept out of training, asked in
Urdu: {rsw(now['unseen']['all'])} (before: {rsw(before['unseen']['all'])}).

The judge's scores were not checked against human ratings, and a 4-bit 12B judge reads Urdu less reliably than
English; perplexity and the fact counts above do not depend on it.
"""


def limits_section(f: dict[str, Any]) -> str:
    m = f["comparison"]["models"][RUN]
    j = f["judge"][RUN]
    fact = f["fact_probe"]["models"][RUN]["summary"]["chat"]
    n = f["fact_probe"]["items"]["n"]
    s = f["probe"][RUN]["summary"]
    control, known = s["facts"]["control"]["ur"], s["unseen"]["known"]
    instruct = f["judge"]["instruct"]
    return f"""## Limitations

- A 0.5B model: outside the basic facts it was taught, it often states false facts, in Urdu more than in English.
  The judge flagged a hallucination in {100 * m['hallucination']['without_translation']:.0f}% of its
  question-answering and summarization replies and gave its Urdu replies {j['ur']['accuracy']:.2f} of 5 for accuracy
  ({j['other/ur']['accuracy']:.2f} without the factual questions). Of {n} Wikidata facts it answers
  {fact['en']['all']['correct']} right in English but {fact['ur']['all']['correct']} in Urdu.
- It says "not sure" only for the kinds of question it practised declining. Asked {control['n']} basic facts it was
  not taught, in Urdu, it declined {control['unsure']} and answered {control['wrong']} wrongly, and
  {s['facts']['control_taught_answer']['ur']} of those wrong answers repeat the answer of a fact it was taught: it
  learned the taught answers by heart. It also declines some questions it could answer: of {known['n']} kept-out
  facts the model before it always answered right, it declined {known['unsure']}.
- Its English summaries run longer than asked: the judge scored them {j['summarization/en']['overall']:.2f} of 5
  (Qwen2.5-0.5B-Instruct {instruct['summarization/en']['overall']:.2f}). Translation is weak too:
  {j['translation/ur']['overall']:.2f} into Urdu and {j['translation/en']['overall']:.2f} into English.
- Trained once, with one seed. No safety tuning beyond what the instruction data contains.
"""


def licence_section(f: dict[str, Any]) -> str:
    rows = []
    for s in f["sft_data"]["sources"].values():
        link = (f"[{s['repo']}](https://huggingface.co/datasets/{s['repo']})" if "/" in s["repo"] else s["repo"])
        rows.append(f"| {link} | {s['group']} | {s['license']} | {s['made_by']} |")
    nc = sorted({s["license"] for s in f["sft_data"]["sources"].values() if "-NC" in s["license"]})
    if not nc:
        raise SystemExit("no non-commercial SFT source: the card's research-only reason needs rewriting")
    return f"""## Data and licence: research use only

- **CPT, Urdu:** our Assignment 1 corpus, which includes text that may be used for research only. The corpus is not
  published.
- **CPT, English replay:** [{f['replay']['dataset']}](https://huggingface.co/datasets/{f['replay']['dataset']})
  under {f['replay']['licence']}.
- **SFT** (Urdu and English instruction data; x: made for this project, in both languages):

| Source | Language | Licence | How it was made |
|---|---|---|---|
{chr(10).join(rows)}

Some SFT data is non-commercial ({', '.join(nc)}) and the replies of urdu-instruct come from an OpenAI model, so
these weights are released **for research use only**, not for commercial use. The base model,
[{BASE}](https://huggingface.co/{BASE}), is Apache-2.0.
"""


def card(f: dict[str, Any], user: str, code_url: str) -> str:
    meta = {"license": "other", "license_name": "research-use-only", "language": ["ur", "en"],
            "base_model": BASE, "pipeline_tag": "text-generation", "library_name": "transformers",
            "tags": ["urdu", "bilingual", "qwen2", "continual-pretraining", "sft"]}
    v1 = upload.repo_id(user, "chat")
    times = f["cpt2"]["data"]["urdu"]["tokens"] / f["cpt_data"]["mixes"]["u75"]["urdu"]["tokens"]
    return (front_matter(meta) + f"""# Qwen2.5-0.5B Urdu-English chat

A bilingual Urdu-English chat model: [{BASE}](https://huggingface.co/{BASE}) after continual pre-training of all its
weights on Urdu text with English replay, then instruction tuning on Urdu and English chat data. It answers in the
language it is asked in, knows a list of basic facts in both languages, and can say what it is. Against our first
chat model, [{v1}](https://huggingface.co/{v1}), its pre-training saw {times:.0f} times as much Urdu and trained every
weight instead of a LoRA adapter, and its instruction data states basic facts many times in Urdu. It is a small
model: what it was not taught it often gets wrong (Limitations). {about(code_url)}
""" + CHAT_USAGE.format(repo=repo_id(user)) + "\n" + training_section(f) + "\n" + results_section(f) + "\n"
            + limits_section(f) + "\n" + licence_section(f))


# ---------------------------------------------------------------- stage, check, push

def cmd_stage(args: argparse.Namespace) -> dict[str, Any]:
    f = facts(args.results, args.runs_dir)
    if args.out.exists():
        shutil.rmtree(args.out)
    folder = args.out / REPO
    folder.mkdir(parents=True)
    upload.copy_files(args.runs_dir / RUN / "merged", folder, MERGED_FILES)
    (folder / "README.md").write_text(card(f, args.user, args.code_url), encoding="utf-8")
    manifest = {"user": args.user, "run": RUN, "git_commit": upload.git_commit(),
                "repos": {repo_id(args.user): {p.name: sha256(p) for p in sorted(folder.iterdir())}}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("%s: %s", repo_id(args.user), ", ".join(manifest["repos"][repo_id(args.user)]))
    return manifest


def cmd_check(args: argparse.Namespace) -> dict[str, Any]:
    """The staged weights are byte for byte the evaluated ones (runs/<RUN>/merged), and the staged model's replies
    to an English and an Urdu probe end at <|im_end|>."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train.runinfo import write_json
    manifest = read_json(args.stage / "manifest.json")
    folder = args.stage / REPO
    same = {name: sha256(folder / name) == sha256(args.runs_dir / manifest["run"] / "merged" / name)
            for name in MERGED_FILES}
    if not all(same.values()):
        raise SystemExit(f"staged files differ from runs/{manifest['run']}/merged: "
                         f"{[n for n, ok in same.items() if not ok]}")
    tok = AutoTokenizer.from_pretrained(str(folder))
    model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=torch.float32)
    replies = []
    for lang, text in upload.PROBES:
        inputs = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True)
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False, repetition_penalty=1.1)
        new = out[0, inputs["input_ids"].shape[1]:]
        replies.append({"lang": lang, "reply": tok.decode(new, skip_special_tokens=True), "new_tokens": len(new),
                        "stopped": int(new[-1]) in set(model.generation_config.eos_token_id or [])})
    result = {"stage_manifest": manifest, "same_as_evaluated": same, "replies": replies}
    write_json(args.out, result)
    for r in replies:
        log.info("%s reply (%d tokens, stopped %s): %s", r["lang"], r["new_tokens"], r["stopped"], r["reply"][:200])
    if not all(r["stopped"] for r in replies):
        raise SystemExit("a probe reply did not stop at <|im_end|>")
    return result


def cmd_push(args: argparse.Namespace) -> str:
    from huggingface_hub import HfApi
    api = HfApi()
    manifest = read_json(args.stage / "manifest.json")
    if manifest["user"] != args.user:
        raise SystemExit(f"{args.stage} was staged for {manifest['user']}, not {args.user}: stage again")
    me = api.whoami()
    if me["name"] != args.user and args.user not in {o["name"] for o in me.get("orgs", [])}:
        raise SystemExit(f"logged in as {me['name']}, who cannot write to {args.user}")
    rid = repo_id(args.user)
    commit = manifest.get("git_commit") or "unknown commit"
    api.create_repo(rid, repo_type="model", private=args.private, exist_ok=True)
    info = api.upload_folder(repo_id=rid, folder_path=str(args.stage / REPO), allow_patterns=args.only,
                             commit_message=f"{'Update ' + ', '.join(args.only) if args.only else 'Upload'} "
                                            f"from urdu-qwen {commit[:12]}")
    log.info("%s: %s", rid, getattr(info, "commit_url", info))
    return f"https://huggingface.co/{rid}"


def main(argv: list[str] | None = None) -> Any:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return {"stage": cmd_stage, "check": cmd_check, "push": cmd_push}[args.command](args)


if __name__ == "__main__":
    main()
