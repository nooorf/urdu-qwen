"""Step 11: the weights on the Hugging Face Hub, each with a model card made from results/ (CLAUDE.md rule 4).

    python kaggle_runs/push.py weights session5 --runs cpt-sft            # runs/cpt-sft/final, merged
    python kaggle_runs/push.py weights session3 --runs cpt-u75 --folders final
    python hub/upload.py stage --user <hf-user>       # -> runs/hub/<repo>/ (weights, config, README.md)
    python hub/upload.py check                        # CPU: adapters rebuild the merged model; replies stop
    hf auth login                                     # once, with a write token
    python hub/upload.py push --user <hf-user>        # create the repos (public) and upload runs/hub/
    python hub/upload.py push --user <hf-user> --only README.md       # a card update

Three repos, as plan.md Step 11 lists them:
    <user>/qwen2.5-0.5b-urdu-en-chat     the final model: cpt-sft merged (bf16); loads with transformers alone
    <user>/qwen2.5-0.5b-urdu-cpt-lora    the CPT adapter (cpt-u75) on Qwen/Qwen2.5-0.5B
    <user>/qwen2.5-0.5b-urdu-en-sft-lora the SFT adapter (cpt-sft) and token_rows.safetensors, on the CPT model
                                         (Qwen2.5-0.5B with the CPT adapter merged, in bf16)

The adapters' configs name Kaggle paths as their base; staging points them at the Hub instead: the CPT adapter at
Qwen/Qwen2.5-0.5B (pinned revision), the SFT adapter at the CPT adapter repo, whose card shows how to build the CPT
model from it. Public, for research use only (decisions.md: Makhzan in the CPT corpus; non-commercial SFT sources).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("hub")

BASE = "Qwen/Qwen2.5-0.5B"
CPT_RUN, SFT_RUN = "cpt-u75", "cpt-sft"
REPOS = {"chat": "qwen2.5-0.5b-urdu-en-chat", "cpt": "qwen2.5-0.5b-urdu-cpt-lora",
         "sft": "qwen2.5-0.5b-urdu-en-sft-lora"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
MERGED_FILES = ("config.json", "generation_config.json", "model.safetensors", *TOKENIZER_FILES)
ROWS_FILE = "token_rows.safetensors"
STAGE = ROOT / "runs" / "hub"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage", help="build runs/hub/<repo>/ with the weights and the model cards")
    s.add_argument("--user", required=True, help="Hugging Face user or organization")
    s.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    s.add_argument("--results", type=Path, default=ROOT / "results")
    s.add_argument("--out", type=Path, default=STAGE)
    s.add_argument("--code-url", default="", help="link to the code repository, if public")
    c = sub.add_parser("check", help="CPU: rebuild the merged model from the adapters; check the replies stop")
    c.add_argument("--stage", type=Path, default=STAGE)
    c.add_argument("--out", type=Path, default=ROOT / "results" / "hub_check.json")
    u = sub.add_parser("push", help="create the repos and upload the staged folders")
    u.add_argument("--user", required=True)
    u.add_argument("--stage", type=Path, default=STAGE)
    u.add_argument("--private", action="store_true", help="create the repos private (default: public)")
    u.add_argument("--only", nargs="+", help="upload only these files, e.g. README.md (a card update)")
    return p.parse_args(argv)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_id(user: str, key: str) -> str:
    return f"{user}/{REPOS[key]}"


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------- facts for the cards

def facts(results: Path, runs_dir: Path) -> dict[str, Any]:
    """Every number the cards show, read from results/ and the runs' config files."""
    q1, q2 = read_json(results / "q1.json"), read_json(results / "q2.json")
    cpt_data, sft_data = read_json(results / "cpt_data.json"), read_json(results / "sft_data.json")
    replay = read_json(results / "english_replay.json")
    cpt_cfg = read_json(runs_dir / CPT_RUN / "config.json")
    sft_cfg = read_json(runs_dir / SFT_RUN / "config.json")
    return {"q1": q1, "q2": q2, "cpt_data": cpt_data, "sft_data": sft_data, "replay": replay,
            "cpt_cfg": cpt_cfg, "sft_cfg": sft_cfg}


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def f2(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def front_matter(meta: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in meta.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"- {v}" for v in value)
        else:
            lines.append(f"{key}: {value}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def training_section(f: dict[str, Any]) -> str:
    cpt_a, sft_a = f["cpt_cfg"]["args"], f["sft_cfg"]["args"]
    cpt_d, sft_d = f["cpt_cfg"]["derived"], f["sft_cfg"]["derived"]
    mix = f["cpt_data"]["mixes"][f["q1"]["choice"]["mix"]]
    run = f["q1"]["runs"][f["q1"]["choice"]["mix"]]
    sft_run = f["q2"]["sft"][SFT_RUN]
    tot = f["sft_data"]["totals"]["train"]
    return f"""## How it was made

**1. Continual pre-training (CPT)** of [{BASE}](https://huggingface.co/{BASE}) with LoRA, next-token prediction on
{mix['tokens'] / 1e6:.1f}M tokens: {mix['urdu']['tokens'] / 1e6:.1f}M Urdu tokens from our Assignment 1 Urdu corpus and
{mix['english']['tokens'] / 1e6:.1f}M English tokens of replay from
[{f['replay']['dataset']}](https://huggingface.co/datasets/{f['replay']['dataset']}) ({100 * mix['urdu_share']:.0f}% Urdu).
The Urdu share was chosen by an ablation (below). LoRA r {cpt_a['lora_r']}, alpha {cpt_a['lora_alpha']}, dropout
{cpt_a['lora_dropout']} on {', '.join(cpt_a['lora_targets'])}; sequence length {cpt_a['seq_len']}; {cpt_d['tokens_per_step']:,}
tokens per step for {run['steps']} steps; learning rate {cpt_a['lr']} with {cpt_a['warmup_frac']:.0%} warmup; seed
{cpt_a['seed']}; {run['precision']} mixed precision on 2 x T4 ({run['runtime_hours']:.1f} h). The adapter was merged
into the base in bf16.

**2. Supervised fine-tuning (SFT)** of the CPT model with LoRA on {tot['examples']:,} bilingual chat examples
({tot['tokens'] / 1e6:.2f}M tokens, {100 * tot['urdu_share_tokens']:.0f}% Urdu by tokens, {tot['multi_turn']:,} multi-turn) in
Qwen's ChatML template, loss on the assistant turns only. LoRA r {sft_a['lora_r']}, alpha {sft_a['lora_alpha']},
dropout {sft_a['lora_dropout']}, same modules; {sft_a['epochs']:g} epochs, {sft_a['global_batch']} conversations per step
({sft_run['steps']} steps), learning rate {sft_a['lr']}, max length {sft_a['max_length']}, seed {sft_a['seed']}
({sft_run['runtime_hours']:.1f} h). The embedding rows of `<|im_start|>` and `<|im_end|>` were trained too: in
Qwen2.5-0.5B (base) they are untrained, and with a tied output layer LoRA alone cannot teach the model to end its
turn. The SFT data was decontaminated against the evaluation prompts.
"""


def results_section(f: dict[str, Any]) -> str:
    q2 = f["q2"]
    models = q2["models"]
    names = {"base": f"{BASE} (base)", "instruct": "Qwen2.5-0.5B-Instruct", "cpt-u75": "after CPT only",
             "cpt-sft": "**this model** (CPT + SFT)", "sft-direct": "SFT only, no CPT (ablation)"}
    rows = []
    for key in ("base", "instruct", "cpt-u75", "cpt-sft", "sft-direct"):
        m = models[key]
        judge = m.get("judge")
        cells = [f2(judge[c]["overall"]) if judge else "-" for c in ("all", "ur", "en")]
        lang = f"{100 * m['in_language_rate']['all']:.0f}%" if "in_language_rate" in m else "-"
        rows.append(f"| {names[key]} | {m['test_ppl']['ur']:.2f} | {m['test_ppl']['en']:.2f} | "
                    + " | ".join(cells) + f" | {lang} |")
    pair = q2["comparison"]["judge_overall_paired"]
    q1_rows = []
    for mix, r in f["q1"]["runs"].items():
        q1_rows.append(f"| {100 * r['urdu_share']:.0f}% | {r['test_ppl']['ur']:.2f} ({pct(r['test_ppl_change']['ur'])}) | "
                       f"{r['test_ppl']['en']:.2f} ({pct(r['test_ppl_change']['en'])}) |")
    base = f["q1"]["reference"]["base"]
    judge_name = q2["control"]["judge"]["model"].split("@")[0]
    auto = q2["models"]
    agree_text = (f"The judge's scores were not checked against human ratings, and a 4-bit 12B judge reads Urdu less "
                  f"reliably than English. Measures that need no judge point the same way on Urdu: perplexity "
                  f"(above) and chrF++ against the reference Urdu summaries "
                  f"({auto[SFT_RUN]['chrf++']['summarization/ur']:.1f} for this model, "
                  f"{auto['sft-direct']['chrf++']['summarization/ur']:.1f} without CPT).")
    return f"""## Evaluation

Test perplexity on held-out text (Urdu: the corpus's test split; English: held-out FineWeb), 1M tokens each, fp32.
Judge: [{judge_name}](https://huggingface.co/{judge_name}) (4-bit) scoring replies to 72 prompts (question answering,
summarization and translation; 36 Urdu, 36 English) for accuracy, fluency and instruction following, 1-5, averaged.
"In language": replies in the prompt's language. Greedy decoding, up to 512 new tokens.

| Model | Urdu PPL | English PPL | Judge, all | Judge, Urdu | Judge, English | In language |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

**Does CPT before SFT help?** Against the same SFT without CPT, the judge's paired difference per prompt is
{pair['ur']['mean_difference']:+.2f} on Urdu (95% interval {pair['ur']['ci95'][0]:+.2f} to {pair['ur']['ci95'][1]:+.2f}) and
{pair['en']['mean_difference']:+.2f} on English ({pair['en']['ci95'][0]:+.2f} to {pair['en']['ci95'][1]:+.2f}); Urdu perplexity
is {-100 * q2['comparison']['test_ppl_change']['ur']:.0f}% lower.

**How much Urdu in CPT?** Test perplexity after CPT alone, against the base model (Urdu {base['ur']:.2f}, English
{base['en']:.2f}):

| Urdu share | Urdu PPL | English PPL |
|---|---|---|
{chr(10).join(q1_rows)}

{100 * f['q1']['runs'][f['q1']['choice']['mix']]['urdu_share']:.0f}% was chosen: {f['q1']['choice']['rule']}.

{agree_text}
"""


def limits_section(f: dict[str, Any]) -> str:
    m = f["q2"]["models"][SFT_RUN]
    hall = m["hallucination"]
    tr = {who: f["q2"]["models"][who]["judge"] for who in (SFT_RUN, "instruct")}
    return f"""## Limitations

- A 0.5B model: it often states false facts. The judge flagged a hallucination in
  {100 * hall['without_translation']:.0f}% of its question-answering and summarization replies.
- Translation is weak: the judge scored it {tr[SFT_RUN]['translation/ur']['overall']:.2f} into Urdu and
  {tr[SFT_RUN]['translation/en']['overall']:.2f} into English, out of 5 (Qwen2.5-0.5B-Instruct:
  {tr['instruct']['translation/ur']['overall']:.2f} and {tr['instruct']['translation/en']['overall']:.2f}).
- Some Urdu replies still repeat themselves; {m['hit_token_limit']['all']} of 72 test replies ran to the 512-token limit.
- No safety tuning beyond what the instruction data contains.
"""


def licence_section(f: dict[str, Any]) -> str:
    rows = [f"| [{s['repo']}](https://huggingface.co/datasets/{s['repo']}) | {s['group']} | {s['license']} | {s['made_by']} |"
            for s in f["sft_data"]["sources"].values()]
    return f"""## Data and licence: research use only

- **CPT, Urdu:** our Assignment 1 corpus, which includes text that may be used for research only. The corpus is not
  published.
- **CPT, English replay:** [{f['replay']['dataset']}](https://huggingface.co/datasets/{f['replay']['dataset']})
  ({f['replay']['licence']}).
- **SFT** (Urdu and English instruction data):

| Source | Language | Licence | How it was made |
|---|---|---|---|
{chr(10).join(rows)}

Two sources are non-commercial (CC-BY-NC) and the replies of urdu-instruct and Bactrian-X come from OpenAI models,
so these weights are released **for research use only**, not for commercial use. The base model,
[{BASE}](https://huggingface.co/{BASE}), is Apache-2.0.
"""


def about(code_url: str) -> str:
    code = f" Code: {code_url}." if code_url else ""
    return f"Semester project, CS 417 (NUST SEECS).{code}\n"


CHAT_USAGE = """## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)
messages = [{{"role": "user", "content": "Explain photosynthesis in two sentences."}}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Ask in Urdu for an Urdu answer and in English for an English one. The evaluation used the default system prompt
("You are a helpful assistant."), greedy decoding and a repetition penalty of 1.1.
"""

CPT_USAGE = """## Use

The adapter goes on [{base}](https://huggingface.co/{base}) at revision `{revision}`. To get the CPT model, which the
SFT adapter [{sft}](https://huggingface.co/{sft}) builds on, merge it and keep bf16, as training did:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{base}", revision="{revision}", dtype=torch.float32)
cpt = PeftModel.from_pretrained(base, "{repo}").merge_and_unload().to(torch.bfloat16)
tok = AutoTokenizer.from_pretrained("{base}", revision="{revision}")
```

This is a pre-trained (not chat) model: it continues text. For chat use [{chat}](https://huggingface.co/{chat}).
"""

SFT_USAGE = """## Use

The adapter goes on the CPT model: [{base}](https://huggingface.co/{base}) with the CPT adapter
[{cpt}](https://huggingface.co/{cpt}) merged in bf16. `token_rows.safetensors` holds the trained embedding rows of
`<|im_start|>` and `<|im_end|>`; without them the model does not stop. [{chat}](https://huggingface.co/{chat}) is
the result, merged, for use without peft.

```python
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{base}", revision="{revision}", dtype=torch.float32)
cpt = PeftModel.from_pretrained(base, "{cpt}").merge_and_unload().to(torch.bfloat16).to(torch.float32)
rows = load_file(hf_hub_download("{repo}", "token_rows.safetensors"))
with torch.no_grad():
    cpt.get_input_embeddings().weight[rows["ids"]] = rows["rows"]      # tied: the output layer too
model = PeftModel.from_pretrained(cpt, "{repo}")
tok = AutoTokenizer.from_pretrained("{repo}")
```
"""


def card_chat(f: dict[str, Any], user: str, code_url: str) -> str:
    meta = {"license": "other", "license_name": "research-use-only", "language": ["ur", "en"],
            "base_model": BASE, "pipeline_tag": "text-generation", "library_name": "transformers",
            "tags": ["urdu", "bilingual", "qwen2", "continual-pretraining", "sft", "lora"]}
    return (front_matter(meta) + f"""# Qwen2.5-0.5B Urdu-English chat

A bilingual Urdu-English chat model: [{BASE}](https://huggingface.co/{BASE}) after continual pre-training on Urdu
text with English replay, then instruction tuning on Urdu and English chat data. It answers in the language it is
asked in. LoRA adapters merged into the weights (bf16); the adapters are in
[{repo_id(user, 'cpt')}](https://huggingface.co/{repo_id(user, 'cpt')}) and
[{repo_id(user, 'sft')}](https://huggingface.co/{repo_id(user, 'sft')}). {about(code_url)}
""" + CHAT_USAGE.format(repo=repo_id(user, "chat")) + "\n" + training_section(f) + "\n" + results_section(f) + "\n"
            + limits_section(f) + "\n" + licence_section(f))


def card_cpt(f: dict[str, Any], user: str, code_url: str) -> str:
    revision = f["cpt_cfg"]["args"]["revision"]
    meta = {"license": "other", "license_name": "research-use-only", "language": ["ur", "en"], "base_model": BASE,
            "library_name": "peft", "pipeline_tag": "text-generation",
            "tags": ["urdu", "lora", "continual-pretraining", "qwen2"]}
    return (front_matter(meta) + f"""# Qwen2.5-0.5B Urdu CPT LoRA adapter

The continual pre-training stage of [{repo_id(user, 'chat')}](https://huggingface.co/{repo_id(user, 'chat')}):
a LoRA adapter for [{BASE}](https://huggingface.co/{BASE}) trained on Urdu text with English replay. {about(code_url)}
""" + CPT_USAGE.format(base=BASE, revision=revision, repo=repo_id(user, "cpt"), sft=repo_id(user, "sft"),
                       chat=repo_id(user, "chat")) + "\n" + training_section(f) + "\n" + results_section(f) + "\n"
            + licence_section(f))


def card_sft(f: dict[str, Any], user: str, code_url: str) -> str:
    revision = f["cpt_cfg"]["args"]["revision"]
    meta = {"license": "other", "license_name": "research-use-only", "language": ["ur", "en"],
            "base_model": repo_id(user, "cpt"), "library_name": "peft", "pipeline_tag": "text-generation",
            "tags": ["urdu", "bilingual", "lora", "sft", "qwen2"]}
    return (front_matter(meta) + f"""# Qwen2.5-0.5B Urdu-English SFT LoRA adapter

The instruction-tuning stage of [{repo_id(user, 'chat')}](https://huggingface.co/{repo_id(user, 'chat')}): a LoRA
adapter and two trained embedding rows, on top of the CPT model. {about(code_url)}
""" + SFT_USAGE.format(base=BASE, revision=revision, cpt=repo_id(user, "cpt"), repo=repo_id(user, "sft"),
                       chat=repo_id(user, "chat")) + "\n" + training_section(f) + "\n" + results_section(f) + "\n"
            + limits_section(f) + "\n" + licence_section(f))


# ---------------------------------------------------------------- stage

def copy_files(src: Path, dest: Path, names: tuple[str, ...]) -> None:
    for name in names:
        if not (src / name).exists():
            raise SystemExit(f"{src / name} is missing: download it with kaggle_runs/push.py weights")
        shutil.copy2(src / name, dest / name)


def point_adapter(folder: Path, base: str, revision: str | None) -> None:
    """Points adapter_config.json at a Hub base instead of the Kaggle path it was trained from."""
    path = folder / "adapter_config.json"
    cfg = read_json(path)
    cfg["base_model_name_or_path"], cfg["revision"] = base, revision
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def cmd_stage(args: argparse.Namespace) -> dict[str, Any]:
    f = facts(args.results, args.runs_dir)
    if args.out.exists():
        shutil.rmtree(args.out)
    folders = {key: args.out / name for key, name in REPOS.items()}
    for folder in folders.values():
        folder.mkdir(parents=True)
    cpt_final, sft_final, merged = (args.runs_dir / CPT_RUN / "final", args.runs_dir / SFT_RUN / "final",
                                    args.runs_dir / SFT_RUN / "merged")
    copy_files(merged, folders["chat"], MERGED_FILES)
    copy_files(cpt_final, folders["cpt"], ADAPTER_FILES)
    point_adapter(folders["cpt"], BASE, f["cpt_cfg"]["args"]["revision"])
    copy_files(sft_final, folders["sft"], (*ADAPTER_FILES, ROWS_FILE, "generation_config.json", *TOKENIZER_FILES))
    point_adapter(folders["sft"], repo_id(args.user, "cpt"), None)
    (folders["chat"] / "README.md").write_text(card_chat(f, args.user, args.code_url), encoding="utf-8")
    (folders["cpt"] / "README.md").write_text(card_cpt(f, args.user, args.code_url), encoding="utf-8")
    (folders["sft"] / "README.md").write_text(card_sft(f, args.user, args.code_url), encoding="utf-8")
    manifest = {"user": args.user, "git_commit": git_commit(),
                "repos": {repo_id(args.user, key): {p.name: sha256(p) for p in sorted(folder.iterdir())}
                          for key, folder in folders.items()}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for rid, files in manifest["repos"].items():
        log.info("%s: %s", rid, ", ".join(files))
    return manifest


# ---------------------------------------------------------------- check

PROBES = [("en", "What is the capital of France? Answer in one sentence."),
          ("ur", "".join(map(chr, (0x67E, 0x627, 0x6A9, 0x633, 0x62A, 0x627, 0x646, 0x20, 0x6A9, 0x627, 0x20, 0x62F,
                                   0x627, 0x631, 0x627, 0x644, 0x62D, 0x6A9, 0x648, 0x645, 0x62A, 0x20, 0x6A9, 0x648,
                                   0x646, 0x20, 0x633, 0x627, 0x20, 0x634, 0x6C1, 0x631, 0x20, 0x6C1, 0x6D2, 0x61F))))]
# The Urdu probe asks for the capital of Pakistan; its characters are built from code points (CLAUDE.md).


def cmd_check(args: argparse.Namespace) -> dict[str, Any]:
    """Rebuilds the chat model from the staged adapters, as the SFT card's code does, and compares it with the
    staged merged weights; then checks that the merged model's replies end at <|im_end|>."""
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train.runinfo import write_json
    manifest = read_json(args.stage / "manifest.json")
    chat, cpt_dir, sft_dir = (args.stage / REPOS[k] for k in ("chat", "cpt", "sft"))
    cpt_cfg = read_json(cpt_dir / "adapter_config.json")
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=cpt_cfg["revision"], dtype=torch.float32)
    cpt = PeftModel.from_pretrained(base, str(cpt_dir)).merge_and_unload().to(torch.bfloat16).to(torch.float32)
    rows = load_file(str(sft_dir / ROWS_FILE))
    with torch.no_grad():
        cpt.get_input_embeddings().weight[rows["ids"]] = rows["rows"]
    rebuilt = PeftModel.from_pretrained(cpt, str(sft_dir)).merge_and_unload().to(torch.bfloat16)
    merged = load_file(str(chat / "model.safetensors"))
    state = rebuilt.state_dict()
    diffs = {}
    for name, tensor in merged.items():
        mine = state.get(name)
        if mine is None:
            raise SystemExit(f"rebuilt model has no tensor {name}")
        diffs[name] = (mine.float() - tensor.float()).abs().max().item()
    worst = max(diffs, key=diffs.get)
    del rebuilt, cpt, base, state

    tok = AutoTokenizer.from_pretrained(str(chat))
    model = AutoModelForCausalLM.from_pretrained(str(chat), dtype=torch.float32)
    replies = []
    for lang, text in PROBES:
        inputs = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True)
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False, repetition_penalty=1.1)
        new = out[0, inputs["input_ids"].shape[1]:]
        replies.append({"lang": lang, "reply": tok.decode(new, skip_special_tokens=True), "new_tokens": len(new),
                        "stopped": int(new[-1]) in set(model.generation_config.eos_token_id or [])})
    result = {"stage_manifest": manifest, "tensors": len(diffs), "max_abs_difference": diffs[worst],
              "worst_tensor": worst, "tensors_identical": sum(d == 0 for d in diffs.values()), "replies": replies}
    write_json(args.out, result)
    log.info("rebuilt vs merged: %d tensors, %d identical, largest difference %.3g (%s)", len(diffs),
             result["tensors_identical"], diffs[worst], worst)
    for r in replies:
        log.info("%s reply (%d tokens, stopped %s): %s", r["lang"], r["new_tokens"], r["stopped"], r["reply"][:200])
    if not all(r["stopped"] for r in replies):
        raise SystemExit("a probe reply did not stop at <|im_end|>")
    return result


# ---------------------------------------------------------------- push

def cmd_push(args: argparse.Namespace) -> list[str]:
    from huggingface_hub import HfApi
    api = HfApi()
    manifest = read_json(args.stage / "manifest.json")
    if manifest["user"] != args.user:
        raise SystemExit(f"{args.stage} was staged for {manifest['user']}, not {args.user}: stage again")
    who = api.whoami()["name"]
    if who != args.user and args.user not in {o["name"] for o in api.whoami().get("orgs", [])}:
        raise SystemExit(f"logged in as {who}, who cannot write to {args.user}")
    urls = []
    commit = manifest.get("git_commit") or "unknown commit"
    for key, name in REPOS.items():
        rid = repo_id(args.user, key)
        api.create_repo(rid, repo_type="model", private=args.private, exist_ok=True)
        info = api.upload_folder(repo_id=rid, folder_path=str(args.stage / name), allow_patterns=args.only,
                                 commit_message=f"{'Update ' + ', '.join(args.only) if args.only else 'Upload'} "
                                                f"from urdu-qwen {commit[:12]}")
        urls.append(f"https://huggingface.co/{rid}")
        log.info("%s: %s", rid, getattr(info, "commit_url", info))
    return urls


def main(argv: list[str] | None = None) -> Any:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return {"stage": cmd_stage, "check": cmd_check, "push": cmd_push}[args.command](args)


if __name__ == "__main__":
    main()
