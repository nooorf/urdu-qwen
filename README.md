# Bilingual Urdu–English Qwen2.5-0.5B

Semester project, CS 417 (NUST SEECS). We adapt [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) into a bilingual Urdu–English chat model in two stages:
1. **Continual pre-training (CPT):** next-token training on our Assignment 1 Urdu corpus, mixed with an English replay buffer from FineWeb. The Q1 ablation uses LoRA on 30M tokens per mix; the final model trains all weights on 250M tokens.
2. **Supervised fine-tuning (SFT):** ChatML instruction tuning with LoRA on open Urdu and English instruction data, plus examples made here: Wikidata facts in both languages, a list of basic facts stated many times, what the model is, and "not sure" replies.

We compare the result with the base model and with Qwen2.5-0.5B-Instruct, using Urdu perplexity and LLM-as-a-judge scores on 60+ bilingual prompts. The ablations ask two questions: how the Urdu share of CPT data trades Urdu against English, and whether CPT followed by SFT beats SFT alone.

- The brief is in [docs/project_brief.md](docs/project_brief.md).
- The plan and the step list are in [docs/plan.md](docs/plan.md).
- Each decision and its evidence is in [docs/decisions.md](docs/decisions.md).

## Repository layout

| Path | Contents |
|---|---|
| `normalize.py` | Urdu normalization, reused from Assignment 1. Applied to the Urdu SFT data and the eval prompts so that they match the CPT corpus |
| `prep/` | corpus intake and audit, English replay buffer, CPT mixes, SFT data |
| `train/` | CPT and SFT trainers (transformers, peft, trl) |
| `eval/` | perplexity, generation, LLM-as-a-judge, language consistency; the eval prompts |
| `demo/` | Gradio bilingual chat |
| `report/` | technical report (4–6 pages) |
| `docs/` | brief, plan, decisions, the Assignment 1 data card and source licences |
| `tests/` | `pytest -q` |
| `data/`, `runs/`, `results/` | data and checkpoints (gitignored); `results/` holds the JSON every reported number comes from |

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

On a Kaggle or Colab GPU, keep the preinstalled torch and run `pip install -r requirements-gpu.txt`.

## Data

The Urdu corpus is the cleaned corpus from Assignment 1 (1,299.86 MB, 961,176 documents; [data card](docs/a1_data_card.md)). It is not in this repository. One source, Makhzan, may not be republished, so the files are shared privately. Put `train.txt`, `val.txt`, `test.txt`, `manifest.json` and `SHA256SUMS` in `data/a1/`, then check them:

```bash
cd data/a1 && shasum -a 256 -c SHA256SUMS --ignore-missing
```

## Pipeline

Each step's command, in order. Steps marked GPU run on Kaggle or Colab.

```bash
# Step 1: check the A1 corpus (integrity, leftover markup and noise, duplicates and leaks, Qwen tokenizer coverage)
.venv/bin/python prep/audit_a1.py          # about 10 min on an M2; writes results/a1_audit.json

# Step 2: English replay buffer from FineWeb sample-10BT (100 / 5 / 5 MB train / val / test, revision pinned)
.venv/bin/python prep/english_replay.py    # streams about 110 MB; writes data/english/ and results/english_replay.json

# Step 3: CPT token streams (Qwen ids, uint32): u50/u75/u100 at 30M tokens each + held-out val/test, Urdu and English
.venv/bin/python prep/build_cpt_data.py    # needs Steps 1-2; writes data/cpt/ and results/cpt_data.json

# Step 4 (GPU): CPT trainer; first a throughput benchmark, then one run per mix. Kaggle cells: docs/kaggle.md
python train/cpt.py --mix u75 --max-steps 20 --run-name bench     # throughput, memory, step-0 val losses
accelerate launch --num_processes 2 train/cpt.py --mix u75 --merge # full run on 2 GPUs -> runs/cpt-u75/

# Step 8: the 72 bilingual eval prompts (QA, summarization, translation; Urdu and English)
.venv/bin/python eval/build_prompts.py     # writes eval/prompts.jsonl and results/eval_prompts.json

# Step 6: bilingual SFT data from 8 pinned open sources, decontaminated against Step 8 and the held-out text
.venv/bin/python prep/build_sft_data.py    # needs Steps 1-3 and 8; writes data/sft/, results/sft_data.json, docs/sft_data_card.md

# Step 7 (GPU): SFT trainer, loss on assistant turns only. Q2 runs it from the base and from the chosen CPT checkpoint
accelerate launch --num_processes 2 train/sft.py --run-name sft-direct --merge
accelerate launch --num_processes 2 train/sft.py --model runs/cpt-u75/merged --run-name cpt-sft --merge

# Step 9 (GPU): held-out perplexity, replies to the eval prompts, and the LLM judge (Gemma 4 12B, 4-bit, free on Kaggle)
python eval/perplexity.py --models base instruct cpt-u50 cpt-u75 cpt-u100 sft-direct cpt-sft   # -> results/ppl/
python eval/generate.py --models base instruct sft-direct cpt-sft                              # -> results/generations/
python eval/judge.py run --mode pointwise --models base instruct sft-direct cpt-sft            # -> results/judge/
python eval/judge.py run --mode pairwise --pairs cpt-sft:sft-direct                           # Q2, both orders
# Step 9 (laptop): summaries
.venv/bin/python eval/auto_metrics.py        # language consistency, code-switching, chrF++ -> results/auto_metrics.json
.venv/bin/python eval/judge.py summarize     # -> results/judge_scores.json

# Step 10 (laptop): the Q2 table
.venv/bin/python eval/q2.py                  # -> results/q2.json

# Step 11: the weights on the Hugging Face Hub, with model cards made from results/
python kaggle_runs/push.py weights session5 --runs cpt-sft && python kaggle_runs/push.py weights session3 --runs cpt-u75 --folders final
.venv/bin/python hub/upload.py stage --user noorfatima4428 && .venv/bin/python hub/upload.py check
.venv/bin/python hub/upload.py push --user noorfatima4428
```

## The final pipeline

The steps above are the first pipeline (v1: LoRA CPT on Kaggle, SFT data v1). Its Urdu answers were fluent but
often wrong, so the final model was built in further steps on one RTX 4090 (set `HF_HOME` to a cache of your own).
The report's Section 4.5 compares every pipeline; the reasons are in [docs/decisions.md](docs/decisions.md).

```bash
# The A1 corpus rebuilt from its public sources with A1's own code (the first copy was lost); held-out overlap check
.venv/bin/python prep/a1_rebuild.py                      # data/a1/, results/a1_rebuild.json
.venv/bin/python prep/heldout_overlap.py --sft-dirs data/sft-v1-rebuilt data/sft-v2 data/sft-v3 data/sft-v4 \
    --out data/a1/heldout_sft_overlap.txt --summary results/heldout_overlap.json

# Final CPT: all weights, 250M tokens at 75% Urdu, English replay from a 300 MB FineWeb sample (3.9 h)
.venv/bin/python prep/english_replay.py --train-mb 300 --split-mb 100 5 5 --out-dir data/english-cpt2 \
    --summary results/english_replay_cpt2.json
.venv/bin/python prep/build_cpt_data.py --english-dir data/english-cpt2 --out-dir data/cpt2 --budget 250000000 \
    --urdu-shares 0.75 --heldout-exclude data/a1/heldout_sft_overlap.txt --summary results/cpt2_data.json
.venv/bin/python train/cpt.py --mode full --lr 5e-5 --data-dir data/cpt2 --mix u75 --run-name cpt2-u75 \
    --micro-batch 4 --eval-every 50 --save-every 200
.venv/bin/python eval/cpt2.py                            # results/cpt2.json

# SFT data v5: v3's sources (prep/crosslingual.py makes the Wikidata facts) + basic facts, identity, "not sure"
.venv/bin/python prep/basics.py label && .venv/bin/python prep/basics.py build   # data/basics/, eval/basics_probe.json
.venv/bin/python prep/build_sft_data.py --mix v5         # data/sft-v5/, results/sft_data_v5.json, docs/sft_data_card_v5.md

# The two Q2 runs on v5 (about 40 min each): from the CPT model, and from the base model
.venv/bin/python train/sft.py --data-dir data/sft-v5 --model runs/cpt2-u75/final --revision "" --epochs 1 \
    --micro-batch 16 --run-name cpt2-sft-v5 --merge
.venv/bin/python train/sft.py --data-dir data/sft-v5 --epochs 1 --micro-batch 16 --run-name sft-direct-v5 --merge

# Evaluation (logs/vm/eval_queue_v5b.sh ran these, one GPU job at a time)
for m in cpt2-sft-v5 sft-direct-v5; do
  .venv/bin/python eval/generate.py --models $m --dtype fp32
  .venv/bin/python eval/fact_probe.py --models $m --dtype fp32          # 454 held-out Wikidata facts
  .venv/bin/python eval/basics_probe.py --models $m                     # taught facts in new wordings, untaught facts
  .venv/bin/python eval/perplexity.py --models $m --data-dir data/cpt2 --out-dir results/ppl_rebuild --dtype fp32
done
.venv/bin/python eval/judge.py run --mode pointwise --models sft-direct-v5 cpt2-sft-v5
.venv/bin/python eval/judge.py run --mode pairwise --pairs cpt2-sft-v5:sft-direct-v5 cpt2-sft-v5:cpt2-sft-v3
.venv/bin/python eval/judge.py summarize && .venv/bin/python eval/auto_metrics.py
.venv/bin/python eval/knowledge_probe.py --models sft-direct-v5 cpt2-sft-v5 --dtype fp32
.venv/bin/python eval/q2.py --first cpt2-sft-v5 --second sft-direct-v5 --cpt cpt2-u75 --ppl-dir results/ppl_rebuild \
    --out results/q2_v5.json                             # Q2 on the final data
.venv/bin/python eval/q2.py --first cpt2-sft-v5 --second cpt2-sft-v3 --cpt cpt2-u75 --varies data \
    --ppl-dir results/ppl_rebuild --out results/q2_pairs_v5.json         # v5 against v3 data, same CPT model
.venv/bin/python eval/basics_probe.py --rescore

# The final model on the Hub (needs `hf auth login` with a write token)
.venv/bin/python hub/upload_cpt2.py stage --user noorfatima4428 && .venv/bin/python hub/upload_cpt2.py check
.venv/bin/python hub/upload_cpt2.py push --user noorfatima4428
```

SFT v5 teaches, in other wordings, the nine facts that 18 of the 72 evaluation prompts ask for. Every score of the
final models is therefore also reported without those 18 prompts (`factual` and `other` in `results/judge_scores.json`).

## Models and demo

- `noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2`: the final model (`cpt2-sft-v5`: full CPT + SFT v5, merged). It is staged in `runs/hub-cpt2/` and goes up with `hub/upload_cpt2.py push`; until then use the local copy, `runs/cpt2-sft-v5/merged`.
- [noorfatima4428/qwen2.5-0.5b-urdu-en-chat](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-chat): the first chat model (v1: LoRA CPT + SFT, merged)
- [noorfatima4428/qwen2.5-0.5b-urdu-cpt-lora](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-cpt-lora): the v1 CPT LoRA adapter
- [noorfatima4428/qwen2.5-0.5b-urdu-en-sft-lora](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-sft-lora): the v1 SFT LoRA adapter

Research use only (see the model cards). The demo is a Gradio chat that runs on a laptop CPU (2-10 s a reply on an M2):

```bash
.venv/bin/python demo/app.py --model runs/cpt2-sft-v5/merged    # the local copy; then http://127.0.0.1:7860
.venv/bin/python demo/app.py                 # the Hub model, once uploaded (downloads 1 GB once)
```

The page has its own look (`demo/style.css`, `demo/ui.js`, `demo/star.svg`): warm black with a marigold accent
("ink"), or cream ("paper"; the button at the top right switches, and the browser remembers the choice). Urdu is set
in Nastaliq, each paragraph in its own direction; Enter sends, and a stop button ends a reply that runs on. The fonts
come from Google Fonts when the browser is online and fall back to the system's otherwise.

| Ink | Paper |
|---|---|
| ![The demo in its dark mood](docs/img/demo-ink.png) | ![The demo in its light mood](docs/img/demo-paper.png) |

## Report

`report/report.pdf` (6 pages) is generated: `report/build.py` reads every number from `results/`, draws the figures
(matplotlib, SVG), fills `report/template.html` and prints it to A4 with headless Chrome.

```bash
.venv/bin/python report/build.py             # report/report.pdf, report/report.html, report/figures/
.venv/bin/python report/build.py --no-pdf    # HTML only (no Chrome needed)
```

## Credits

The Urdu corpus and `normalize.py` come from Assignment 1, joint work with Syed Abdul Ahad: <https://github.com/syed-ahad13/LLM> (MIT).
