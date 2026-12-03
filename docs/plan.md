# Plan

The brief is [project_brief.md](project_brief.md). Decisions and their evidence go in [decisions.md](decisions.md).

**Where things run.** Data preparation and tests run on the laptop (Apple M2, 8 GB, no CUDA). Training and evaluation run on a free 16 GB GPU (Kaggle T4/P100 or Colab T4). The scripts are plain Python CLIs, and a thin notebook per stage calls them on Kaggle. A T4 has no bf16, so GPU runs use fp16 mixed precision.

**Models compared.**

| ID | Model | Used for |
|---|---|---|
| `base` | Qwen/Qwen2.5-0.5B, untouched | PPL before CPT; judge baseline (prompted with ChatML) |
| `instruct` | Qwen/Qwen2.5-0.5B-Instruct | official instruction-tuned baseline |
| `cpt-u{50,75,100}` | base + CPT LoRA at 50 / 75 / 100% Urdu, same token budget | Q1 |
| `sft-direct` | base + SFT | Q2 |
| `cpt-sft` | chosen CPT checkpoint + the same SFT | Q2; the final model |

## Steps

| Step | What | Where | Output |
|---|---|---|---|
| 0 | Scaffold: brief, plan, rules, A1 pieces we reuse (`normalize.py`, data card, source licences) | laptop | this repo |
| 1 | **A1 corpus intake + audit.** Fetch `train/val/test.txt` from the A1 Drive into `data/a1/`, verify SHA-256 against A1's `SHA256SUMS`. Re-audit for what the brief names: HTML or markup left over, malformed Unicode (U+FFFD, lone surrogates), control and noise characters, exact duplicates. Measure the Qwen tokenizer on Urdu vs English (bytes and words per token) to size the token budgets | laptop | `data/stats/a1_audit.json` |
| 2 | **English replay buffer.** Stream a FineWeb subset (`sample-10BT`), filter it (language score, length), exact dedup, keep disjoint train and held-out parts | laptop | `data/english/{train,val,test}.jsonl` |
| 3 | **CPT mixes.** Tokenize with Qwen's tokenizer, EOS after each document, pack into fixed-length blocks. One mix per Urdu share at the same total token budget. Val sets: A1 `val.txt` (Urdu) and held-out FineWeb (English) | laptop → private Kaggle dataset | `data/cpt/u{50,75,100}/train.bin`, `val_ur.bin`, `val_en.bin`, `meta.json` |
| 4 | **CPT trainer** `train/cpt.py`: transformers + peft LoRA, packed memmap dataset, periodic Urdu and English val loss, loss curves to JSON. Smoke test on the laptop with a tiny config | laptop (code), GPU (runs) | `runs/cpt-u*/` |
| 5 | **Q1 runs.** Three CPT runs that differ only in the Urdu share. Pick the CPT checkpoint for SFT from Urdu PPL vs English PPL | GPU | `results/q1.json` |
| 6 | **SFT data.** Open Urdu instruction data plus English instruction data, verified licences, about half each. Normalize the Urdu side with `normalize.py`, filter length and quality, dedup, check that the response language matches the prompt, decontaminate against the eval prompts | laptop | `data/sft/{train,val}.jsonl`, data card |
| 7 | **SFT trainer** `train/sft.py`: TRL `SFTTrainer`, ChatML (Qwen's own template), loss on assistant turns only, LoRA | laptop (code), GPU (runs) | `runs/sft-*` |
| 8 | **Eval set.** 60+ bilingual prompts: QA, summarization and translation, in Urdu and English, written or checked by hand, with references | laptop | `eval/prompts.jsonl` |
| 9 | **Eval code.** `eval/perplexity.py` (Urdu: A1 `test.txt`; English: held-out FineWeb), `eval/generate.py` (fixed decoding settings), `eval/judge.py` (LLM-as-a-judge, blind and order-shuffled), language-consistency metric (script of the reply vs the prompt) | laptop (code), GPU (runs) | `results/*.json` |
| 10 | **Q2 runs + final evaluation.** `sft-direct` vs `cpt-sft` with identical SFT data and settings; every model in the table above | GPU | `results/q2.json`, `results/judge/*.jsonl` |
| 11 | **Hugging Face Hub.** LoRA adapters (CPT, SFT) and a merged final model with model cards | laptop | Hub repos |
| 12 | **Demo.** Gradio bilingual chat (runs on CPU, so it also fits a free HF Space) | laptop | `demo/app.py` |
| 13 | **Report.** 4–6 pages: data statistics, hyperparameters, loss curves, PPL and judge results, Q1 and Q2 answers, failure cases (hallucination, code-switching, forgetting). Every number comes from `results/` | laptop | `report/report.pdf` |

## Experiments

**Q1: does more Urdu help Urdu fluency at the cost of English?** CPT with the Urdu share at 50, 75 and 100% (English replay 50, 25 and 0%); 75% is the brief's 20–30% replay. Fixed: total tokens, LoRA settings, learning-rate schedule, seed, data order within each language. Measured: Urdu PPL on A1 `test.txt`; English PPL on held-out FineWeb; base model PPL as the reference point. If the budget allows, a 90% run fills in the curve.

**Q2: does CPT then SFT beat SFT alone?** The same SFT data, settings and seed on `base` and on the chosen CPT checkpoint. Measured: judge scores per task and language, language consistency, and Urdu and English PPL after SFT.

**Token budget.** Fixed in Step 1 from two measurements: Qwen's tokens per Urdu byte, and LoRA training throughput on the target GPU. The working figure is 30M tokens per CPT run, about 2–3 h on a T4; the whole A1 corpus is far more than the free GPU hours allow.

## Open questions for the user

- **Judge model.** It must read Urdu well, so a strong hosted model. An API key and a few dollars cover about 400 judgments. Decided before Step 9.
- **GPU.** Kaggle (30 h/week, 12 h sessions) is assumed. A university GPU or Colab Pro changes the token budget and could allow full fine-tuning.
