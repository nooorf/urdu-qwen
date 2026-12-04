# Status

Last updated 2026-12-04 (end of day). The plan is in [plan.md](plan.md), and the reasons behind each choice are in [decisions.md](decisions.md).

## Resume here (end of session 2026-12-04)

**Done today:** the A1 corpus rebuilt and verified byte for byte (`data/a1/`); Step 1 audit run (clean, no new filters); Step 3 CPT mixes built (`data/cpt/`); Step 6 SFT data written, tested and built (`data/sft/`, 39,106 train examples); Step 8 eval set built (72 prompts) and reviewed by the user; eval decontamination switched from 8-grams to 13-grams on evidence. Nothing is running in the background.

**Check first:** `git status`. The last commit message waiting to be used is the one for the data work (results/a1_audit.json, cpt_data.json, sft_data.json, docs/sft_data_card.md, decisions.md, status.md). If those files are still uncommitted, commit them (message: "Corpus rebuilt and verified; Step 1 audit, Step 3 mixes, Step 6 SFT data").

**Next:**
1. User: Kaggle setup and the Step 4 benchmark (items 2 and 3 below); send back both `metrics.json` files.
2. Claude: Step 7, the SFT trainer (`train/sft.py`, TRL, loss on assistant turns only), which needs no GPU to write and smoke-test.
3. User decision before Step 9: the judge model (a hosted model that reads Urdu well, plus an API key).

**Where things are outside this repo:** the A1 clone `~/Desktop/LLM/urdu-bpe/` (with the restored raw data and `data/final/`), the raw bundle `~/Desktop/LLM/urdu-bpe-share-20261012/` (the two Drive zips are still in `~/Downloads` and can be deleted), and the unzipped A1 submission `~/Desktop/urdu_bpe_456094/`. All of it is private (Makhzan): never upload or commit it.

## Done

| Step | What | State |
|---|---|---|
| 0 | Repo scaffold: brief, plan, rules, `normalize.py` and the data card reused from A1 | committed |
| 1 | `prep/audit_a1.py`: integrity, noise/HTML/Unicode checks, duplicates and leaks, Qwen tokenizer coverage | **run** 2026-12-04: corpus clean, no new filters; Urdu 2.67 bytes/token; `results/a1_audit.json` |
| 2 | `prep/english_replay.py`: FineWeb replay buffer | committed and **run**: `data/english/` holds 100 / 5 / 5 MB from 94 crawls; `results/english_replay.json` |
| 3 | `prep/build_cpt_data.py`: u50/u75/u100 mixes (30M tokens each) and held-out val/test streams | **run** 2026-12-04: `data/cpt/`; `results/cpt_data.json` |
| 4 | `train/cpt.py`: LoRA CPT trainer; `docs/kaggle.md`: how to run it on Kaggle | committed; checked on the laptop with real Qwen2.5-0.5B (3 CPU steps); **Kaggle benchmark not run yet** |

| 6 | `prep/build_sft_data.py`, `prep/sft_sources.py`, `prep/decontam.py`: bilingual SFT data (8 pinned open sources, ~20k examples per language) | **built** 2026-12-04: train 39,106 examples (12.05M tokens, Urdu 47.8% of tokens), val 1,019; `data/sft/`, `results/sft_data.json`, `docs/sft_data_card.md` |

| 8 | `eval/build_prompts.py`: 72 eval prompts (QA, summarization, translation x Urdu, English x 12) in `eval/prompts.jsonl` | built and reviewed (Claude excluded 2; the user checked all 72 and the QA references on 2026-12-04) |

`pytest -q`: 5,158 passed.

## The A1 corpus

Rebuilt 2026-12-04 from A1's raw bundle (the final Drive folder is not shared with us) and **verified byte for byte**: `train.txt` sha256 `aec4bbb7…5203c6` matches A1's `tokenizer/train_log.json`, and the totals match A1's data card. It is in `data/a1/` (train/val/test.txt, manifest.json). Details in decisions.md ("Corpus rebuild, Step 1 audit and Step 3 run").

- The raw bundle is in `~/Desktop/LLM/urdu-bpe-share-20261012/`, restored into the A1 clone `~/Desktop/LLM/urdu-bpe/` (`data/raw/`, `data/final/`); A1's run logs are in its `logs/`. To rebuild again: in the A1 clone, `extract_all.py --wiki-jobs 7`, `normalize_filter.py --jobs 7`, `dedup.py`, `budget.py --fill fineweb2_urd ufal_umc urdu_news_1m`, `split.py` (56 min).
- **Keep the corpus private.** Makhzan was approved only on condition that the corpus stays private. Never commit `data/`, and never make a public Kaggle dataset or Hub dataset from it.

## Next, in order

1. ~~Corpus, Step 1, Step 3, Step 6 build~~: done 2026-12-04.
2. **Kaggle setup** (docs/kaggle.md): push the repo to GitHub, zip `data/cpt` and upload it as a **private** Kaggle dataset `urdu-qwen-cpt`.
3. **Step 4 benchmark on Kaggle**: 20 steps on 1 and 2 T4s, then send back both `metrics.json` files (tokens/s, peak memory, step-0 losses). That fixes the token budget. If three runs of more than 30M tokens fit in the weekly GPU hours, rebuild the mixes with `--budget`.
4. **Step 5**: the three Q1 CPT runs (u50, u75, u100), one Kaggle version each, with `--merge`.
5. **Steps that need no GPU and can go in parallel:**
   - **Step 7:** SFT trainer (TRL, loss on assistant turns only).
   - **Step 8:** done and reviewed. To change an item later: put its id in `eval/excluded.json` with a reason (or fix `eval/qa_items.jsonl`), then rerun `.venv/bin/python eval/build_prompts.py`.
   - **Step 9:** eval code (perplexity, generation, judge, language consistency).
   - **Next:** Step 7 (SFT trainer) or Step 9 (eval code). Step 9's judge must score summaries against the article, not only XL-Sum's reference (see decisions, Step 8).
6. Steps 10–13: Q2 runs and final evaluation, Hub upload, Gradio demo, report.

## Decisions still open

- **Judge model for LLM-as-a-judge.** Needs a strong hosted model that reads Urdu, an API key, and a few dollars for about 400 judgments. Needed by Step 9.
- **GPU.** Kaggle T4 x2 is assumed. A university GPU or Colab Pro would allow a bigger budget or full fine-tuning.

## Working notes

- The user commits. Claude writes each commit message to a file and gives `git add` + `git commit -F <file>`, with no Co-Authored-By line.
- Urdu or invisible characters in code are built with `chr()` or written as escapes, never typed literally: the editing tools turn a typed `\u` escape into the literal character.
