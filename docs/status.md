# Status

Last updated 2026-12-05. The plan is in [plan.md](plan.md), and the reasons behind each choice are in [decisions.md](decisions.md).

## Resume here (session 2026-12-05, evening: session4 failed in two ways, session5 is ready)

**Done in this session:**
- **session4 finished; it was fetched and checked.** SFT, perplexity and generation exited 0; the two judge steps exited 1. Details in decisions.md, "Kaggle session4: what failed and the fixes":
  - **The SFT models never stop.** All 72 replies of cpt-sft and of sft-direct ran to the 512-token limit, with a junk token ("FilterWhere") where `<|im_end|>` belongs. The cause: `<|im_end|>`'s embedding row is untrained in the base model, it points the same way as about 5,000 junk rows, and LoRA cannot change it (the output layer is tied to it).
  - **The judge ran out of GPU memory** on batches of 4 long prompts (16 of 432 judgments done).
- **Fixes, tested:**
  - `train/sft.py --train-tokens` (on by default) trains the `<|im_start|>`/`<|im_end|>` embedding rows with a gradient mask, and saves them as `token_rows.safetensors`.
  - `eval/judge.py` batches prompts by length, splits a batch that runs out of memory, and records a prompt that does not fit alone so the next run retries it.
  - `kaggle_runs/jobs.py` has **session5**, the same steps as session4 (`q2_steps()`).
- Session4's results and run logs were moved to `logs/kaggle/session4/` (not in git); `results/` holds no Q2 files.
- `pytest -q`: 5,227 passed.

**Next:**
1. ~~Commit, smoke test, launch~~: done. The laptop smoke test passed: after 30 CPU steps all 6 English QA replies stop at `<|im_end|>`. The 6 Urdu replies are still repetition loops with no junk end tokens, and `<|im_end|>` ranks 2nd or 3rd after the first sentence. **session5 was launched 2026-12-05 13:06 UTC** from commit 59aec96; it found all inputs and step 1 (cpt-sft) was still running at 13:37. Expected done about 18:30-19:00 UTC; Kaggle stops it at 01:06 UTC.
2. When it finishes: `push.py status session5`, then `push.py fetch session5`. Check `steps.json`, then the replies' `finish` counts (most should now be `stop`) and the judge log ("judge loaded: N GB", out-of-memory lines). Then `eval/auto_metrics.py`, a script for `results/q2.json`, and the human check of the judge.
3. Then Step 11 (Hub upload from session5's `final/` and `merged/`; `final/` now also needs `token_rows.safetensors`), Step 12 (demo), Step 13 (report).

**GPU hours this week:** about 16 used (session4 took 4.5 h). Session5 should take about 5.5-6 h, bringing the week to about 22 of 30.

## Done

| Step | What | State |
|---|---|---|
| 0 | Repo scaffold: brief, plan, rules, `normalize.py` and the data card reused from A1 | committed |
| 1 | `prep/audit_a1.py`: integrity, noise/HTML/Unicode checks, duplicates and leaks, Qwen tokenizer coverage | **run** 2026-12-04: corpus clean, no new filters; Urdu 2.67 bytes/token; `results/a1_audit.json` |
| 2 | `prep/english_replay.py`: FineWeb replay buffer | committed and **run**: `data/english/` holds 100 / 5 / 5 MB from 94 crawls; `results/english_replay.json` |
| 3 | `prep/build_cpt_data.py`: u50/u75/u100 mixes (30M tokens each) and held-out val/test streams | **run** 2026-12-04: `data/cpt/`; `results/cpt_data.json` |
| 4 | `train/cpt.py`: LoRA CPT trainer; `docs/kaggle.md`: how to run it on Kaggle | committed; checked on the laptop with real Qwen2.5-0.5B (3 CPU steps); benchmarked in session2 (3,300 tokens/s on T4 x2) |
| 5 | Q1: cpt-u50, cpt-u75, cpt-u100 (30M tokens each), `eval/q1.py` | **run** in session3 (2026-12-05); `results/q1.json`; cpt-u75 chosen |
| 6 | `prep/build_sft_data.py`, `prep/sft_sources.py`, `prep/decontam.py`: bilingual SFT data (8 pinned open sources, ~20k examples per language) | **built** 2026-12-04: train 39,106 examples (12.05M tokens, Urdu 47.8% of tokens), val 1,019; `data/sft/`, `results/sft_data.json`, `docs/sft_data_card.md` |
| 7 | `train/sft.py`: SFT trainer (TRL, loss on assistant turns only, LoRA r 64, 2 epochs, 64 conversations per step, per-language val loss) | committed; checked on the laptop (tiny model tests; real Qwen2.5-0.5B, 2 CPU steps); benchmarked in session2 (4,626 tokens/s on T4 x2); 2026-12-05: also trains the `<|im_start|>`/`<|im_end|>` embedding rows (session4's models never stopped) |
| 8 | `eval/build_prompts.py`: 72 eval prompts (QA, summarization, translation x Urdu, English x 12) in `eval/prompts.jsonl` | built and reviewed (Claude excluded 2; the user checked all 72 and the QA references on 2026-12-04) |
| 9 | `eval/`: `models.py`, `perplexity.py`, `generate.py`, `auto_metrics.py`, `judge.py` (Gemma 4 12B, pointwise + Q2 pairwise) | committed; real base and Instruct checked on 6 prompts (CPU); base and Instruct perplexity and replies run in session2 (fp32); judge smoke test passed in session1; 2026-12-05: judge batches by length and splits on out-of-memory (session4) |

`pytest -q`: 5,227 passed.

## The A1 corpus

Rebuilt 2026-12-04 from A1's raw bundle (the final Drive folder is not shared with us) and **verified byte for byte**: `train.txt` sha256 `aec4bbb7…5203c6` matches A1's `tokenizer/train_log.json`, and the totals match A1's data card. It is in `data/a1/` (train/val/test.txt, manifest.json). Details in decisions.md ("Corpus rebuild, Step 1 audit and Step 3 run").

- The raw bundle is in `~/Desktop/LLM/urdu-bpe-share-20261012/`, restored into the A1 clone `~/Desktop/LLM/urdu-bpe/` (`data/raw/`, `data/final/`); A1's run logs are in its `logs/`. To rebuild again: in the A1 clone, `extract_all.py --wiki-jobs 7`, `normalize_filter.py --jobs 7`, `dedup.py`, `budget.py --fill fineweb2_urd ufal_umc urdu_news_1m`, `split.py` (56 min).
- **Keep the corpus private.** Makhzan was approved only on condition that the corpus stays private. Never commit `data/`, and never make a public Kaggle dataset or Hub dataset from it.

## Next, in order

1. ~~Corpus, Step 1, Step 3, Step 6 build~~: done 2026-12-04.
2. **Kaggle setup** (docs/kaggle.md): push the repo to GitHub, zip `data/cpt` and `data/sft` and upload them as **private** Kaggle datasets `urdu-qwen-cpt` and `urdu-qwen-sft`.
3. **Step 4 benchmark on Kaggle**: 20 CPT steps and 20 SFT steps, each on 1 and 2 T4s; send back the four `metrics.json` files (tokens/s, peak memory) and the step-0 val losses in `log.jsonl`. That fixes the CPT token budget and the SFT epochs. If three runs of more than 30M tokens fit in the weekly GPU hours, rebuild the mixes with `--budget`. An SFT run is about 24M tokens (2 epochs of 12.05M), plus some padding.
4. **Step 5**: the three Q1 CPT runs (u50, u75, u100), one Kaggle version each, with `--merge`.
5. **Steps that need no GPU and can go in parallel:**
   - **Step 7:** done (`train/sft.py`). `sft-direct` (Q2) does not depend on CPT and can run on Kaggle once the benchmark is in.
   - **Step 8:** done and reviewed. To change an item later: put its id in `eval/excluded.json` with a reason (or fix `eval/qa_items.jsonl`), then rerun `.venv/bin/python eval/build_prompts.py`.
   - **Step 9:** done (`eval/`). Perplexity and replies of base and Instruct can run on Kaggle now (docs/kaggle.md section 6).
   - **Next:** the Kaggle runs; then Step 10 (Q2 runs, the full evaluation, the human check of the judge).
6. Steps 10–13: Q2 runs and final evaluation, Hub upload, Gradio demo, report.

## Decisions still open

- ~~Judge model~~: decided 2026-12-04, no paid API: `google/gemma-4-12B-it`, 4-bit on Kaggle (decisions, Step 9).
- **GPU.** Kaggle T4 x2 is assumed. A university GPU or Colab Pro would allow a bigger budget or full fine-tuning.

## Working notes

- The user commits. Claude writes each commit message to a file and gives `git add` + `git commit -F <file>`, with no Co-Authored-By line.
- Urdu or invisible characters in code are built with `chr()` or written as escapes, never typed literally: the editing tools turn a typed `\u` escape into the literal character.
