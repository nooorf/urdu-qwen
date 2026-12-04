# Status

Last updated 2026-12-04. The plan is in [plan.md](plan.md), and the reasons behind each choice are in [decisions.md](decisions.md).

## Done

| Step | What | State |
|---|---|---|
| 0 | Repo scaffold: brief, plan, rules, `normalize.py` and the data card reused from A1 | committed |
| 1 | `prep/audit_a1.py`: integrity, noise/HTML/Unicode checks, duplicates and leaks, Qwen tokenizer coverage | committed; **not run yet (needs the corpus)** |
| 2 | `prep/english_replay.py`: FineWeb replay buffer | committed and **run**: `data/english/` holds 100 / 5 / 5 MB from 94 crawls; `results/english_replay.json` |
| 3 | `prep/build_cpt_data.py`: u50/u75/u100 mixes (30M tokens each) and held-out val/test streams | committed; **not run yet (needs the corpus and Step 1)** |
| 4 | `train/cpt.py`: LoRA CPT trainer; `docs/kaggle.md`: how to run it on Kaggle | committed; checked on the laptop with real Qwen2.5-0.5B (3 CPU steps); **Kaggle benchmark not run yet** |

| 6 | `prep/build_sft_data.py`, `prep/sft_sources.py`, `prep/decontam.py`: bilingual SFT data (8 pinned open sources, ~20k examples per language) | written; smoke build OK (3,000 records per source); **final build waits for Step 8 (eval prompts) and the corpus (A1 val/test decontamination)** |

| 8 | `eval/build_prompts.py`: 72 eval prompts (QA, summarization, translation x Urdu, English x 12) in `eval/prompts.jsonl` | built and reviewed (Claude excluded 2; the user checked all 72 and the QA references on 2026-12-04) |

`pytest -q`: 5,158 passed.

## Blocked on: the A1 corpus

Steps 1 and 3 need `train.txt`, `val.txt`, `test.txt` and `manifest.json` (and `SHA256SUMS`, if available) in `data/a1/`. None of them are on this Mac.

- **Preferred: the final Drive folder.** A1 uploaded the finished split (train/val/test.txt, train/val.bin, meta.json, manifest.json, SHA256SUMS) to a Drive folder shared with course staff. **Found 2026-12-04, but we have no access:** the link is in the "Data access" section of `~/Desktop/urdu_bpe_456094/README.md` (the unzipped A1 submission), and the folder is not shared with us. So we rebuild (below).
- **Fallback, in progress: rebuild from the raw bundle.** A Drive folder shared with us, "Urdu BPE: raw data bundle (2026-10-12)", holds A1's raw inputs: the Wikipedia dump, UFAL, Urdu News 1M, FineWeb-2 Urdu, Makhzan and our VOA/Hum Sub scrape. Downloaded 2026-12-04 (two Drive zips), extracted to `~/Desktop/LLM/urdu-bpe-share-20261012/`, and restored into the A1 clone with its `restore.sh`: every file passed `SHA256SUMS` and `EXPECTED_SHA256`. The rebuild pipeline below was started the same day. Checked 2026-12-04: the A1 clone's `clean/` code is identical to the submitted zip, its `.venv` is set up, and its tests pass (5,644 passed; `tests/test_analysis.py` and `tests/test_bpe_analysis.py` need `requirements-analysis.txt` and are not needed for the rebuild). A1's cleaning is deterministic, so the rebuild should reproduce the corpus byte for byte. It needs about 1–1.5 h and about 15 GB of disk. In the A1 clone:

  ```bash
  cd ~/Desktop/LLM/urdu-bpe
  uv venv --python 3.12 && uv pip install -r requirements.txt -r requirements-dev.txt
  bash /path/to/bundle/restore.sh ~/Desktop/LLM/urdu-bpe          # checks the bundle, fills data/raw/ (~5 GB)
  caffeinate -i .venv/bin/python clean/extract_all.py --wiki-jobs 7
  caffeinate -i .venv/bin/python clean/normalize_filter.py --jobs 7   # ~20 min
  caffeinate -i .venv/bin/python clean/dedup.py                       # ~25 min, one process
  .venv/bin/python clean/budget.py --fill fineweb2_urd ufal_umc urdu_news_1m
  .venv/bin/python clean/split.py
  shasum -a 256 data/final/train.txt
  ```

  **Check:** the sha256 of `train.txt` must be `aec4bbb7735e623f8dada27c77eb6a93adf722de241357f0137926919c5203c6`, as recorded in A1's `tokenizer/train_log.json`. If it differs, stop and investigate before using the corpus. Expected totals (A1 data card): train 941,950 docs / 1,273.55 MB, val 9,613 / 13.43 MB, test 9,613 / 12.87 MB. Then:

  ```bash
  mkdir -p ~/Desktop/urdu-qwen/data/a1
  cp ~/Desktop/LLM/urdu-bpe/data/final/{train,val,test}.txt ~/Desktop/LLM/urdu-bpe/data/final/manifest.json ~/Desktop/urdu-qwen/data/a1/
  ```

  A rebuild has no `SHA256SUMS`, so Step 1 checks the files against `manifest.json` only.

- **Keep the corpus private.** Makhzan was approved only on condition that the corpus stays private. Never commit `data/`, and never make a public Kaggle dataset or Hub dataset from it.

## Next, in order

1. **Corpus** (above), then **Step 1**: `.venv/bin/python prep/audit_a1.py` (~10 min). Read the summary. Anything it finds is either already dropped by Step 3's filters or needs a new one.
2. **Step 3**: `.venv/bin/python prep/build_cpt_data.py` (a few minutes). It uses Step 1's Urdu bytes-per-token figure.
3. **Kaggle setup** (docs/kaggle.md): push the repo to GitHub, zip `data/cpt` and upload it as a **private** Kaggle dataset `urdu-qwen-cpt`.
4. **Step 4 benchmark on Kaggle**: 20 steps on 1 and 2 T4s, then send back both `metrics.json` files (tokens/s, peak memory, step-0 losses). That fixes the token budget. If three runs of more than 30M tokens fit in the weekly GPU hours, rebuild the mixes with `--budget`.
5. **Step 5**: the three Q1 CPT runs (u50, u75, u100), one Kaggle version each, with `--merge`.
6. **Steps that don't need the corpus or a GPU and can go in parallel:**
   - **Step 6:** code done. Final build, once Step 8 and the corpus are in: `.venv/bin/python prep/build_sft_data.py` (about 15 min; it downloads about 0.6 GB of sources). It writes `data/sft/`, `results/sft_data.json` and `docs/sft_data_card.md`.
   - **Step 7:** SFT trainer (TRL, loss on assistant turns only).
   - **Step 8:** done and reviewed. To change an item later: put its id in `eval/excluded.json` with a reason (or fix `eval/qa_items.jsonl`), then rerun `.venv/bin/python eval/build_prompts.py`.
   - **Step 9:** eval code (perplexity, generation, judge, language consistency).
   - **Next:** Step 7 (SFT trainer) or Step 9 (eval code). Step 9's judge must score summaries against the article, not only XL-Sum's reference (see decisions, Step 8).
7. Steps 10–13: Q2 runs and final evaluation, Hub upload, Gradio demo, report.

## Decisions still open

- **Judge model for LLM-as-a-judge.** Needs a strong hosted model that reads Urdu, an API key, and a few dollars for about 400 judgments. Needed by Step 9.
- **GPU.** Kaggle T4 x2 is assumed. A university GPU or Colab Pro would allow a bigger budget or full fine-tuning.

## Working notes

- The user commits. Claude writes each commit message to a file and gives `git add` + `git commit -F <file>`, with no Co-Authored-By line.
- Urdu or invisible characters in code are built with `chr()` or written as escapes, never typed literally: the editing tools turn a typed `\u` escape into the literal character.
