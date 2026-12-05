# Running on Kaggle

GPU jobs (CPT, SFT, evaluation) run in a Kaggle notebook. Settings: **Accelerator: GPU T4 x2**, **Internet: on**. The free quota is 30 GPU hours a week, and a session lasts at most 12 hours.

## How runs are launched now

Since 2026-12-04 Claude launches the runs from the laptop with the Kaggle CLI (decisions, "Kaggle runs launched by Claude"):

```bash
.venv/bin/python kaggle_runs/push.py datasets              # private datasets urdu-qwen-cpt, -sft, -code
.venv/bin/python kaggle_runs/push.py datasets --only code  # after each commit that changes code a job runs
.venv/bin/python kaggle_runs/push.py launch session1       # a job of kaggle_runs/jobs.py, GPU T4 x2
.venv/bin/python kaggle_runs/push.py status session1
.venv/bin/python kaggle_runs/push.py fetch session1        # results/, runs/*/{config,log,metrics}, logs/kaggle/
```

A job that names earlier jobs under `"kernels"` in `kaggle_runs/jobs.py` gets their output attached as an input (`kernel_sources`), and its steps find that job's `runs/` folder as `$PREV_RUNS`. Session4 uses this to start cpt-sft from session3's `cpt-u75/merged`. `push.py launch` refuses to start the job until the earlier one is COMPLETE.

The notebook cells below do the same by hand, and still work if the CLI is unavailable.

## 1. Data: a private Kaggle dataset

On the laptop, after Step 3:

```bash
cd ~/Desktop/urdu-qwen/data && zip -r -0 cpt.zip cpt     # about 380 MB; -0 because token ids do not compress
```

On kaggle.com: **Datasets → New Dataset**. Upload `cpt.zip`, name it `urdu-qwen-cpt`, and keep it **Private**, because the Urdu tokens come from the A1 corpus, Makhzan included. Kaggle unzips it, so the files end up under `/kaggle/input/urdu-qwen-cpt/cpt/`. In the notebook, use **Add Input** to attach the dataset.

The SFT data (Step 6) goes up the same way:

```bash
cd ~/Desktop/urdu-qwen/data && zip -r sft.zip sft     # about 16 MB
```

Make a second **private** dataset, `urdu-qwen-sft`, from `sft.zip`; it ends up under `/kaggle/input/urdu-qwen-sft/sft/`. It holds no A1 text, but two of its sources are non-commercial and three share-alike (docs/sft_data_card.md), so it stays private as well. The trainer checks the files against `meta.json`, so upload the folder as it is.

## 2. Code

If the GitHub repo is public:

```python
!git clone -q https://github.com/<your-user>/urdu-qwen.git /kaggle/working/urdu-qwen
%cd /kaggle/working/urdu-qwen
!pip install -q -r requirements-gpu.txt
!find /kaggle/input -name manifest.json      # confirms the data path
```

If the repo is private, add a GitHub token as a Kaggle secret (**Add-ons → Secrets**, name `GITHUB_TOKEN`), then clone with:

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/<your-user>/urdu-qwen.git /kaggle/working/urdu-qwen
```

## 3. Throughput benchmark (Step 4, first)

This fixes the token budget. It takes about 10 minutes:

```python
DATA = "/kaggle/input/urdu-qwen-cpt/cpt"
# one GPU
!python train/cpt.py --data-dir {DATA} --mix u75 --max-steps 20 --eval-every 1000 --run-name bench-1gpu --out-dir /kaggle/working/runs
# two GPUs, same global batch
!accelerate launch --num_processes 2 train/cpt.py --data-dir {DATA} --mix u75 --max-steps 20 --eval-every 1000 --run-name bench-2gpu --out-dir /kaggle/working/runs
!cat /kaggle/working/runs/bench-*/metrics.json
```

The same for SFT (needs the `urdu-qwen-sft` input). The step-0 evaluation runs over the whole val set (1,019 conversations), so this takes a few minutes longer:

```python
SFT = "/kaggle/input/urdu-qwen-sft/sft"
!python train/sft.py --data-dir {SFT} --max-steps 20 --eval-every 1000 --run-name bench-sft-1gpu --out-dir /kaggle/working/runs
!accelerate launch --num_processes 2 train/sft.py --data-dir {SFT} --max-steps 20 --eval-every 1000 --run-name bench-sft-2gpu --out-dir /kaggle/working/runs
!cat /kaggle/working/runs/bench-sft-*/metrics.json
```

Send back the four `metrics.json` files, and the `log.jsonl` of `bench-1gpu` and `bench-sft-1gpu`. The figures that matter are `train_tokens_per_second`, `peak_gpu_memory_gb` and the step-0 `eval_ur_loss`/`eval_en_loss` lines in `log.jsonl`. If the run stops with "non-finite training loss", fp16 overflowed on the T4; say so, and we switch to fp32 or a smaller learning rate.

## 4. Full CPT runs (Step 5)

Use **Save Version → Save & Run All (Commit)**. It runs in the background, survives closing the browser, and keeps `/kaggle/working` as the version's output. Run one mix per version:

```python
!accelerate launch --num_processes 2 train/cpt.py --data-dir {DATA} --mix u75 --merge --out-dir /kaggle/working/runs
!rm -rf /kaggle/working/runs/*/checkpoint-*     # keep the output small once final/ and merged/ exist
```

**If a session dies:** add the dead version's output as an input, copy the run folder (checkpoints included) to `/kaggle/working/runs/`, and run the same command with `--resume`.

**Bringing results back:** download `runs/cpt-u75/{config.json,log.jsonl,metrics.json}` into the repo's `runs/` folder; the report's loss curves read them. Keep `final/` and `merged/` in Kaggle, as the version output or a private dataset `urdu-qwen-runs`. SFT reads `merged/` from there.

## 5. SFT runs (Q2, Step 10)

Same procedure as CPT: one run per version, **Save & Run All (Commit)**, two GPUs. Both runs use the same arguments; only the starting model differs.

```python
SFT = "/kaggle/input/urdu-qwen-sft/sft"
# sft-direct: SFT of the untouched base model. It does not need CPT, so it can run as soon as the benchmark is done.
!accelerate launch --num_processes 2 train/sft.py --data-dir {SFT} --run-name sft-direct --merge --out-dir /kaggle/working/runs
# cpt-sft: SFT of the chosen CPT checkpoint (the final model). Attach the CPT run as an input first.
!accelerate launch --num_processes 2 train/sft.py --data-dir {SFT} --model /kaggle/input/urdu-qwen-runs/cpt-u75/merged --run-name cpt-sft --merge --out-dir /kaggle/working/runs
!rm -rf /kaggle/working/runs/*/checkpoint-*
```

Point `--model` at the `merged/` folder inside the CPT run folder, with that run's `metrics.json` beside it: `config.json` then records which CPT run the SFT started from. `--resume` works as for CPT. Bring back `config.json`, `log.jsonl` and `metrics.json` of each run; keep `final/` and `merged/` on Kaggle for the evaluation.

## 6. Evaluation (Steps 9 and 10)

The evaluation scripts write into `/kaggle/working/results/`. Bring that folder back into the repo's `results/`: every reported number comes from it. `base` and `instruct` come from the Hub, so their part can run now, in the same session as the benchmark. A trained model is named `name=folder`, with the folder holding `merged/`:

```python
DATA = "/kaggle/input/urdu-qwen-cpt/cpt"
OUT = "/kaggle/working/results"
RUNS = "/kaggle/input/urdu-qwen-runs"      # once the trained runs are there
# Perplexity on the held-out test streams (1M tokens per language): a few minutes per model.
!python eval/perplexity.py --data-dir {DATA} --out-dir {OUT}/ppl --models base instruct
!python eval/perplexity.py --data-dir {DATA} --out-dir {OUT}/ppl --models cpt-u75={RUNS}/cpt-u75/merged sft-direct={RUNS}/sft-direct/merged cpt-sft={RUNS}/cpt-sft/merged
# Replies to the 72 eval prompts: greedy, one prompt at a time.
!python eval/generate.py --out-dir {OUT}/generations --models base instruct
!python eval/generate.py --out-dir {OUT}/generations --models sft-direct={RUNS}/sft-direct/merged cpt-sft={RUNS}/cpt-sft/merged
```

A script skips a model whose results file already exists, so rerunning a cell after a dead session only does what is missing.

**The judge** is `google/gemma-4-12B-it` (Apache-2.0, no licence click-through), loaded in 4-bit. The first run downloads 24 GB, so check the free disk first with `!df -h /root /kaggle/working`. Try it on 2 prompts first, in a separate folder, and read the raw replies:

```python
!python eval/judge.py run --mode pointwise --models base instruct --limit 2 --generations {OUT}/generations --out-dir {OUT}/judge-smoke
!head -c 3000 {OUT}/judge-smoke/pointwise.jsonl
```

Send back that file and the time it took. The full judgment uses both GPUs, one process each, and resumes where it stopped if rerun:

```python
%%bash
cd /kaggle/working/urdu-qwen
OUT=/kaggle/working/results
for i in 0 1; do
  (CUDA_VISIBLE_DEVICES=$i python eval/judge.py run --mode pointwise --models base instruct sft-direct cpt-sft \
     --generations $OUT/generations --out-dir $OUT/judge --shard $i/2 \
   && CUDA_VISIBLE_DEVICES=$i python eval/judge.py run --mode pairwise --pairs cpt-sft:sft-direct \
     --generations $OUT/generations --out-dir $OUT/judge --shard $i/2) > /kaggle/working/judge$i.log 2>&1 &
done
wait
tail -3 /kaggle/working/judge*.log
```

The summaries need no GPU; run them on the laptop once `results/` is back:

```bash
.venv/bin/python eval/auto_metrics.py        # language consistency, code-switching, chrF++ -> results/auto_metrics.json
.venv/bin/python eval/judge.py summarize     # judge scores and the Q2 win rate -> results/judge_scores.json
```
