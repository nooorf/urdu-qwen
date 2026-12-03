# Running on Kaggle

GPU jobs (CPT, SFT, evaluation) run in a Kaggle notebook. Settings: **Accelerator: GPU T4 x2**, **Internet: on**. The free quota is 30 GPU hours a week, and a session lasts at most 12 hours.

## 1. Data: a private Kaggle dataset

On the laptop, after Step 3:

```bash
cd ~/Desktop/urdu-qwen/data && zip -r -0 cpt.zip cpt     # about 380 MB; -0 because token ids do not compress
```

On kaggle.com: **Datasets → New Dataset**. Upload `cpt.zip`, name it `urdu-qwen-cpt`, and keep it **Private**, because the Urdu tokens come from the A1 corpus, Makhzan included. Kaggle unzips it, so the files end up under `/kaggle/input/urdu-qwen-cpt/cpt/`. In the notebook, use **Add Input** to attach the dataset.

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

Send back both `metrics.json` files. The figures that matter are `train_tokens_per_second`, `peak_gpu_memory_gb` and the step-0 `eval_ur_loss`/`eval_en_loss` lines in `log.jsonl`. If the run stops with "non-finite training loss", fp16 overflowed on the T4; say so, and we switch to fp32 or a smaller learning rate.

## 4. Full CPT runs (Step 5)

Use **Save Version → Save & Run All (Commit)**. It runs in the background, survives closing the browser, and keeps `/kaggle/working` as the version's output. Run one mix per version:

```python
!accelerate launch --num_processes 2 train/cpt.py --data-dir {DATA} --mix u75 --merge --out-dir /kaggle/working/runs
!rm -rf /kaggle/working/runs/*/checkpoint-*     # keep the output small once final/ and merged/ exist
```

**If a session dies:** add the dead version's output as an input, copy the run folder (checkpoints included) to `/kaggle/working/runs/`, and run the same command with `--resume`.

**Bringing results back:** download `runs/cpt-u75/{config.json,log.jsonl,metrics.json}` into the repo's `runs/` folder; the report's loss curves read them. Keep `final/` and `merged/` in Kaggle, as the version output or a private dataset `urdu-qwen-runs`. SFT reads `merged/` from there.
