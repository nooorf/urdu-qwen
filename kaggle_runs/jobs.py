"""The Kaggle GPU sessions of docs/plan.md, as named shell steps that kaggle_runs/runner.py runs in order.

Each step runs in a copy of the repo with these variables set:
    DATA  the CPT data (Step 3: manifest.json, u50/, u75/, u100/, heldout/)
    SFT   the SFT data (Step 6: train.jsonl, val.jsonl, meta.json)
    RUNS  /kaggle/working/runs        training runs (train/cpt.py, train/sft.py --out-dir)
    OUT   /kaggle/working/results     evaluation results, brought back into the repo's results/
A step that fails is logged and the next one still runs: a session is one GPU allocation, so a failed benchmark
should not cost the evaluation behind it.
"""

from __future__ import annotations

JOBS: dict[str, dict] = {
    # Session 1: the Step 4 benchmarks, then everything that needs no trained model (base and Instruct).
    "session1": {
        "datasets": ["cpt", "sft", "code"],
        "steps": [
            ["cpt-bench-1gpu", "python train/cpt.py --data-dir $DATA --mix u75 --max-steps 20 --eval-every 1000 "
                               "--run-name bench-1gpu --out-dir $RUNS"],
            ["cpt-bench-2gpu", "accelerate launch --num_processes 2 train/cpt.py --data-dir $DATA --mix u75 "
                               "--max-steps 20 --eval-every 1000 --run-name bench-2gpu --out-dir $RUNS"],
            ["sft-bench-1gpu", "python train/sft.py --data-dir $SFT --max-steps 20 --eval-every 1000 "
                               "--run-name bench-sft-1gpu --out-dir $RUNS"],
            ["sft-bench-2gpu", "accelerate launch --num_processes 2 train/sft.py --data-dir $SFT --max-steps 20 "
                               "--eval-every 1000 --run-name bench-sft-2gpu --out-dir $RUNS"],
            ["ppl-hub", "python eval/perplexity.py --data-dir $DATA --out-dir $OUT/ppl --models base instruct"],
            ["generate-hub", "python eval/generate.py --out-dir $OUT/generations --models base instruct"],
            ["judge-smoke", "python eval/judge.py run --mode pointwise --models base instruct --limit 2 "
                            "--generations $OUT/generations --out-dir $OUT/judge-smoke"],
            ["cleanup", "rm -rf $RUNS/*/final $RUNS/*/merged $RUNS/*/checkpoint-*"],
        ],
    },
    # Session 2: session1's benchmarks again after its failures (docs/decisions.md, "Kaggle session1"): micro-batch
    # 4 (8 ran out of memory), one visible GPU for the 1-GPU runs (else the Trainer wraps the model in DataParallel,
    # which SFTTrainer refuses), fp16 on the T4 (no real bf16); micro-batch 2 as the fallback if 4 still does not
    # fit. Then base and Instruct perplexity and replies again in fp32 (session1's ran in emulated bf16).
    "session2": {
        "datasets": ["cpt", "sft", "code"],
        "steps": [
            ["cpt-bench-1gpu", "CUDA_VISIBLE_DEVICES=0 python train/cpt.py --data-dir $DATA --mix u75 --max-steps 20 "
                               "--eval-every 1000 --run-name bench-1gpu --out-dir $RUNS"],
            ["cpt-bench-2gpu", "accelerate launch --num_processes 2 train/cpt.py --data-dir $DATA --mix u75 "
                               "--max-steps 20 --eval-every 1000 --run-name bench-2gpu --out-dir $RUNS"],
            ["cpt-bench-2gpu-mb2", "accelerate launch --num_processes 2 train/cpt.py --data-dir $DATA --mix u75 "
                                   "--micro-batch 2 --max-steps 20 --eval-every 1000 --run-name bench-2gpu-mb2 "
                                   "--out-dir $RUNS"],
            ["sft-bench-1gpu", "CUDA_VISIBLE_DEVICES=0 python train/sft.py --data-dir $SFT --max-steps 20 "
                               "--eval-every 1000 --run-name bench-sft-1gpu --out-dir $RUNS"],
            ["sft-bench-2gpu", "accelerate launch --num_processes 2 train/sft.py --data-dir $SFT --max-steps 20 "
                               "--eval-every 1000 --run-name bench-sft-2gpu --out-dir $RUNS"],
            ["ppl-hub", "python eval/perplexity.py --data-dir $DATA --out-dir $OUT/ppl --models base instruct"],
            ["generate-hub", "python eval/generate.py --out-dir $OUT/generations --models base instruct"],
            ["cleanup", "rm -rf $RUNS/*/final $RUNS/*/merged $RUNS/*/checkpoint-*"],
        ],
    },
    # Session 3: Q1 (plan Step 5). Three CPT runs that differ only in the Urdu share, 30M tokens each (457 steps;
    # session2 measured 3,300 tokens/s on T4 x2, so about 2.5 h a run), then their held-out perplexity. About 8.7 h
    # of the 12 h session limit. u75 goes first: it is the likeliest pick for cpt-sft, so it should be done even if
    # the session dies. final/ and merged/ stay in the session's output: session4 starts cpt-sft from the chosen one.
    "session3": {
        "datasets": ["cpt", "code"],
        "steps": [
            *[[f"cpt-{mix}", f"accelerate launch --num_processes 2 train/cpt.py --data-dir $DATA --mix {mix} --merge "
                             f"--out-dir $RUNS"] for mix in ("u75", "u50", "u100")],
            ["ppl-q1", "python eval/perplexity.py --data-dir $DATA --runs-dir $RUNS --out-dir $OUT/ppl "
                       "--models cpt-u50 cpt-u75 cpt-u100"],
            ["cleanup", "rm -rf $RUNS/*/checkpoint-*"],
        ],
    },
}
