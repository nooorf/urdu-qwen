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
}
