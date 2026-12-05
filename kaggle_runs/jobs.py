"""The Kaggle GPU sessions of docs/plan.md, as named shell steps that kaggle_runs/runner.py runs in order.

Each step runs in a copy of the repo with these variables set:
    DATA  the CPT data (Step 3: manifest.json, u50/, u75/, u100/, heldout/)
    SFT   the SFT data (Step 6: train.jsonl, val.jsonl, meta.json)
    RUNS  /kaggle/working/runs        training runs (train/cpt.py, train/sft.py --out-dir)
    OUT   /kaggle/working/results     evaluation results, brought back into the repo's results/
    PREV_RUNS  the runs/ folder of the earlier job a job names under "kernels" (its output attached as an input),
               holding <name>/merged/; "None" if there is none
A step that fails is logged and the next one still runs: a session is one GPU allocation, so a failed benchmark
should not cost the evaluation behind it.
"""

from __future__ import annotations


def on_both_gpus(first: str, second: str) -> str:
    """Two independent commands at once, one per T4 (each sees its GPU as cuda:0); fails if either fails."""
    return (f"(CUDA_VISIBLE_DEVICES=0 {first}) & a=$!; (CUDA_VISIBLE_DEVICES=1 {second}) & b=$!; "
            f"wait $a; ra=$?; wait $b; rb=$?; exit $((ra | rb))")


def judge_on_both_gpus(args: str) -> str:
    """eval/judge.py run split into two shards, one per GPU (pointwise.shard0of2.jsonl, ...)."""
    cmd = f"python eval/judge.py run {args} --generations $OUT/generations --out-dir $OUT/judge"
    return on_both_gpus(f"{cmd} --shard 0/2", f"{cmd} --shard 1/2")


# Q2 (plan Step 10): the CPT checkpoint SFT starts from. eval/q1.py chose it (results/q1.json, decisions.md).
Q1_CHOICE = "cpt-u75"
Q2_MODELS = ("cpt-sft", "sft-direct")

def q2_steps() -> list[list[str]]:
    """Q2 (plan Step 10): cpt-sft and sft-direct, their perplexity and replies, and the judge over all four models."""
    return [
        ["sft-cpt-sft", f"accelerate launch --num_processes 2 train/sft.py --data-dir $SFT "
                        f"--model $PREV_RUNS/{Q1_CHOICE}/merged --run-name cpt-sft --merge --out-dir $RUNS"],
        ["sft-direct", "accelerate launch --num_processes 2 train/sft.py --data-dir $SFT --run-name sft-direct "
                       "--merge --out-dir $RUNS"],
        ["ppl-q2", on_both_gpus(*(f"python eval/perplexity.py --data-dir $DATA --runs-dir $RUNS "
                                  f"--out-dir $OUT/ppl --models {m}" for m in Q2_MODELS))],
        ["generate-q2", "mkdir -p $OUT/generations && cp results/generations/base.* "
                        "results/generations/instruct.* $OUT/generations/ && { "
                        + on_both_gpus(*(f"python eval/generate.py --runs-dir $RUNS --out-dir $OUT/generations "
                                         f"--models {m}" for m in Q2_MODELS)) + "; }"],
        ["judge-download", "python -c 'from huggingface_hub import snapshot_download; "
                           "from eval.judge import JUDGE_MODEL, JUDGE_REVISION; "
                           "print(snapshot_download(JUDGE_MODEL, revision=JUDGE_REVISION, allow_patterns=["
                           "\"*.json\", \"*.jinja\", \"*.safetensors\", \"*.model\", \"*.txt\"]))'"],
        ["judge-pointwise", judge_on_both_gpus("--mode pointwise --models base instruct cpt-sft sft-direct")],
        ["judge-pairwise", judge_on_both_gpus("--mode pairwise --pairs cpt-sft:sft-direct")],
        ["judge-summary", "python eval/judge.py summarize --out-dir $OUT/judge --summary $OUT/judge_scores.json"],
        ["cleanup", "rm -rf $RUNS/*/checkpoint-*"],
    ]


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
    # Session 4: Q2 and the full evaluation (plan Step 10). The same SFT (data, settings, seed) from the chosen CPT
    # checkpoint (session3's output, attached as an input: PREV_RUNS) and from the base model; cpt-sft first, as the
    # final model. Then their perplexity and replies (one model per GPU), and the judge: pointwise for base,
    # Instruct, cpt-sft and sft-direct (base and Instruct replies are the committed session2 files, copied in so
    # generate.py skips them), pairwise cpt-sft vs sft-direct. Estimate (session2 rates): SFT 2 x 1.5-1.7 h,
    # perplexity 15 min, replies 10 min, judge download 4 min, judge 45-90 min: about 5-5.5 h of the 12 h limit.
    # final/ and merged/ stay in the output for the Hub upload (Step 11) and the demo (Step 12).
    # It ran on 2026-12-05: every SFT reply ran to the token limit (<|im_end|> could not be learned) and the judge
    # ran out of memory (decisions.md, "Kaggle session4").
    "session4": {
        "datasets": ["cpt", "sft", "code"],
        "kernels": ["session3"],
        "steps": q2_steps(),
    },
    # Session 5: session4 again, with its two fixes in the code (decisions.md, "Kaggle session4"): train/sft.py now
    # trains the <|im_start|> and <|im_end|> embedding rows (--train-tokens, on by default, in both runs), and the
    # judge batches by length and splits a batch that runs out of memory. Estimate: SFT 2 x 1.9 h, perplexity 15 min,
    # replies under 20 min, judge 1-1.5 h: about 5.5-6 h.
    "session5": {
        "datasets": ["cpt", "sft", "code"],
        "kernels": ["session3"],
        "steps": q2_steps(),
    },
}
