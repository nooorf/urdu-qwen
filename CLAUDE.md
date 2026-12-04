# Bilingual Urdu–English Qwen2.5-0.5B (semester project)

## What we are building
Continual pre-training (CPT) of Qwen/Qwen2.5-0.5B on the Assignment 1 Urdu corpus plus an English replay buffer, then SFT into a bilingual chat model, evaluated against the base and Qwen2.5-0.5B-Instruct (Urdu PPL, LLM-as-a-judge on 60+ bilingual prompts), with two ablations (Q1: Urdu share; Q2: CPT+SFT vs SFT only), Hub weights, a Gradio demo and a 4–6 page report.
The brief is docs/project_brief.md; the plan and step list is docs/plan.md. Do not guess a requirement: read the brief.

## Hard rules
1. data/, runs/, logs/ and model weights never go in git. The A1 corpus includes Makhzan (copyright, research only), so it stays private: no public Kaggle datasets, no public Hub datasets built from it.
2. Held-out data is never trained on: A1 val.txt and test.txt, the held-out FineWeb parts, and the eval prompts. SFT data is decontaminated against the eval prompts.
3. Experiments are controlled: an ablation changes one variable; seed, token budget, schedule and LoRA settings stay fixed and are recorded in each run's config.json.
4. Every reported number comes from a JSON file in results/ written by a script; the report is generated from them.
5. Use the standard libraries the brief names (transformers, peft, trl, datasets, accelerate); versions are pinned in requirements*.txt.

## How we work
- Python 3.12 with uv. Plain scripts with argparse CLIs and --help; type hints; logging, not prints, in long jobs.
- Stream big files; never load the 1.3 GB corpus into memory.
- GPU jobs (CPT, SFT, evaluation over every model) run on Kaggle, and Claude launches them itself (user decision, 2026-12-04): write the script, smoke-test it on the laptop with a tiny model or --limit, then push it with `kaggle_runs/push.py` (Kaggle CLI; docs/kaggle.md), watch it and bring the results back. Standing permission covers the runs in docs/plan.md; ask first for anything outside the plan or anything that would go over the week's 30 GPU hours.
- Kaggle datasets are always private (never `--public`): the CPT data comes from the A1 corpus (rule 1). The code goes up as a dataset made from committed files only.
- Every module gets tests in tests/; run pytest -q before calling a step done.
- Log each decision with its evidence in docs/decisions.md.
- The user commits. Claude never runs git commit; after each commit-sized chunk it writes the message to a file and gives `git add` + `git commit -F <file>`.
- Urdu or invisible characters in source code are written as \uXXXX escapes, never as literal look-alike or invisible characters.
