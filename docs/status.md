# Status

Last updated 2026-12-26. The plan is in [plan.md](plan.md), and the reasons behind each choice are in [decisions.md](decisions.md).

## Update 2026-12-27 (laptop): final model uploaded, report byline

- `runs/cpt2-sft-v5/merged` and the run's small files copied from the VM (`tukl-workstation`, over Tailscale) to the laptop; sha256 matches the VM.
- `hub/upload_cpt2.py stage`, `check`, `push` from the laptop: [noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2) is public; the Hub's weights match the evaluated files by sha256. The demo's default now works.
- Report byline: Noor Fatima, Syed Abdul Ahad (user decision). Rebuilt on the VM: 6 pages (macOS Chrome prints the same HTML to 7, so build the PDF on the VM).
- Open: the GitHub repo is private; the user gives the instructor access. Report wording (lead with the 3.73 "other" Urdu score; say translation accuracy is about 1/5 for every model) suggested, not decided.

## Resume here (session 2026-12-25/26, on the VM: basic questions answered wrongly, SFT v5, v5 is the main model)

Set `HF_HOME=~/.cache/huggingface` for every command on the VM. The work of this session and the one before (2026-12-19 to 2026-12-26) went to `main` in one commit on 2026-12-26: the user asked Claude to commit and push it this once (the rule in CLAUDE.md, that the user commits, stands). Nothing was uploaded to the Hub: it still has only the v1 repos.

**Done in this session:**
- **Why basic questions were wrong** (the user's demo test: Pakistan's capital "Lahore", a broken answer to "who are you?"; `logs/vm/deep-analysis/`): our own eval-fact rule had removed Islamabad from the SFT data and left provincial capitals; a fact reaches Urdu answers only after many Urdu repetitions; no example said what the model is. Instruct is no better (0 of 47 basic Urdu questions). Decisions: "Basic questions answered wrongly", "Pilots".
- **SFT v5** (`prep/basics.py`, `prep/basics_text.json`, `prep/build_sft_data.py --mix v5`, `data/sft-v5`): v3's sources plus 142 hand-written basic facts (36 Urdu and 8 English exposures each), identity and greetings, 16 more Urdu pairs per cross-lingual fact, and 1,061 "not sure" examples in Urdu; system prompts on 7,673 examples; the held-out check is on. 61,926 training examples. It teaches the eval's nine facts in other wordings, so every score is also reported without the 18 factual prompts (`eval/judge.py`: `factual` and `other` cells). Decisions: "SFT v5: the data".
- **Trained:** `cpt2-sft-v5` (the final model) and `sft-direct-v5` (the chat-only comparison), 968 steps each.
- **Evaluated** (`logs/vm/eval_queue_v5b.sh`; the first queue ran out of GPU memory beside training): replies, both fact probes, the new basics probe (`eval/basics_probe.py`, `results/basics_probe.json`), perplexity, the judge, auto metrics, `results/q2_v5.json`, `results/q2_pairs_v5.json`.
- **Results:** taught facts in a new wording 132 of 142 in Urdu (before 28), about itself 84 of 110 (before 2); the eval's Urdu factual prompts 4.85 (before 3.81). Judge Urdu 4.02 over all prompts, 3.73 without the factual ones (v3: 3.73 and 3.70; Instruct 1.40 and 1.53); English 3.96 and 3.62 (Instruct 3.93 and 3.80). Q2 with v5: Urdu +0.73 [+0.45, +1.05], +0.69 without the factual prompts, English -0.06. Limits: of 20 basic facts that were not taught 0 are right in Urdu and none is declined, 10 of those wrong answers are a taught fact's answer; "not sure" covers the practised kinds only (kept-out Wikidata facts: wrong answers 569 -> 225); English summaries run long. Decisions: "SFT v5: runs and results".
- **v5 is the main model** (user decision): the report (6 pages, rebuilt around the final pipeline; the build checks the claims the text makes in words), the Hub card and staging (`runs/hub-cpt2/`, checked), the demo text, the README. Decisions: "v5 is the main model".
- **The demo's look** (asked by the user, 2026-12-26): `demo/style.css`, `demo/ui.js`, `demo/star.svg` and the page-building half of `demo/app.py`. Two moods ("ink", warm black with a marigold accent, and "paper"), Urdu in Nastaliq with each paragraph in its own direction, Enter sends, a stop button, no Gradio telemetry. Checked in headless Chrome at six window sizes and with the real model through the page; screenshots in `docs/img/`. Decisions: "The demo's look".
- `pytest -q`: 5,373 passed (2026-12-26, CPU).

**Next:**
1. Upload the final model: the owner of `noorfatima4428` runs `HF_HOME=~/.cache/huggingface .venv/bin/hf auth login` with a write token, then `HF_HOME=~/.cache/huggingface .venv/bin/python hub/upload_cpt2.py push --user noorfatima4428`. The report's byline, the README and the demo's default point at `noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2`; until the upload that link is dead and the demo needs `--model runs/cpt2-sft-v5/merged`.
2. The user adds the group members to `AUTHORS` in `report/build.py` if there are any, then rebuilds: `HF_HOME=~/.cache/huggingface .venv/bin/python report/build.py --chrome /usr/bin/google-chrome`.
3. If there is time for more: more taught facts help only those facts. What would help the untaught ones is facts in Urdu pre-training text or retrieval (the report's conclusion).

## Earlier: session 2026-12-21/22 (on the VM: wrong Urdu answers, the A1 corpus rebuilt, CPT2 and SFT v4)

Set `HF_HOME=~/.cache/huggingface` for every command on the VM. Nothing from this session is committed or pushed (the user said not to); nothing was uploaded to the Hub or Kaggle, so the Hub and the demo still serve v1.

**Done in this session:**
- **The A1 corpus rebuilt** from its public sources with A1's own code (`prep/a1_rebuild.py`, `data/a1/`, `results/a1_rebuild.json`): all four public sources match A1 at every cleaning stage and give A1's split; only our own crawl (5.9% of A1's bytes) is missing. The v1 SFT data rebuilds byte for byte. 9 held-out documents that share a 13-gram with any SFT set are left out of the new test stream (`prep/heldout_overlap.py`). Decisions: "The A1 corpus, rebuilt from its public sources".
- **CPT2** (`runs/cpt2-u75`): full fine-tuning on 250M tokens (187.5M Urdu, 8x cpt-u75), lr 5e-5, 3.85 h. Urdu test PPL 3.38 (base 13.21, cpt-u75 5.16), English +2.5%. Decisions: "CPT2 trained".
- **SFT v4** (`data/sft-v4`): v3 plus 8,000 Bactrian-X English-Urdu translation pairs. Trained: `sft-direct-v4`, `cpt2-sft-v3`, `cpt2-sft-v4`.
- **Evaluated** (`logs/vm/eval_queue_cpt2.sh`): replies, fact probe, perplexity of all 12 models on the rebuilt streams (`results/ppl_rebuild/`), the judge, auto metrics, knowledge probe, `results/q2_cpt2_v3.json`, `q2_pairs_v4.json`, `q2_v4.json`, `results/cpt2.json`.
- **Results:** CPT2 is the fix that works: with the same SFT, judge Urdu +0.33 (p 0.031), Urdu PPL -39%, Urdu facts 73 vs 34 of 454 (chance 33 and 28), English unchanged by the judge. The translation pairs raise chrF++ but the judge scores Urdu translations lower: no clear gain. Q2 with v4: Urdu +0.40 (p 0.004), all prompts +0.21 (p 0.009). Most Urdu factual answers are still wrong. Decisions: "CPT2 and SFT v4: results".
- **Report** (6 pages): Section 4.5, Table 10 and Figure 1d; abstract, conclusion and limitations updated; Example 4 dropped for space.
- Code: `eval/q2.py --varies data` and `--ppl-dir`, `eval/cpt2.py`, `eval/models.py` loads full fine-tuning runs, `prep/build_cpt_data.py --heldout-exclude`, `prep/english_replay.py --split-mb`, with tests. `pytest -q`: 5,327 passed.

**Next:**
1. The user reviews and commits (the message is in `logs/vm/commit_message_cpt2.txt`; data/, runs/, logs/ stay out of git).
2. Upload `cpt2-sft-v3` (approved; staged and checked in `runs/hub-cpt2/`): the owner of `noorfatima4428` runs `HF_HOME=~/.cache/huggingface .venv/bin/hf auth login` with a write token, then `HF_HOME=~/.cache/huggingface .venv/bin/python hub/upload_cpt2.py push --user noorfatima4428`. The demo and the report's byline already point at `noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2`; until the upload, run the demo with `--model runs/cpt2-sft-v3/merged`. Decisions: "The CPT2 chat model goes to the Hub".
3. Possible next step for the facts: aligned Urdu-English text in pre-training (parallel sentences, names in both scripts).

## Earlier: session 2026-12-20 (on the VM: SFT v2 and v3 final runs, evaluated and in the report)

Set `HF_HOME=~/.cache/huggingface` for every command on the VM. Nothing from this session is committed yet (the user said to wait).

**Done in this session:**
- **Data rebuilt on the VM** (the user's laptop has only the git clone). English replay and its held-out streams match the recorded sha256 byte for byte. A1 `val.txt`/`test.txt` cannot be rebuilt, so the v2/v3 builds skip the A1 check, declared with `--skip-heldout a1 --skip-reason` and recorded in meta, results, cards and run configs. Decisions: "SFT v2/v3 final runs on the VM".
- **Final runs:** `cpt-sft-v2`, `sft-direct-v2`, `cpt-sft-v3`, `sft-direct-v3` (1 epoch, bf16, RTX 4090; about 28 min each), within 0.001 of the pilots' val losses.
- **Evaluated** (`logs/vm/eval_queue.sh`): replies (fp32), English perplexity (`--langs en`), the judge (Gemma 4 12B; it reproduces Kaggle's judgments 24 of 24), auto metrics, both probes, `results/q2_v2.json` and `results/q2_v3.json`.
- **Judge bug fixed:** a reply identical to one already judged for another model got no judgment (11 pointwise, 1 pairwise). It now gets a copy marked `reused_from`; a stored reply is final; the judge model loads only when there is something to ask. v1's numbers are unchanged. Decisions: "The judge skipped replies it had judged for another model".
- **Results:** the Urdu gain from CPT keeps its direction with every mix (Urdu +0.26 v1, +0.16 v2, +0.17 v3), significant by both tests only for v1 and by the sign test for v3. One epoch halves SFT's English perplexity cost (+6-7% against +12-13%). Urdu accuracy and the eval's 9 facts do not move. v3's facts are mostly chance (34 and 43 right of 454 in Urdu, chance 28 and 29). Decisions: "SFT v2 and v3: results".
- **Report** (6 pages): section 4.4 and Table 8 (the three mixes); the facts table is now Table 9; a limitation on the missing A1 split; the conclusion updated.
- `eval/perplexity.py --langs`, hashes the stream it scores; `eval/q2.py` writes null for an unmeasured language; `kaggle_runs/push.py` test fix.
- `pytest -q`: 5,299 passed.

**Next:**
1. The user reviews and commits (nothing committed yet; data/, runs/, logs/ stay out of git).
2. Debugging the facts (the user's next topic): a name-alignment pilot, i.e. Wikidata en/ur label pairs and code-switched text as a CPT stage on cpt-u75, then SFT and the probes; and turn the name diagnostic (`logs/vm/name-diagnostic/diag_pivot.py` and its results, on the VM only: reading and writing names across scripts) into a tested eval script.
3. Open with the user: delete what urdu-qwen work wrote into PtHW_gen's HF cache (`~/Desktop/PtHW_gen/.cache/hf`, protected, so only with the user's OK): from 2026-12-19 18:15-18:18 `hub/models--Qwen--Qwen2.5-0.5B` (12 MB), `hub/.locks/models--Qwen--Qwen2.5-0.5B`, `xet/logs/xet_20261219T181503210+0500_1423197.log`, and `datasets/` (created by these runs: four tiny json caches, two of them from a pytest run on 2026-12-20 00:52). `tests/conftest.py` now keeps pytest out of it.

## Earlier: session 2026-12-19 (on the VM: why easy facts are wrong, SFT v2 and v3)

GPU work now runs on a VM with an RTX 4090 (user decision; Kaggle is no longer used). Set `HF_HOME=~/.cache/huggingface` for every command here. Details in decisions.md, "GPU work moves to a VM with an RTX 4090".

**Done in this session:**
- **The factual-accuracy problem, measured:** `eval/knowledge_probe.py` -> `results/knowledge_probe.json` (base, Instruct, cpt-u75, cpt-sft). Every model knows most of the 9 facts in English and none gives one in Urdu, whatever the prompt; CPT moves the right Urdu answer up but not enough to generate it. Decisions: "Why the models get easy facts wrong".
- **The published runs rebuilt from the Hub** (`hub/pull.py`): `runs/cpt-u75`, `runs/cpt-sft`; the chat model is the published one, file for file. On the VM in fp32 the eval replies are reproduced exactly. `eval/generate.py` and `eval/perplexity.py` take `--dtype`.
- **SFT v2 data** (`prep/build_sft_data.py --mix v2`): Bactrian-X out, urdu-instruct 17,000 with ethics refusals capped at v1's 1,599, XL-Sum summaries grounded in their articles, and no example that states an eval fact (`prep/eval_facts.py`). Decisions: "SFT v2: the data".
- **v2 pilots** (not reported): English facts back to 7 of 9, Urdu still 0-1. Decisions: "v2 pilots".
- **Cross-lingual facts for v3** (`prep/crosslingual.py`, data in `data/crosslingual/`): 679 Wikidata facts both start models know in English, each asked and answered six ways in Urdu and English and across them (4,074 conversations); fetched from QLever's Wikidata because query.wikidata.org timed out. Decisions: "SFT v3: cross-lingual facts".
- **Fact probe** (`eval/fact_probe.json`, 454 held-out facts; `eval/fact_probe.py` -> `results/fact_probe.json` for base, Instruct, cpt-u75, cpt-sft): every model gives at most 3% of the facts it knows in English in Urdu. Urdu is matched as whole words (decisions: "The fact probe").
- **Pilots** (scratchpad only, not reported): v2 with the ethics cap gives 6 and 1 of 454 facts in Urdu in chat; v3 gives 31 and 44, but almost all of it is chance (the commonest answers: "born in France" for 74 of 109 people). The 9 eval facts stay at 0 in Urdu. Decisions: "v3 pilots". The probe now reports a chance level for every cell.
- `eval/q2.py` takes the two runs to compare (`--first`, `--second`, `--out`), for the v2 and v3 pairs.
- **Report** (6 pages, built on the VM): the judge's accuracy has its own column in Table 5; Table 8 and a failure-analysis paragraph give both fact probes with chance levels. Decisions: "Report: accuracy in its own column".
- The demo runs user input through `normalize()`, as the training data was.

**Was blocked on copying the data from the laptop;** on 2026-12-20 the user had none, so it was rebuilt on the VM (see above).

**Next:**
1. Final builds: `prep/build_sft_data.py --mix v2` and `--mix v3` (needs `data/crosslingual/sft.jsonl`, already on the VM); train `cpt-sft-v2`, `sft-direct-v2`, `cpt-sft-v3`, `sft-direct-v3` (1 epoch, `--micro-batch 16`, `--merge`).
2. Evaluate them in fp32: perplexity, replies to the 72 prompts, the judge (Gemma 4 12B, downloading at about 1.1 MB/s), auto metrics, Q2 tables, both probes.
3. Report: add v2 and v3 (Q2 on the final data, v3's effect against chance in the fact probe; `report/build.py` still names the v1 runs), and SFT-only to Table 8 once its adapter is here.

## Earlier: session 2026-12-06 (session5 checked, Steps 10-13)

**Done in this session:**
- **session5 finished** (all 9 steps exit 0, about 5.4 h) and was fetched into `results/` and `runs/`; logs are in `logs/kaggle/session5/`. Details in decisions.md, "Kaggle session5: the fixes worked; a pairwise parser bug".
  - The SFT models stop: 71 of 72 replies each.
  - Judge pointwise overall (1-5): base 2.24, Instruct 2.65, **cpt-sft 3.64**, sft-direct 3.54. Urdu: base 1.27, Instruct 1.40, cpt-sft 3.36, sft-direct 3.10.
  - Urdu test PPL: base 13.20, Instruct 14.18, cpt-sft 5.77, sft-direct 8.37.
  - **Pairwise parser bug fixed**: "Winner: Answer B" was not parsed (29 of 144). `summarize` now parses again from the stored raw replies. Q2 pairwise: 12 wins, 50 ties, 10 losses for cpt-sft (p 0.83); Urdu 10-23-3 (p 0.09).
- `eval/auto_metrics.py` was run (`results/auto_metrics.json`), and the new `eval/q2.py` writes `results/q2.json`. Paired judge difference cpt-sft minus sft-direct: all +0.10 [-0.04, 0.24]; Urdu +0.26 [0.05, 0.49] (p 0.017); English -0.08 (n.s.). Decisions: "Q2 table".
- `pytest -q`: 5,256 passed.

- The human check of the judge was built, then **dropped** by the user (not in the brief). Decisions: "The human check of the judge is dropped".

- **Step 11 done:** the three repos are public on the Hub ([chat](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-chat), [CPT LoRA](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-cpt-lora), [SFT LoRA](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-sft-lora)), every file checked by sha256. Weights downloaded (`runs/cpt-sft/final`, `merged`; `runs/cpt-u75/final`); `hub/upload.py` stages the three repos with generated cards (`runs/hub/`), and `check` confirmed the adapters rebuild the merged model bit for bit and the replies stop. Decisions: "Step 11: the Hub repos".

- **Step 12 done:** `demo/app.py` (Gradio, CPU, the Hub model), checked with real replies and screenshots. Decisions: "Step 12: the demo".

- **Step 13 drafted:** `report/build.py` writes `report/report.pdf` (5 A4 pages), `report/report.html` and `report/figures/*.svg` from `results/` and `report/template.html`. Every page was rendered and read; figure captions checked against the curves. Decisions: "Step 13: the report".

**Next:**
1. The user reads `report/report.pdf` and adds the group members to `AUTHORS` in `report/build.py` (it has only "Noor Fatima"); then rebuild with `.venv/bin/python report/build.py`.
2. Final check against the brief's deliverables list before submission.

**GPU hours this week:** about 21.5 of 30 used (session5 took about 5.4 h).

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
| 10 | `eval/q2.py`: the Q2 table | **run** 2026-12-06 from session5's results: `results/q2.json`, `results/auto_metrics.json`; the human check of the judge was dropped. 2026-12-20: v2 and v3 on the VM, `results/q2_v2.json`, `results/q2_v3.json` |
| 11 | `hub/upload.py`: Hub repos with generated cards | **uploaded** 2026-12-06: `noorfatima4428/qwen2.5-0.5b-urdu-en-chat`, `-urdu-cpt-lora`, `-urdu-en-sft-lora` |
| 12 | `demo/app.py`: Gradio bilingual chat | **done** 2026-12-06: runs on CPU from the Hub model; shown live from the laptop (hosted Gradio Spaces now need HF PRO) |
| 13 | `report/build.py`, `report/template.html`: the technical report | **drafted** 2026-12-06: 5 pages, every number from `results/`; `report/report.pdf`. 2026-12-20: 6 pages, with the fact probes (Table 9) and the SFT mixes v1-v3 (Section 4.4, Table 8). 2026-12-26: rebuilt around the final pipeline (full CPT + SFT v5), 6 pages |

`pytest -q`: 5,299 passed (2026-12-20).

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
