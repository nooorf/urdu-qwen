# Decisions

Each entry: the decision, the evidence or reason, and its status. The newest entries go at the bottom.

## Step 0: starting point

- **Base model: Qwen/Qwen2.5-0.5B.** The brief fixes it. Its tokenizer is kept unchanged. A vocabulary extension would need new embeddings trained from scratch, and the brief does not ask for one. Step 1 measures how well Qwen's tokenizer covers Urdu, which the report needs either way.
- **Urdu CPT text: the Assignment 1 corpus, unchanged.** It has 1,299.86 MB of text in 961,176 documents (train/val/test split 98/1/1 by document). Cleaning, normalization and exact dedup were already done in A1: see [a1_data_card.md](a1_data_card.md). We use `train.txt` for CPT, `val.txt` for CPT validation loss and `test.txt` for the held-out Urdu PPL that the brief asks for. Neither held-out split is ever trained on. A1's `.bin` files are not used, because they hold A1's own BPE token IDs, not Qwen's.
- **The brief's Stage 1 cleaning on top of A1.** Step 1 re-audits the text for HTML, malformed Unicode, noise characters and duplicates, so that we have evidence rather than assume A1 got it right.
- **`normalize.py` is reused from A1.** It is applied to the Urdu side of the SFT data and to the eval prompts, so that SFT and evaluation see the same character forms as CPT, for example Urdu yeh ی rather than Arabic ي.
- **The corpus never enters git.** Makhzan is copyright, research use only, and the instructor approved it on condition that the corpus link stays private to course staff. Any Kaggle dataset made from it is private. Model weights trained on it are published for research use, and the model card says so.

## Step 2: English replay buffer

- **Source: FineWeb `sample-10BT`** (ODC-By 1.0), the brief's first suggestion. It is already deduplicated per crawl and quality-filtered. The revision is pinned (`9bb295dd…` on 2026-12-04) and recorded in `meta.json`.
- **Extra filters.** FineWeb's language score must be at least 0.85 (FineWeb's own cut is 0.65). A document needs 50 or more words and at most 100,000 characters. We drop documents with any Arabic-script character, U+FFFD or a chat special-token string, and exact duplicates. Arabic-script text is dropped so that English perplexity measures English only, kept apart from Urdu.
- **Sizes: 100 MB train, 5 MB val, 5 MB test.** Qwen reads English at 4.51 bytes per token (smoke run on 0.5 MB of val), so train is about 22M tokens. That is enough English for a 50% mix of a CPT budget of up to about 44M tokens. Val is the English validation loss during CPT; test is the English perplexity in the evaluation.
- **Disjoint parts.** A document's part comes from a hash of its FineWeb id, in proportion to the sizes, so the three parts never share a document.
- **Reading order.** Each sample-10BT parquet file runs through the crawls in blocks: its first 60,000 documents come from only 8 crawls. So we read row groups from all 15 files in turn, at a stride of 97 within each file, and the buffer spans many crawls instead of the first block of one file. pyarrow reads the files directly. Streaming through `datasets` took over 5 minutes before the first record arrived.
- **Full run (2026-12-04).** It read 38,625 FineWeb documents in 324 s and rejected 3,650 (3,504 for language score, 96 too short, 23 U+FFFD, 16 Arabic script, 11 too long). There were no duplicates. Kept: train 31,074 docs (100.00 MB, 16.76M words), val 1,566 (5.00 MB), test 1,549 (5.00 MB). The buffer spans 94 crawls from 2013 to 2024; the largest, CC-MAIN-2018-05, holds 816 documents. Qwen on English val: 4.574 bytes/token and 1.30 tokens/word, so train is about 21.9M tokens. Document length: median 446 tokens, p90 1,376; 19% of documents are over 1,024 tokens. Numbers: `results/english_replay.json`.
- **Caveat.** Qwen2.5 was pre-trained on web text that probably overlaps Common Crawl, so English perplexity on FineWeb is not a clean held-out measure for the base model. It is used only to compare models, which all share that bias: the forgetting question asks how English PPL changes, not its absolute value.

## Step 3: CPT token data

- **Three mixes for Q1: 50%, 75% and 100% Urdu** (English replay 50%, 25% and 0%). 75% is inside the brief's 20–30% replay range and is the planned main run. 100% shows forgetting with no replay, and 50% gives the other end of the curve.
- **Controlled.** Every mix has exactly the same number of tokens (default 30M, EOS included). Documents come in one fixed hash order, and each mix takes a prefix of it. So the Urdu of u50 is contained in u75's, which is contained in u100's, and the English shrinks the same way. Only the share changes. Within a mix, Urdu and English documents are interleaved by hash, so neither language is grouped at the start or end of training.
- **Format.** A flat uint32 stream of Qwen token ids (the vocabulary is 151,665, too big for uint16), with Qwen's `<|endoftext|>` (151643) after every document. The trainer cuts it into fixed-length blocks, so sequence length remains a Step 4 choice. Tokenizer revision pinned: `060db649…`.
- **Cleaning on top of A1.** An Urdu document is dropped if it is not valid UTF-8, or has an HTML tag, U+FFFD, a control/format/private-use character or a chat special-token string (the Step 1 audit checks). It is also dropped if it is an exact copy of a val or test document. Text is tokenized with `split_special_tokens=True`, so `<|im_start|>` inside a document can never become a control token.
- **Held-out streams.** `val_ur`/`test_ur` come from A1 `val.txt`/`test.txt`, and `val_en`/`test_en` from the FineWeb val/test parts. Each holds at most 1M tokens, taken in hash order. val is for loss curves during CPT; test is for the final perplexity of every model.
- **Urdu sampling.** The builder reads a hash sample of `train.txt` sized from the Step 1 bytes-per-token figure. If the sample comes up short it widens the sample and reads again, so the margin affects speed, not correctness.
- **30M tokens is provisional.** Step 4 measures training throughput on the Kaggle GPU. If three runs of a bigger budget fit in the GPU hours, the mixes are rebuilt with `--budget`.

## Step 4: CPT trainer

- **LoRA, r = 64, alpha = 128, dropout 0.05, on all seven projections** (q, k, v, o, gate, up, down): 35.2M trainable parameters, about 7% of the 494M base. The brief allows LoRA or full fine-tuning, depending on compute, and a free T4 decides it. The rank is high for LoRA because CPT has to add a lot of new language, and adapting both attention and MLP is the usual choice when the goal is new knowledge rather than a new format. `--mode full` is there if a larger GPU becomes available.
- **Embeddings are not trained.** The tokenizer is unchanged (Step 0), so there are no new token rows to learn, and Qwen2.5-0.5B ties its input and output embeddings, which peft handles awkwardly. Step 1 measures how much Urdu suffers from the tokenizer, and the report discusses it as a limitation.
- **Optimization.** AdamW, learning rate 2e-4 (LoRA) with 3% warmup and cosine decay to 0, no weight decay, gradient clipping at 1.0, one epoch, seed 1337. These are common LoRA CPT values, chosen in advance and the same for every Q1 run.
- **Sequence length 1,024 and a global batch of 65,536 tokens.** 30M tokens is then 457 optimizer steps, enough for the schedule to matter. Gradient accumulation is derived from the number of GPUs and the micro-batch, so one or two T4s train identically. 19% of English documents are longer than 1,024 tokens; packing splits them across blocks.
- **Precision.** The T4 has no bf16, so it runs fp16 autocast over fp32 weights; bf16 is used where the GPU supports it. The trainer stops if the training loss is not finite, the known fp16 risk with Qwen.
- **Validation.** Urdu and English val loss on 200 blocks (204,800 tokens) each, at step 0 (the untouched base: the "before CPT" point) and every 50 steps. Everything is logged to `log.jsonl` as it happens, so a dead Kaggle session still leaves its curves.
- **Resuming.** `--resume` continues from the newest checkpoint and skips the repeated step-0 evaluation. If the run had already finished (the session died while saving), it loads the checkpoint instead of training: transformers would take one step past `max_steps` there, which a test caught.
- **Laptop check (2026-12-04).** Real Qwen2.5-0.5B, 3 steps on CPU at sequence length 128: it loads, trains, evaluates and merges. The Kaggle benchmark in docs/kaggle.md provides the real throughput.

## Step 6: SFT data

- **Sources: four Urdu, four English, each pinned to a Hub revision** (`prep/sft_sources.py`). Candidates were found by searching the Hub (2026-12-04) and checked by reading their cards and rows, and by measuring script share and Qwen chat-template length. Default quotas give about 20k examples per language:

  | Source | Half | Licence | How it was made | Quota |
  |---|---|---|---|---|
  | `CohereLabs/aya_dataset`, Urdu rows | ur | Apache-2.0 | written by people | all (654) |
  | `large-traversaal/urdu-instruct` | ur | CC BY-SA 4.0 | GPT-4o self-instruct (Alif); 7 tasks, translation both ways | 9,000 of 51,686 |
  | `MBZUAI/Bactrian-X`, `ur` | ur | CC BY-NC 4.0 | Alpaca + Dolly prompts, Google-translated; gpt-3.5 replies | 8,000 of 67,017 |
  | `csebuetnlp/xlsum`, Urdu train | ur | CC BY-NC-SA 4.0 | BBC Urdu articles + summaries, in 5 Urdu instruction templates of ours | 2,500 of 67,665 |
  | `databricks/databricks-dolly-15k` | en | CC BY-SA 3.0 | written by people; QA, closed QA, extraction, summarization | 7,000 of 15,011 |
  | SmolTalk `smol-magpie-ultra`, shard 1 of 6 | en | Apache-2.0 | Llama-3.1-405B; first exchange; quality good/excellent | 8,000 of 68,257 |
  | SmolTalk `smol-summarize` | en | Apache-2.0 | synthetic email/news summaries | 3,000 of 96,356 |
  | SmolTalk `everyday-conversations` | en | Apache-2.0 | short multi-turn chats (6 to 10 turns) | all (2,260) |

- **Why these.**
  - urdu-instruct is the largest clean Urdu set (outside translation, 98% of its prompts are mainly Urdu script), but its replies are short (median 82 characters). Bactrian-X adds longer, more natural replies (median 290) on the classic Alpaca/Dolly task spread. Aya is the only human-written Urdu set we found, and is small. None has much summarization, which the eval needs, so XL-Sum supplies real Urdu summaries.
  - English: Dolly covers the eval's tasks (QA, closed QA, summarization) with human-written answers. SmolTalk was built for SFT of models this size (SmolLM2 360M/1.7B). everyday-conversations are the multi-turn examples: the brief asks that SFT teach turn-taking.
  - Rejected: the Urdu Alpaca translations (`mahwizzzz/urdu_alpaca_yc_filtered` has no data files on the Hub; the others have no licence); `Najaf/urdu_chat_makhzan` (built from Makhzan, which may not be republished); IndicAlign (several GB, and machine translation of the same English sets); full magpie conversations (median 6.6k characters, mostly beyond 1,024 tokens).
- **Licences.** Two sources are non-commercial (Bactrian-X, XL-Sum) and three share-alike (urdu-instruct, XL-Sum, Dolly). The CPT corpus already limits the model to research use (Makhzan), so this adds no new restriction. The model cards list every licence, and note that urdu-instruct and Bactrian-X replies come from OpenAI models.
- **Length cap: 1,024 tokens** in Qwen's chat template (default system prompt included), the CPT sequence length. Nothing is truncated, so no reply is cut. Measured p50/p90 tokens: urdu-instruct 113/184, Bactrian-X 286/849, Dolly 126/392, magpie first exchange 442/689, smol-summarize 260/1,222, XL-Sum 1,805/6,397. Only 40% of XL-Sum fits, still about 27k articles for a quota of 2,500, so the shorter ones are used. Urdu runs at 2.68 bytes per Qwen token on XL-Sum.
- **Cleaning.** The Urdu half goes through `normalize()` paragraph by paragraph: `normalize()` drops empty lines, which would merge a reply's paragraphs. urdu-instruct's reasoning replies start lines with English labels ("Reasoning:" 7,996 times, "Answer:" 9,587); they become the Urdu labels in `prep/sft_text.json`. System prompts (smol-summarize) are folded into the user turn, so Step 7 decides the system prompt for every example alike.
- **Filters**, in order, each counted: source rule, turn structure, U+FFFD/control/special-token strings, AI boilerplate in replies (English "as an AI language model", OpenAI, ChatGPT, GPT-3/4; the Urdu "AI language" phrase), response language, duplicate user turns, eval overlap, held-out overlap, length.
  - **Response language.** A reply must be in the prompt's language: Urdu if at least 50% of its letters are Arabic-script, English if at most 10%. Latin names and terms inside Urdu replies are common, hence the asymmetry. For translation (urdu-instruct, 10,001 examples, both directions) the target language is the one the prompt names ("into English", the Urdu for "English translation"); this regex settles 93% of them, and the rest go by the quoted source text (target = the other language). About 8% of Bactrian-X replies are in English despite Urdu prompts; these are dropped.
  - **Duplicates:** the same user turns compared as words, across all sources, the first source in table order winning.
- **Decontamination** (`prep/decontam.py`), against:
  - the eval prompts (Step 8, `eval/prompts.jsonl`): any shared word 13-gram with an item's input or reference, or a short question (under 13 words) word for word. Originally 8-grams; changed in Step 8 on evidence (see there);
  - held-out text (A1 val/test, FineWeb val/test): shared word 13-grams, sampled 1 in 4 by hash on both sides. A copied passage of 28 words is missed with probability 1%. This matters for XL-Sum: BBC Urdu pages may also be in A1's FineWeb-2 part, and training on a test document would bias the Urdu perplexity.
  - The builder refuses to make a final build without both (`--allow-no-eval`, `--allow-missing-heldout` are for test builds only), so the final SFT build runs after Step 8 and after the corpus is in `data/a1/`.
  - n-grams that are more than half plain numbers do not count. The smoke build's one Urdu held-out hit was a run of numbers ("11 12 13 … 24") matching a page of numbered links; the other two hits were real shared text (a Second Amendment quote in Dolly, a sports article in smol-summarize).
- **everyday-conversations that end on a user turn** (251 of 2,260) lose that unanswered last turn instead of being dropped.
- **Smoke build (2026-12-04, `--limit 3000` per source, English held-out only, no eval prompts).** 16,195 train examples, 4.77M tokens, Urdu 40.8% of examples and 44.5% of tokens. Rejections as expected: XL-Sum 1,785 of 3,000 too long; magpie 883 below quality "good"; Bactrian-X 207 wrong language; Aya 84 duplicates (its re-annotations repeat prompts) and 142 too long. Bactrian-X answers are uneven (a translated prompt can lose its point, e.g. "scientific notation" for 467 gets a non-answer); it stays as the main source of longer Urdu replies, and the failure-case analysis should look for this.
- **Split.** 2.5% of each source goes to val, by hash of the example id, for the SFT validation loss. train is written in hash order, so the languages are interleaved.
- **Known limits.** Urdu has no multi-turn data; Urdu multi-turn ability rests on transfer from the English conversations. A tenth of urdu-instruct is short ethics refusals (9,002 of 51,686 in the source), which may make the model refuse more in Urdu; Step 10 checks for this in the failure cases.

## Step 7: SFT trainer

- **TRL `SFTTrainer` with loss on assistant turns only** (`assistant_only_loss`). Qwen's template has no `{% generation %}` markers, so TRL 1.19 swaps in its training copy of the Qwen2.5-base template. Checked on real SFT examples:
  - it renders the same token ids as Qwen's own template;
  - the trained tokens are each reply plus its closing `<|im_end|>\n`, so the model learns to stop;
  - nothing of the system or user turns is trained.

  The saved tokenizer keeps Qwen's own template. A test counts the trained tokens independently.
- **System prompt: the template's default, "You are a helpful assistant."** It is the Qwen2.5-0.5B (base) tokenizer's default, the one Step 6 counted tokens with, so every example fits in 1,024 tokens. The SFT data has no system turns (Step 6 folded smol-summarize's into the user turn), so every example gets the same one. Step 9 must prompt `sft-direct`, `cpt-sft` and `base` with this template. Qwen2.5-0.5B-Instruct's own default is different ("You are Qwen, created by Alibaba Cloud. …"); Step 9 decides which one it gets.
- **Same LoRA as CPT: r = 64, alpha = 128, dropout 0.05, all seven projections** (35.2M trainable parameters, checked on the real model). One LoRA setting for the whole project means one fewer choice to justify. At 0.5B a lower rank would save almost nothing.
- **Optimization:** AdamW at 2e-4, 3% warmup, cosine to 0, no weight decay, clipping at 1.0, seed 1337: the CPT values.
  - 2 epochs. 39,106 examples is a mid-sized set for a 0.5B model; SmolLM2's SFT used 2 epochs on SmolTalk.
  - A global batch of 64 conversations (about 19.7k tokens on average), so 612 steps per epoch and 1,224 in all. Accumulation adapts to one or two GPUs.
  - The loss is the mean over the step's trained tokens, so long and short replies weigh per token.
  - The final checkpoint is kept, not the best by val loss: Q2 compares both runs at the same step.
- **Batching: length-grouped, padded, no truncation.**
  - Padding-free and packed batches need flash attention to keep examples apart, and the T4 has none. Random batches of 8 would be about two thirds padding (median 250–450 tokens, maximum 1,024), so batches are grouped by length (`group_by_length`).
  - An example longer than 1,024 tokens stops the run instead of being cut; Step 6 already drops them.
  - All examples are used: the last micro-batch of an epoch is short. `dataloader_drop_last` would also have dropped val examples.
- **Validation:** loss on the Urdu and English halves of `val.jsonl` (457 and 562 conversations), at step 0 (the starting model) and every 100 steps, logged to `log.jsonl` as for CPT.
- **Provenance:** the trainer refuses SFT data whose sha256 differs from `meta.json` or that comes from a test build (no decontamination). `config.json` records:
  - the sha256 of both files and the token counts (total and trained);
  - the starting model; for a CPT `merged/` folder, also that run's name, final val losses and tokens.
- **Generation:** `final/` and `merged/` hold a generation config that stops at `<|im_end|>` or `<|endoftext|>`. The base model's config stops only at `<|endoftext|>` and would run on past the end of the reply.
- **Q2.** `sft-direct` starts from Qwen2.5-0.5B at the pinned revision; `cpt-sft` starts from the chosen CPT run's `merged/`. Every other argument is the same. `sft-direct` does not depend on CPT, so it can run as soon as the benchmark is done.
- **Laptop check (2026-12-04).**
  - Real Qwen2.5-0.5B, 2 steps on CPU with 16 real examples: it loads, trains, evaluates per language and merges. Its val losses there cover only 2 conversations per language; the Kaggle benchmark's step-0 lines give the base model's loss on the whole val set.
  - The tests (`tests/test_sft.py`) use a tiny random Qwen2 with the real tokenizer, covering masking, logs, saving, resuming, the data checks and the length limit.

## Step 8: eval prompts

- **72 prompts: 3 tasks (QA, summarization, translation) x 2 languages x 12** (`eval/build_prompts.py` writes `eval/prompts.jsonl`; numbers in `results/eval_prompts.json`). The brief asks for 50+; 12 per cell gives every task-language cell enough items to report on its own. An item's `lang` is the language of its instruction and the language its reply must be in, so the language-consistency metric (Step 9) needs no per-task rule.
- **QA: 12 hand-written questions, the same in Urdu and English** (`eval/qa_items.jsonl`), with hand-written references: 9 factual (6 about Pakistan, 3 general science and history) and 3 explanatory (why the sky is blue, weather vs climate, seasons). Parallel pairs let the report compare Urdu and English answers to the same question. The prompt is the question alone. The Urdu is written out in the data file (not as escapes) so it can be read and checked; a test keeps it in `normalize()` form.
- **Summarization: XL-Sum test split**, BBC Urdu and BBC English (CC BY-NC-SA 4.0); the reference is the professional summary. Articles of 150 to 600 Qwen tokens, so every model sees the whole article inside a 1,024-token context. The SFT data uses only XL-Sum Urdu's train split.
  - **XL-Sum's reference is the article's first sentence, removed from the text,** so it can hold facts the input lacks (a UN worker's nationality, a death toll). Step 9's judge must score faithfulness to the article and use the reference only as a guide.
- **Translation: WMT24++ en-ur_PK** (Apache-2.0), human post-edited references. Urdu items translate English into Urdu with an Urdu instruction; English items translate Urdu into English with an English instruction. FLORES+ would be the usual choice but is gated.
  - Only the news and literary domains. Social posts are mostly @handles and slang; speech segments are noisy video transcripts (an Alexa song request, a cartoon, an advert with an email address), and one reference left "we need to spin around" in English.
  - 12 to 45 English words, at most 2 segments per document (news and literary have only 21 usable documents), the canary row and bad sources excluded. Each segment's direction comes from its own hash, so excluding one item in review changes only that item (checked: one exclusion swapped exactly one id). Result: 6 news and 6 literary items per direction; the literary ones come from three stories with invented names.
- **Fixed instructions** (`eval/instructions.json`), one per task and language, worded differently from the SFT templates. Each dataset is pinned to a revision and items are taken in hash order, so a rebuild selects the same items.
- **Review.** `data/eval/review.md` (generated, not committed) shows every prompt with its reference. A rejected item goes into `eval/excluded.json` with its reason, and the next candidate replaces it. Excluded so far (Claude's read-through, 2026-12-04): an English article that opens with a byline and Twitter handle and has a first-person reference, and an all-caps fiction line around an invented word. **User review done (2026-12-04): all 72 items and `eval/qa_items.jsonl` read; no further changes.**
- **SFT decontamination against the eval set: 13-grams, not 8-grams.** Measured over every record of the eight SFT sources (2026-12-04): 8-grams matched 1,045 records, 1,021 of them in XL-Sum Urdu. They were stock news phrases, not copies: "... told the BBC that" (655 records), "won the toss and chose to bat first" (136), "was shot dead" (55). No eval 13-gram matched more than two records. With 13-grams, 12 records matched: the same Moon-landing question in urdu-instruct; six XL-Sum train articles that are other BBC write-ups of eval stories (Bush-Zardari meeting, Waziristan spies, ICC donation, Hilla mosque); and five Bactrian-X replies that are the single word "Urdu" (identify a sentence's language), matching the QA reference "Urdu." word for word. So short texts match word for word only when they are questions (`input`), never references. Final rule, recounted: 7 records, all real copies (the Moon question and the six XL-Sum articles); the final SFT build drops them.
- **SFT decontamination uses only `input` and `reference`.** The instruction is left out: a generic instruction shared with SFT examples is not contamination, and including it would drop every SFT example that happens to use the same phrase. QA items have no instruction, so their question is the input.
- **Licences.** `eval/prompts.jsonl` holds XL-Sum text (CC BY-NC-SA 4.0: attribution, non-commercial, same licence) and WMT24++ text (Apache-2.0); `results/eval_prompts.json` records the sources and revisions. Fine for a research repository.

## Step 9: evaluation code

- **Five scripts.** `eval/perplexity.py`, `eval/generate.py` and `eval/judge.py` need a GPU (Kaggle). `eval/auto_metrics.py` and `judge.py summarize` run on the laptop. `eval/models.py` names the models of plan.md. `base` and `instruct` are pinned Hub revisions (Instruct: `7ae55760…`); a trained run is its `merged/` folder. Each script writes one results file per model and skips models already done, so Kaggle sessions can add models one at a time.
- **Precision: bf16 where the GPU has it, else fp32; never fp16.** A 0.5B model fits in fp32 on a T4, and fp32 avoids the fp16 overflow risk. The CPT trainer's val losses ran under fp16 autocast, so the reported perplexities come from `perplexity.py` alone.
- **Perplexity:** the Step 3 test streams (A1 `test.txt`, FineWeb test; 1M tokens each, never trained on), in 1,024-token blocks, as in CPT validation. Per-token perplexity compares directly across models, because all of them use Qwen's tokenizer unchanged.
- **Prompting (user decision, 2026-12-04): each model gets its own template's default system prompt.**
  - base, sft-direct and cpt-sft get "You are a helpful assistant." (the base tokenizer's default, used in SFT).
  - Instruct gets its own: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." Each model is prompted the way it was trained, so the official baseline is not handicapped.
  - base has no chat training; it gets the same ChatML prompt as a reference point (plan.md).
- **Decoding, the same for every model:**
  - greedy, so one deterministic reply per prompt;
  - repetition penalty 1.1, the value Qwen2.5-0.5B-Instruct ships with: greedy decoding of a 0.5B model loops without one;
  - at most 512 new tokens, stopping at `<|im_end|>` or `<|endoftext|>`.

  Generation runs one prompt at a time. transformers' repetition penalty also counts padding tokens, and Qwen's pad token is `<|endoftext|>`, a stop token, so batching would make a reply depend on its batch. 72 prompts take minutes per model.
- **Language consistency and code-switching** (`auto_metrics.py`) use Step 6's script share: Arabic-script letters / (Arabic-script + Latin letters).
  - A reply is in language if Urdu is at least 0.5 (for Urdu prompts) or at most 0.1 (for English prompts), as in Step 6.
  - Buckets show code-switching: Urdu ≥ 0.8, mostly Urdu 0.5–0.8, mixed 0.1–0.5, English ≤ 0.1. Measured on the references: the human Urdu translations range from 0.825 to 1.0 (names stay in Latin script), and every other reference is 1.0 or 0.0. The results file shows the references' own buckets beside the models'.
- **chrF++ against the references** (sacrebleu 2.6.0, corpus level), for translation and summarization: free and deterministic, and a check on the judge.
  - Urdu replies are put in `normalize()` form first, as the references are, so character variants (Arabic yeh, presentation forms) do not count as errors.
  - For summarization chrF++ is a rough signal only: XL-Sum's reference is the article's first sentence (Step 8).
- **Judge: an open model on a free GPU, not a paid API (user decision, 2026-12-04: no spending on the project).** `google/gemma-4-12B-it`, revision `43c9d014…`.
  - Searched the Hub (2026-12-04) for Gemma 4 instruction models: 31B (62.5 GB), 26B-A4B (a mixture of experts, 51.6 GB), 12B (23.9 GB), and small E4B/E2B. All are Apache-2.0 and not gated. Gemma is trained on many languages, Urdu among them.
  - It is not a Qwen model, so it has no reason to favour the Qwen models it judges.
  - 12B is the largest that downloads and fits comfortably on a Kaggle T4: 4-bit NF4 weights (bitsandbytes 0.50.2) with fp32 compute. The T4 has no bf16, and Gemma models have a known history of fp16 overflow.
  - Greedy decoding, with the template's thinking turned off: thinking would cost a long hidden reasoning pass per judgment on a T4. Instead, the judge writes a short rationale before its scores.
  - **Limitation:** a 4-bit 12B judge reads Urdu less reliably than a frontier model. The report says so. Step 10 adds a human check: the user, who reads Urdu, rates a blind sample of judgments, and the report gives the agreement. chrF++ and the script-based metrics do not depend on the judge.
- **Pointwise scores.** Every reply of base, Instruct, sft-direct and cpt-sft gets three 1–5 scores (overall = their mean) and a yes/no hallucination flag, with task-specific definitions:
  - accuracy: correct answer (QA); faithfulness to the article and its main point (summarization, scored against the article, not XL-Sum's reference, per Step 8); full meaning kept (translation);
  - fluency in the required language;
  - instruction following: right language, right form (one or two sentences; only the translation), no unrelated extra text. A reply not in the required language gets at most 2 for fluency and instructions.
  - An empty reply gets 1s without a judge call.
  - The judge sees the task as the model saw it, the reference and the reply, never a model name.
  - Reported with 95% bootstrap intervals over items: 12 items per task-language cell is small, and the intervals show it.
- **Pairwise for Q2: cpt-sft against sft-direct, every item in both orders** (A/B, then B/A), so position bias cancels.
  - An item counts as a win if the model wins more orders than it loses, as a tie otherwise.
  - Wins against losses get an exact two-sided sign test. The order-agreement rate measures the judge's own consistency.
  - About 430 judgments in all: 288 pointwise, 144 pairwise.
- **Bookkeeping.**
  - Each judgment is keyed by a hash of the judge, the prompt version (`v1`) and the full judge prompt. A rerun skips judgments already made, and two GPUs split the work (`--shard`).
  - Regenerated replies get new judgments, and the summary keeps only the newest per model and prompt.
  - The summary refuses a folder that mixes judges or prompt versions.
- **Laptop check (2026-12-04).** The tests use a tiny random Qwen2 with the real tokenizer:
  - perplexity equals a direct cross-entropy computation;
  - generation writes every prompt in order and is deterministic;
  - auto metrics, and the judge's parsing, resuming, sharding, order handling and summaries, run against a fake judge (`tests/test_eval.py`).
  - Real base and Instruct, 6 Urdu QA prompts on the CPU (at most 128 new tokens; not results, a check of the code):
    - base, never chat-trained, produces broken Urdu and the stray piece "ughty". It does the same without the repetition penalty, so the decoding settings are not the cause.
    - Instruct stops by itself when it is done: "The capital of Pakistan is Islamabad." took 7 tokens. In Urdu it rambles in lists and drifts into Persian forms ("است", "کرده‌ام", "دارد"). In English it adds false detail: the Indus "flows through Punjab, Haryana, and Uttar Pradesh".
    - These are the failure cases the report needs. The Persian drift does not show in the script-share metric (same alphabet), so the judge's fluency score has to catch it.

## Kaggle runs launched by Claude (2026-12-04)

- **User decision:** Claude uploads the data and launches the GPU runs itself, with standing permission for the runs in plan.md. It asks first only for runs outside the plan or over the week's 30 GPU hours. CLAUDE.md is updated to match.
- **How:** the Kaggle CLI, already logged in on the laptop. `kaggle_runs/push.py` stages and uploads the datasets, pushes a job and fetches its output. `kaggle_runs/jobs.py` lists each session's steps, and `kaggle_runs/runner.py` runs them on Kaggle.
- **Datasets are private, always.** `kaggle datasets create` is private by default, and `push.py` never passes `--public` (a test checks).
  - `urdu-qwen-cpt` holds A1 tokens, Makhzan included (rule 1).
  - `urdu-qwen-sft` holds non-commercial and share-alike sources (Step 6).
  - `urdu-qwen-code` is `git archive HEAD` with a `VERSION` file naming the commit, so only committed code runs on Kaggle, and every result can be traced to a commit. No GitHub token is needed.
- **One session per job, as a script kernel on GPU T4 x2 with internet.**
  - A failed step is logged, and the next one still runs: a benchmark failure should not cost the evaluation behind it.
  - The Hugging Face cache goes to the largest disk outside `/kaggle/working`, because the judge model is 24 GB and `/kaggle/working` is the saved output.
  - Weights stay on Kaggle. `fetch` copies `results/` into the repo, each run's `config.json`, `log.jsonl` and `metrics.json` into `runs/`, and the logs into `logs/kaggle/<job>/`.
- **The folder is `kaggle_runs/`, not `kaggle/`:** a `kaggle/` folder on the path would shadow the `kaggle` package.

## Kaggle session1: what failed and the fixes (2026-12-04)

session1 ran for 66 minutes on T4 x2. Evaluation and the judge smoke test worked. All four benchmarks failed. Logs: `logs/kaggle/session1/`.

- **CPT ran out of memory at micro-batch 8.** The logits are 1,024 positions x 151,936 words per sequence, so at micro-batch 8 one fp32 copy is 4.64 GiB. PyTorch had 9.17 GiB allocated when it asked for the next copy, on a 14.56 GiB card. The 1-GPU run was worse: with both GPUs visible, the Trainer used DataParallel, which gathered 16 sequences of logits (9.27 GiB) on GPU 0.
  - Fix: micro-batch 4 by default in both trainers. That halves the logits, for a peak of about 9 GiB. The global batch is fixed in tokens (CPT) or conversations (SFT), so gradient accumulation doubles and training is unchanged: still 612 SFT steps per epoch.
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set in the runner, against fragmentation (2.42 GiB was reserved but unused).
  - session2 also benchmarks micro-batch 2 on two GPUs, as the fallback.
- **SFT on one GPU: SFTTrainer refuses `nn.DataParallel`.** A plain `python` process saw both GPUs. Fix: the 1-GPU benchmarks run with `CUDA_VISIBLE_DEVICES=0`. Real runs use `accelerate launch` (DDP).
- **SFT on two GPUs: "bf16 gemm not supported".** `torch.cuda.is_bf16_supported()` says True on a T4 (compute capability 7.5), where bf16 is only emulated, so the trainers picked bf16 and cuBLAS refused it.
  - Fix: `train/runinfo.native_bf16()` is True only when every GPU has compute capability 8.0 or higher.
  - Training on a T4 is now fp16 autocast over fp32 weights, with the loss scaler. The trainers stop if the loss is not finite.
  - Evaluation (`eval/models.pick_dtype`) is now fp32 on a T4. fp16 risks overflow in Qwen2.5's activations, and fp32 is cheap at 0.5B.
  - Tests: `tests/test_runinfo.py` fakes T4, P100, A100 and mixed GPUs.
- **The same bug made session1's perplexity and replies run in emulated bf16.** They are moved to `logs/kaggle/session1/results-bf16/` and not used. Every reported number will come from the fp32 rerun in session2.
  - For reference, perplexity in bf16 was: base Urdu 13.21 and English 20.80; Instruct Urdu 14.20 and English 22.17.
  - Perplexity took 37.6 minutes and generation 18.7 minutes.
- **The judge smoke test worked:** Gemma 4 12B in 4-bit, 4 of 4 replies parsed in 49 s, with sensible rationales.

## Kaggle session2: benchmarks, and the plan for Q1 (2026-12-04)

session2 ran for 97 minutes on T4 x2 (commit `b6740aa`). Every step passed. Numbers: `runs/bench-*/metrics.json`, `results/ppl/`, `logs/kaggle/session2/`.

**CPT (u75, 20 steps of 65,536 tokens, fp16):**

| Run | Tokens/s | Peak GPU memory | Mean train loss |
|---|---|---|---|
| 1 GPU, micro-batch 4 | 1,635 | 10.67 GB | 2.6190 |
| 2 GPUs, micro-batch 4 | 3,303 | 10.81 GB | 2.6188 |
| 2 GPUs, micro-batch 2 | 3,270 | 6.89 GB | 2.6190 |

- Two GPUs are 2.0x one GPU. The three runs reach the same loss and the same val perplexities to the third decimal, so the GPU count and micro-batch do not change training, as intended.
- Micro-batch 4 stays the default: it fits with 3.7 GB to spare, and micro-batch 2 is no faster.
- **Token budget: 30M per CPT run stays.** At 3,300 tokens/s on 2 GPUs a run takes about 2.5 h, inside the plan's 2–3 h. The three Q1 runs come to about 7.6 h of the week's 30, and sft-direct, cpt-sft and the full evaluation need about 6 h more. A larger budget would not leave room for a failed run.

**SFT (20 steps of 64 conversations, fp16):**
- 1 GPU: 2,631 tokens/s, 13.5 s a step.
- 2 GPUs: 4,626 tokens/s, 5.1 s a step.
- Peak memory is 3.5 GB.
- The two runs saw different conversations in their first 20 steps (710k vs 470k tokens): the length-grouped sampler depends on the number of processes. Their losses are therefore not comparable.
- **Epochs: 2 stays.** The train set is 12.05M tokens, so an epoch on 2 GPUs is about 45 min, and two are about 1.5 h; 5.1 s a step x 1,224 steps (1.7 h) is the upper bound, since the first batches are the longest.

**Evaluation in fp32:** perplexity takes 7.3 min per model and language, and generation 10.5 min (base) and 8.7 min (Instruct) for 72 prompts.

| Model | Urdu test PPL | English test PPL |
|---|---|---|
| base | 13.20 | 20.79 |
| Instruct | 14.18 | 22.15 |

- These are the reference points for Q1. They match session1's bf16 numbers to within 0.1%.
- Replies that hit the 512-token limit: base 31 of 72, Instruct 18 of 72.

**Session3 is Q1:** cpt-u75, cpt-u50 and cpt-u100 (in that order, so u75 is done first), then their perplexity. That is about 8.7 h of the 12 h session limit.
- The merged weights stay in the session's output. Session4 (sft-direct, cpt-sft from the chosen checkpoint, and the full evaluation) attaches it as an input.
- `push.py fetch` now skips `final/`, `merged/` and `checkpoint-*/` files, so the weights are not downloaded.

## Corpus rebuild, Step 1 audit and Step 3 run (2026-12-04)

- **Corpus rebuilt from A1's raw bundle** (the final Drive folder is not shared with us). The bundle passed its `SHA256SUMS` and, once restored into the A1 clone, `EXPECTED_SHA256`. A1's pipeline (extract, normalize and language filter, dedup, budget, split) ran in 56 minutes on the laptop. **`train.txt` sha256 is `aec4bbb7…5203c6`, the value in A1's `tokenizer/train_log.json`**, so the corpus is byte for byte A1's. Totals match A1's data card: train 941,950 docs / 1,273.55 MB, val 9,613 / 13.43, test 9,613 / 12.87.
- **Step 1 audit** (`results/a1_audit.json`, 7 min): integrity OK against `manifest.json` for all three splits; no exact duplicates within or across splits; no invalid UTF-8, empty documents, special-token strings or text that `normalize()` would still change. Qwen reads Urdu at 2.67 bytes/token (3.14 tokens/word; 0.4% of tokens are pieces of a character), so train is about 472M Qwen tokens and a 30M-token run uses 6% of it.
- **No new filters.** What the audit flags and Step 3 does not already drop (HTML tags, U+FFFD, suspicious characters: under 500 train docs) was read in the audit's examples:
  - emails (248 docs) are FineWeb-2's anonymised placeholders (`email@example.com`, `firstname.lastname@example.org`), not personal data;
  - "mostly Latin" docs (5,126) are Urdu Wikipedia stubs about footballers whose club names are in English: Urdu text, kept;
  - URLs (979 docs) are ordinary in web text;
  - wiki markup (598 docs, 0.06%) is mostly a "related article" link line from web pages. Too small to matter.
- **Step 3 run** (`results/cpt_data.json`, 1 min): u50, u75 and u100 are 30,000,000 tokens each; val/test streams are 1M tokens per language. Of 76,670 sampled Urdu documents, 27 were dropped (18 suspicious characters, 7 U+FFFD, 2 HTML tags).
- **Step 6 final build** (`results/sft_data.json`, `docs/sft_data_card.md`, 1.5 min): train 39,106 examples, 12.05M tokens, Urdu 46.5% of examples and 47.8% of tokens; val 1,019. Every source filled its quota except Aya Urdu (366 of its 654 rows pass: 142 too long, 84 duplicates, 60 wrong language). Bactrian-X lost 716 replies to the language check; magpie lost 3,536 rows below quality "good".
  - **Eval overlap:** 2 examples dropped (the Moon-landing question in urdu-instruct, one XL-Sum write-up of an eval story); the other copies found in Step 8 lie beyond the quotas in hash order.
  - **Held-out overlap: 40 XL-Sum examples dropped, 4 of them real copies.** Four XL-Sum train articles are 61% to 96% present in A1's val split (e.g. a Galle Test report, a Saeed Ajmal story): BBC Urdu pages reached A1 through FineWeb-2. The other 36 share a single 13-word stock phrase or quote with a held-out document (median 3% of the article), such as "... told BBC Urdu service in an interview that". These are false positives, kept as drops: XL-Sum has about 27k usable articles for a quota of 2,500, so each is replaced by the next article, and a looser rule would risk missing partial copies.

## Kaggle session3: Q1 results and the CPT checkpoint for cpt-sft (2026-12-05)

session3 ran on T4 x2 from commit `6e4b8c3` and finished at 03:40 UTC. Every step exited 0: each CPT run took 156 min (457 steps, 29.95M tokens, 3,389 tokens/s, peak 10.81 GB), and perplexity for the three runs took 42.5 min. Logs are in `logs/kaggle/session3/`; the table and curves are in `results/q1.json` (`eval/q1.py`).

- **fp16 held.** This was the first full-length fp16 run. The loss stayed finite in every logged step of all three runs. One logged step (cpt-u100, step 35) has `grad_norm: nan`. That is the loss scaler finding an overflow, skipping that update and lowering the scale; the loss and the val curve show no effect.
- **The runs are controlled.** `eval/q1.py` compares the three `config.json` files: only `mix`, `train_bin` and `run_name` differ (CLAUDE.md rule 3). It stops if anything else differs.

**Q1 (fp32 perplexity on the held-out test streams; change against base):**

| Model | Urdu share | Urdu PPL | English PPL |
|---|---|---|---|
| base | – | 13.20 | 20.79 |
| Instruct | – | 14.18 | 22.15 |
| cpt-u50 | 50% | 5.42 (−58.9%) | 20.50 (−1.4%) |
| cpt-u75 | 75% | 5.13 (−61.2%) | 20.79 (−0.0%) |
| cpt-u100 | 100% | 4.93 (−62.7%) | 23.63 (+13.7%) |

- **Urdu: most of the gain comes from any CPT at all; more Urdu adds little.** 15M Urdu tokens (u50) already cut Urdu PPL by 59%. Going from 50% to 75% Urdu gains another 5.4% relative, and going from 75% to 100% only 3.9%.
- **English: replay prevents forgetting; no replay costs 14%.** With 25% or 50% English replay, English PPL stays at the base model's level. The English replay is FineWeb, the same source as the English test stream, which probably explains why u50 is slightly better than base. Without replay (u100), English PPL rises 13.7%.
- **Answer to Q1:** more Urdu helps Urdu, with diminishing returns. Dropping English replay entirely costs English, while 25% replay costs nothing measurable.

**Decision: cpt-sft starts from cpt-u75.**
- **Rule** (`eval/q1.py --en-tolerance 0.02`): the lowest Urdu test PPL among mixes whose English test PPL is at most 2% above base. u50 and u75 qualify, and u75 has the lower Urdu PPL. u100's Urdu PPL is only 3.9% better than u75's, and its English is 13.7% worse.
- The rule was written after the results came in, so it does not prove anything by itself. The choice does not depend on the 2%, though: any tolerance from 0% up to 13.6% picks u75. Only a tolerance that accepts u100's 13.7% English loss would change it.
- It is also the brief's 20–30% replay.
- The rule is recorded in `results/q1.json` (`choice`), and `kaggle_runs/jobs.py` (`Q1_CHOICE`) is tested against it.
- **Status:** decided 2026-12-05. The user agreed with u75 in the session.

## Session4: Q2 and the full evaluation in one Kaggle session (2026-12-05)

- **One session for all of Step 10's GPU work.** It runs cpt-sft (from session3's `cpt-u75/merged`) and sft-direct (from base), with the same SFT data, settings and seed; only `--model` differs, and a test checks that. Then it runs their perplexity and replies, and the judge: pointwise for base, Instruct, cpt-sft and sft-direct, and pairwise for cpt-sft vs sft-direct.
- **Session3's output is an input** (`kernel_sources` in the kernel metadata). The runner finds the folder holding `<run>/merged/config.json` and sets `PREV_RUNS`. `push.py launch` refuses to start a job whose source job has not completed.
- **Both GPUs work during evaluation.** SFT uses both through DDP. Perplexity, generation and the judge are one process per GPU (`jobs.on_both_gpus`, `CUDA_VISIBLE_DEVICES=0/1`): one model per GPU, or judge shards 0/2 and 1/2. The step fails if either process fails. The judge's 24 GB weights download in a step of their own first, so two processes do not download the same file at once.
- **base and Instruct replies are not regenerated.** The committed session2 files are copied into the output, and `generate.py` skips models already there. Decoding is greedy, so a rerun would give the same replies.
- **Estimate** from session2's rates: SFT 1.5–1.7 h each, perplexity 15 min, replies 10 min, judge download 4 min, judge 45–90 min (432 judgments). That is about 5–5.5 h of the 12 h limit. Sessions 1–3 used about 11.5 GPU hours (1.1 + 1.6 + 8.6 plus setup), so the total stays under 30.
- **final/ and merged/ of both SFT runs stay in the output** for the Hub upload (Step 11) and the demo (Step 12).

## Kaggle session4: what failed and the fixes; session5 reruns it (2026-12-05)

Session4 ran 4.5 h (about 16 GPU hours this week in all). Training, perplexity and generation exited 0; both judge steps exited 1.

- **The SFT runs trained cleanly but their models never stop.** Both runs: 1,224 steps, 24.1M tokens, finite loss throughout. Final val loss: Urdu 1.191 (cpt-sft) vs 1.263 (sft-direct), English 1.575 vs 1.576. But all 72 replies of each model ran to the 512-token limit (Instruct stopped on its own in 54 of 72, base in 41). Each reply gives a sensible answer, then a junk token where `<|im_end|>` belongs ("FilterWhere", ".getTag"), then repeats itself.
- **Cause: `<|im_end|>` cannot be learned with LoRA on this base.** In Qwen2.5-0.5B (base), the embedding rows of `<|im_start|>` and `<|im_end|>` were never trained: `<|im_end|>`'s row points the same way as 5,012 other rows (cosine > 0.9; about 5,000 at 1.0) and is shorter than many of them (norm 0.30; "FilterWhere" 0.50). The output layer is tied to the embeddings, and LoRA on the projections does not touch them. So a hidden state that favours `<|im_end|>` favours those junk tokens more: the model learned *where* a reply ends but cannot rank the token first. Checked on the laptop with sft-direct's adapter: at the end of the answer, the raw logits are FilterWhere 10.88, two other junk tokens 10.76 and 10.70, `<|im_end|>` 10.55. It never stops, with or without the 1.1 repetition penalty (0 of 6 either way), so the penalty is not the cause.
- **Fix: train those two embedding rows.** `train/sft.py --train-tokens` (default `<|im_start|> <|im_end|>`) makes the embedding matrix trainable with a gradient mask that zeroes every other row; with weight decay 0, Adam leaves those rows exactly unchanged (a test checks every other row is bit-identical after merging). That adds 2 x 896 parameters; the output layer is the same tensor, so TRL's fused loss trains the rows on the output side too. PEFT's `trainable_token_indices` was tried first: TRL 1.19's fused loss reads `lm_head.weight` and `.bias` directly and fails on PEFT's wrapper (and refuses adapters on `lm_head`). The rows are saved as `token_rows.safetensors` in `final/` and in each checkpoint (`--resume` restores them); `merged/` has them in its embeddings. CPT is unchanged. Both Q2 runs get the same fix, so the ablation still changes only the start model.
- **The judge ran out of GPU memory.** In 4-bit, the weights left unquantized stay fp32: Gemma 4 12B's tied 262,144 x 3,840 embedding alone is 4 GB, so the weights fill about 10-11 GB of the T4's 14.6. Batches of 4 long prompts (the failed allocation was 414 MiB in an MLP, about 4 x 1,770 tokens) did not fit. The session1 smoke test had used 2 short prompts. Shard 0 had judged 16 of 144 items. Fix in `eval/judge.py`: batches are formed shortest first; a batch that runs out of memory is split in two, down to one prompt; a prompt that does not fit alone is recorded with `error: "out of memory"` and no verdict (counted unparsed, retried by the next run); `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; and the memory after loading is logged. The judge model, its quantization and fp32 compute are unchanged, so judgments stay comparable.
- **Session4's results are not used.** Its perplexities (Urdu test: cpt-sft 5.76, sft-direct 8.35; English: 23.30, 23.47), replies and 16 judgments are of the models that never stop. They are kept in `logs/kaggle/session4/results/` (not in git), and session5 replaces them.
- **Session5 = session4's steps again** (`jobs.q2_steps()`, a test checks that the two are the same), from the same session3 checkpoint. Estimate: SFT about 1.9 h each (the embedding gradient adds a little), perplexity 15 min, replies under 20 min now that the models stop, judge 1-1.5 h: about 5.5-6 h, which brings the week to about 22 of 30 GPU hours.

## Kaggle session5: the fixes worked; a pairwise parser bug (2026-12-06)

Session5 ran from commit 59aec96 (2026-12-05 13:06 to 18:27 UTC, about 5.4 h). All 9 steps exited 0. Results were fetched 2026-12-06 into `results/` and `runs/`; the logs are in `logs/kaggle/session5/` (not in git).

- **The SFT models now stop.** cpt-sft and sft-direct each stop on their own in 71 of 72 replies (one Urdu reply each still hits 512 tokens). Replies run 2–512 new tokens, median 54 (English) and 74–88 (Urdu), and none is empty. For comparison, Instruct stops in 54 of 72 and base in 41.
- **SFT** (both runs: 1,224 steps, 24.1M tokens, about 1.9 h each, 3,600 tokens/s). Final val loss: Urdu 1.058 (cpt-sft) vs 1.129 (sft-direct); English 1.391 vs 1.391.
- **Perplexity (A1 test / held-out FineWeb, 1M tokens each).** Urdu: base 13.20, Instruct 14.18, cpt-u75 5.13, cpt-sft 5.77, sft-direct 8.37. English: base 20.79, Instruct 22.15, cpt-u75 20.78, cpt-sft 23.29, sft-direct 23.56.
- **The judge fitted.** It loaded at 10.2 GB, a batch of 4 ran out of memory twice and was split as designed, and no prompt failed alone.
- **Pointwise:** 5 of 288 replies unparsed. The judge misspelled the label ("Hallucation", "Hallination") or left out the hallucination line. These are judge format failures and stay unparsed; the parser is not widened to accept misspellings.
- **Pairwise parser bug, fixed.** 29 of 144 pairwise replies were unparsed: every one ended "Winner: Answer A" or "Winner: Answer B", and `parse_pairwise` accepted only "Winner: A/B/tie". All "Winner: Tie" replies parsed, so the summary dropped wins and kept ties, which biased it toward ties (22 of 72 items incomplete; 3 wins, 45 ties, 2 losses). The fix: `parse_pairwise` accepts an optional "Answer" before the letter, and `judge.py summarize` now parses again from each stored `raw` reply, so a parser fix applies without new judgments. Records with no raw reply (empty answers, out of memory) keep their stored verdict. After the fix: 0 incomplete; cpt-sft vs sft-direct 12 wins, 50 ties, 10 losses (sign test p 0.83); Urdu 10–23–3 (p 0.09); English 2–27–7 (p 0.18); Urdu summarization 8–3–1 (p 0.04, but the two orders agree on only 25% of those items). The pointwise numbers are unchanged by the re-parse.
- **To check with the human review:** the judge's hallucination flag is "yes" on 100% of translation items for every model, including Instruct's English translations, which score 3.0 overall. It looks unreliable on translation, so the hallucination rate should be reported without translation, or not at all.

## Q2 table: eval/auto_metrics.py and eval/q2.py (2026-12-06)

- **Auto metrics** (`results/auto_metrics.json`) over session5's replies. Both SFT models answer in the prompt's language 72 of 72 times; Instruct does 65 and base 55 (Instruct answers 7 Urdu prompts in English). chrF++, cpt-sft vs sft-direct: Urdu summarization 30.6 vs 26.4, Urdu translation 14.7 vs 15.6, English translation 24.5 vs 22.8.
- **`eval/q2.py` writes `results/q2.json`**: each model's perplexity, judge scores, hallucination rate, language consistency, replies that hit the limit and chrF++; cpt-sft against sft-direct; the SFT runs and their loss curves. Like `q1.py`, it stops if the two runs differ in more than the start model (arguments `model`, `revision` and `run_name`; data hashes, token counts and derived settings must match), if the replies were made with different decoding or prompts, if the perplexities were measured on different text, or if `judge_scores.json` is not the current summary of `results/judge/`. Each model's replies use its own chat template's default system prompt (Instruct's names Qwen), so only the two Q2 models must match there. `judge.load_judgments` and `judge.summary` are shared by `summarize` and `q2.py`.
- **Paired judge comparison.** On the items both models got a verdict for, cpt-sft's overall score minus sft-direct's, with a 95% bootstrap interval and a sign test. This is the pointwise counterpart of the pairwise verdicts, and it uses every item rather than 72 two-order verdicts. All 68 items: +0.10 [-0.04, 0.24], p 0.31. Urdu: +0.26 [0.05, 0.49], 17 items higher, 5 lower, p 0.017. English: -0.08 [-0.24, 0.06], p 0.27. Urdu summarization: +0.75 [0.36, 1.11], p 0.012. These are 12 cells and the p values are not adjusted for that. Read as: CPT helps Urdu (most clearly Urdu summarization), and the evidence of an English cost is not significant.
- **Hallucination without translation** is in `q2.json` too: base 0.29, Instruct 0.53, cpt-sft 0.66, sft-direct 0.60. Even without translation, the SFT models are flagged more often than base. A likely reason: base's Urdu replies are often in the wrong language or empty, so they make no claims to flag. The human check of the judge decides whether this rate goes in the report.

## The human check of the judge: eval/human_check.py (2026-12-06)

- **Sample.** 48 of the 288 pointwise judgments: 2 per model x task x language (4 x 3 x 2 cells), drawn with seed 0 from the judgments that have a verdict, in a shuffled order. Stratifying keeps every model, task and language in the sample, so agreement can be given per language: the judge's Urdu is the doubt (decisions, Step 9). 48 items at 1-2 minutes each is about an hour of rating.
- **Blind, same rubric.** `results/human_check/form.html` is a local page with no network access. It shows each item as the judge saw it (task, reference, reply) with the judge's rubric, and hides the model and the judge's scores. Those are in `sample.jsonl`, the key, which the rater does not open before rating. Ratings are saved in the browser as the rater goes, and downloaded as `ratings.json`, which is tied to the sample by its sha256.
- **Agreement** (`eval/human_check.py score` -> `results/judge_agreement.json`), overall, per language, per task and without translation. For the scores: the judge's mean minus the human's (above 0 means the judge is more lenient), mean absolute difference, exact and within-1 agreement, quadratic-weighted Cohen's kappa, and Spearman's rho. For the hallucination flag: agreement, Cohen's kappa and the 2 x 2 table. Each model's mean judge score is given next to its mean human score, to show whether the ranking holds.
- **Correction to "Kaggle session5" above.** That entry called the translation hallucination flag "unreliable". The judge's rationales on Instruct's English translations show the flag is often right: the 0.5B models' "translations" are frequently about something else entirely ("a daughter and being in charge", "fruit and nuts" for a text about neither). The human check decides; until then, the report gives the rate both with and without translation.

## Step 11: the Hub repos (2026-12-06)

- **Three public repos, as plan.md lists them** (the brief: "hosted LoRA adapters or merged checkpoints"; the plan: the CPT and SFT adapters and a merged final model, with model cards). The user asked to follow the project documents exactly, so sft-direct (the Q2 ablation) is not uploaded.
  - `<user>/qwen2.5-0.5b-urdu-en-chat`: cpt-sft merged, bf16 (988 MB). It loads with transformers alone, and the demo uses it.
  - `<user>/qwen2.5-0.5b-urdu-cpt-lora`: the cpt-u75 adapter on Qwen/Qwen2.5-0.5B at the pinned revision.
  - `<user>/qwen2.5-0.5b-urdu-en-sft-lora`: the cpt-sft adapter and `token_rows.safetensors`, on the CPT model (base + CPT adapter merged, in bf16).
- **Public, research use only** (decided earlier, "The corpus never enters git"): `license: other`, `research-use-only`. The card lists every training source and its licence. No corpus text is uploaded.
- **Adapter configs point at the Hub.** Training saved Kaggle paths as their base. Staging sets the CPT adapter's base to `Qwen/Qwen2.5-0.5B` at the pinned revision, and the SFT adapter's to the CPT adapter repo; the SFT card shows how to build the CPT model.
- **Cards are generated** by `hub/upload.py stage` from `results/` (q1, q2, cpt_data, sft_data, english_replay) and the runs' configs (rule 4). Once `results/judge_agreement.json` exists, staging adds the human check, and a new push updates the cards.
- **Checked before upload** (`hub/upload.py check`, `results/hub_check.json`): base + CPT adapter + SFT adapter + token rows, rebuilt on the laptop as the SFT card's code does, equals the merged model bit for bit (290 of 290 tensors). The merged model's replies to an English and an Urdu probe both stop at `<|im_end|>`. The Urdu reply ("the capital of Pakistan is Balochistan") is wrong, as the factual errors in the evaluation lead one to expect.
- **Weights download:** `kaggle_runs/push.py weights <job> --runs ...` fetches only `runs/<run>/final|merged/` from a job's output into `runs/` (not in git): 17 min for cpt-sft from session5.
- **Uploaded 2026-12-06** (13:12-14:27 local; the laptop's upload ran at about 0.46 MB/s), public: [noorfatima4428/qwen2.5-0.5b-urdu-en-chat](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-chat), [noorfatima4428/qwen2.5-0.5b-urdu-cpt-lora](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-cpt-lora), [noorfatima4428/qwen2.5-0.5b-urdu-en-sft-lora](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-sft-lora). Every staged file's sha256 matches the Hub's copy (18 of 18). A card-only update later (after the human check) uploads only the changed README.md files.

## Step 12: the demo (2026-12-06)

- **`demo/app.py`**, a Gradio 6 `ChatInterface` with the Hub model `noorfatima4428/qwen2.5-0.5b-urdu-en-chat`, on CPU. It loads fp32 (the stored weights are bf16, but bf16 matmuls are slow or missing on many CPUs), streams replies, and keeps the conversation history, dropping the oldest exchanges beyond 1,536 prompt tokens (the model trained on conversations of up to 1,024 tokens).
- **Defaults are the evaluation's settings**: greedy decoding, repetition penalty 1.1, the default system prompt. So the demo shows the model that was measured. A settings panel changes the system prompt, the reply length, temperature and repetition penalty.
- **Bidirectional text.** Each paragraph of a message, an example or the input box takes its own direction (`unicode-bidi: plaintext`), so Urdu reads right to left and English left to right in the same chat. Urdu uses a Nastaliq font where one is installed. Checked in headless Chrome screenshots.
- **Examples** (`demo/examples.json`, written with `\u` escapes): 4 Urdu and 3 English prompts, none from the eval set. They are not chosen to flatter the model.
- **Checked on the laptop** (M2, CPU, model downloaded from the Hub): replies take 1-12 s and every one stopped on its own. English answers and Urdu-to-English translation are good. Urdu answers are fluent but often wrong ("Who was Allama Iqbal?": "a Mughal emperor named Uthman ibn Affan") or repetitive (five identical exam tips). This matches the evaluation, and it belongs in the report's failure cases.
- **No hosted demo: the demo runs on the laptop.** The user chose a free Hugging Face Space, but pushing one failed with HTTP 402: in 2026 Hugging Face requires a PRO subscription to host Gradio or Docker Spaces, even on free CPU (only static Spaces are free). Nothing was created. The alternatives were a Gradio share link (free; it works only while the laptop runs the demo), HF PRO (paid), or a static Space running the model in the visitor's browser (transformers.js, ONNX; quantized, so not the evaluated model). The user chose to keep the demo on the laptop and show it live. `app.py` reads its host and port from `GRADIO_SERVER_NAME`/`GRADIO_SERVER_PORT` when they are set, so it can still be hosted later without changes.

## The human check of the judge is dropped (2026-12-06)

- **Dropped by the user.** The brief does not ask for it: it asks for perplexity and LLM-as-a-judge scores, and for Q1 and Q2 answered with quantitative evidence. The check was our own safeguard (decisions, Step 9). `eval/human_check.py`, its tests and `results/human_check/` (never rated) are removed. The design is in the entry "The human check of the judge" above, in case it is wanted later.
- **What this means for the report and the cards.** The judge's scores are reported as unverified. A 4-bit 12B judge reads Urdu less reliably than English, and the report says so. Q2 does not rest on the judge alone: Urdu perplexity (5.77 vs 8.37) and chrF++ on Urdu summarization (30.6 vs 26.4) point the same way as the judge's +0.26 on Urdu. The hallucination rates are reported as the judge's flag, with and without translation, and the failure cases show examples instead of resting on the rate.
- **The cards were updated** on the Hub: they no longer say a human check is in progress, and state the limitation.
- **The brief's "three dimensions".** The handout lists only two (perplexity, the judge); the user's copy says the same. The report presents language consistency (answering in the prompt's language, Stage 3's goal) and English retention (English perplexity before and after training) as the third.

## Step 13: the report (2026-12-06)

- **Generated, not written by hand** (rule 4). `report/build.py` reads `results/` (a1_audit, english_replay, cpt_data, sft_data, eval_prompts, q1, q2, auto_metrics, judge_scores, generations) and fills `report/template.html`, which holds the prose with `$name` placeholders. `string.Template.substitute` fails on any missing value, so no number can be left as typed text. One count no results file held (which script each reply to an Urdu prompt is written in) is computed from the generations and written to `results/report_extras.json` first.
- **HTML printed to PDF by headless Chrome** (A4), because no LaTeX, pandoc or typst is installed and Chrome renders the Urdu examples in Nastaliq. The Chrome profile is a temporary folder, so nothing is left in the repo. 5 pages, within the brief's 4-6.
- **Contents follow the brief's report list**: dataset statistics (Tables 1-2, the A1 audit), hyperparameters (Table 3), loss curves (Figures 1 and 3), quantitative results (Tables 4-7, Figure 2), qualitative examples, and failure cases for hallucination, code-switching and wrong script, repetition, and forgetting. The "three dimensions": perplexity, the judge, and language consistency with English retention (see "The human check of the judge is dropped").
- **Figures** (dataviz palette, checked with its validator earlier): CPT mixes in one blue ramp, ordered by Urdu share; the four models in fixed categorical hues (cpt-sft #257de0, sft-direct #f47230, Instruct #00b894, base #f2a600); judge scores as dots with 95% bootstrap intervals on the 1-5 scale, not bars. Validation curves start at step 0, which is the base model, so no base line from the *test* set is drawn on them (the two sets differ: Urdu 13.56 val vs 13.20 test).
- **Claims checked against the data.** Figure 1: English validation PPL with 100% Urdu rises for about 300 steps and then levels off (24.06 at 350, 24.11 at 457); Urdu PPL has nearly flattened by the end. Figure 3: the two English validation curves end at the same value (1.391), and Urdu is lower with CPT at every evaluation. The hallucination rates in §5 cover the QA and summary prompts of both languages (q2.json has no per-language split), and the text says so. All 6 of Instruct's English replies to Urdu prompts are translation requests.
- **Example replies are quoted from `results/generations/`** by prompt id and cut at about 170 characters. The English glosses are our translations; the summary example was checked against the article (the CPT model's "no injuries reported" is the article's own sentence about Arkansas).
- **Authors**: `AUTHORS` in build.py has only the user's name until the group members are added.

