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
- **Caveat.** Qwen2.5 was pre-trained on web text that probably overlaps Common Crawl, so English perplexity on FineWeb is not a clean held-out measure for the base model. It is used only to compare models, which all share that bias: the forgetting question asks how English PPL changes, not its absolute value.
