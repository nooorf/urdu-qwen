# Decisions

Each entry: the decision, the evidence or reason, and its status. The newest entries go at the bottom.

## Step 0: starting point

- **Base model: Qwen/Qwen2.5-0.5B.** The brief fixes it. Its tokenizer is kept unchanged. A vocabulary extension would need new embeddings trained from scratch, and the brief does not ask for one. Step 1 measures how well Qwen's tokenizer covers Urdu, which the report needs either way.
- **Urdu CPT text: the Assignment 1 corpus, unchanged.** It has 1,299.86 MB of text in 961,176 documents (train/val/test split 98/1/1 by document). Cleaning, normalization and exact dedup were already done in A1: see [a1_data_card.md](a1_data_card.md). We use `train.txt` for CPT, `val.txt` for CPT validation loss and `test.txt` for the held-out Urdu PPL that the brief asks for. Neither held-out split is ever trained on. A1's `.bin` files are not used, because they hold A1's own BPE token IDs, not Qwen's.
- **The brief's Stage 1 cleaning on top of A1.** Step 1 re-audits the text for HTML, malformed Unicode, noise characters and duplicates, so that we have evidence rather than assume A1 got it right.
- **`normalize.py` is reused from A1.** It is applied to the Urdu side of the SFT data and to the eval prompts, so that SFT and evaluation see the same character forms as CPT, for example Urdu yeh ی rather than Arabic ي.
- **The corpus never enters git.** Makhzan is copyright, research use only, and the instructor approved it on condition that the corpus link stays private to course staff. Any Kaggle dataset made from it is private. Model weights trained on it are published for research use, and the model card says so.
