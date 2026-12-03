# Semester Group Project (handout, transcribed)

**Building a Bilingual (Urdu–English) Compact Language Model via Continual Pre-Training and Instruction Tuning**

## 1. Background & Motivation

Large Language Models (LLMs) have demonstrated remarkable capabilities in English and other high-resource languages, yet their performance degrades significantly in low- to medium-resource languages like **Urdu**. While massive proprietary models handle Urdu reasonably well, deploying them is expensive and impractical for local or edge applications. Conversely, compact open-weight models (<1B parameters) offer fast inference and low hardware requirements, making them ideal for practical deployment, provided they are effectively adapted to the target language without losing their core reasoning abilities.

## 2. Problem Statement

The objective of this project is to adapt a compact, pre-trained base language model, **Qwen 2.5 (0.5B)**, into a functional **bilingual (Urdu–English) instruction-following assistant**. You will execute a two-stage post-pretraining pipeline:

1. **Continual Pre-Training (CPT):** Expand the model's Urdu linguistic fluency, vocabulary representation, and domain knowledge using custom-collected Urdu text corpus during Assignment 1. You have to ensure that you prepare dataset mix to mitigate catastrophic forgetting of English.
2. **Supervised Fine-Tuning (SFT):** Align the adapted base model to follow user instructions and answer queries naturally in both Urdu and English.

## 3. Project Scope & Technical Requirements

- **Stage 1: Data Curation & Preprocessing**
  - **CPT Corpus:** Clean, deduplicate, and normalize the collected Urdu raw text corpus from Assignment 1 (removing HTML tags, noisy characters, and malformed Unicode). Include a **20–30% English replay buffer** (e.g., a subset of FineWeb or Wikipedia) to prevent catastrophic forgetting.
  - **SFT Dataset:** Curate a high-quality bilingual instruction-response dataset combining open-source Urdu instructions (with English instruction data.
- **Stage 2: Continual Pre-Training (CPT)**
  - Train Qwen/Qwen2.5-0.5B (base model) on the mixed Urdu–English corpus using next-token prediction.
  - Apply parameter-efficient fine-tuning (**LoRA / QLoRA**) or full fine-tuning (depending on compute availability) and monitor training/validation loss curves.
- **Stage 3: Supervised Fine-Tuning (SFT)**
  - Fine-tune the CPT checkpoint using a standardized chat template (e.g., ChatML) so the model learns turn-taking, instruction following, and language consistency (responding in Urdu when prompted in Urdu, and English when prompted in English).
- **Stage 4: Evaluation & Ablation Analysis**
  - Benchmark your final model against the untouched base model (Qwen2.5-0.5B) and the official instruction-tuned baseline (Qwen2.5-0.5B-Instruct) across three dimensions:
    1. **Perplexity** (PPL) on a held-out Urdu validation set before and after CPT.
    2. **LLM-as-a-Judge** scoring on a curated set of 50+ bilingual prompts (covering QA, summarization, and translation).

### Required Experimental Investigation

Students must investigate and answer the following questions using controlled experiments and quantitative evidence. Clearly state experimental settings, compare alternatives, and justify the chosen configuration.

1. Does increasing the proportion of Urdu training data improve Urdu fluency at the expense of English performance?
2. Does CPT followed by SFT outperform direct SFT of the original base model on bilingual instruction-following tasks?

## 4. Expected Deliverables

1. **Code Repository:** Clean, reproducible scripts/notebooks for data preprocessing, CPT, SFT, and evaluation (using standard libraries such as Hugging Face transformers, peft, and trl).
2. **Model Weights:** Hosted LoRA adapters or merged checkpoints on Hugging Face Hub.
3. **Technical Report (4–6 pages):** Detailing dataset statistics, hyperparameter choices, loss curves, quantitative/qualitative evaluation results, and failure-case analysis (e.g., hallucinations, code-switching issues, or forgetting).
4. **Live Demo:** A simple Gradio or Streamlit interface demonstrating bilingual chat capabilities.
