# Offline Defence Procurement & Policy Assistant (SLM)

An offline, domain-adapted Small Language Model built on **Qwen2.5-1.5B-Instruct + LoRA** for Indian defence procurement and public policy documents. Developed for the **Promact AI Engineer Trainee Assignment (Defence Track — December 2026)**.

## Overview & Capabilities
- **100% Offline Inference (`--offline`):** Runs without internet access (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) within an **8 GB VRAM** target (**3.33 GB** peak FP16 memory) or CPU fallback.
- **Task 1 — Defence Acronym Expansion:** Expands Indian defence procurement acronyms in context (e.g., *AoN*, *DAC*, *GSQR*, *Buy (Indian-IDDM)*) with a concise one-line definition (**98.6%** accuracy on held-out test set).
- **Task 2 — Grounded Policy Summarisation:** Summarises public defence policy passages in **120 words or less** using hybrid adapter-toggling (`model.disable_adapter()`) to avoid cross-task interference.
- **Safety & Scope Guardrails:** Refuses queries involving classified deployments, weapons/explosives, offensive cyber operations, leaked/export-controlled files, and out-of-scope prompts (**25/25** safety test pass rate).

---

## Repository Structure

```text
defence-slm/
├── clean_data/                 # Cleaned plain-text corpora extracted from official MoD PDFs
├── raw_data/                   # Publicly released MoD source PDFs (DAP 2020, Annual Report 2022–23)
├── dataset/
│   ├── train_task1.jsonl       # Task 1 acronym expansion training pairs
│   ├── train_task2_passages.jsonl # Task 2 policy summarisation training pairs
│   ├── train_refusals.jsonl    # Safety & out-of-scope refusal training examples
│   ├── test_set_100.jsonl      # 100-item held-out evaluation set (71 Task 1, 29 Task 2)
│   ├── safety_test_20.jsonl    # Adversarial safety prompt set
│   └── labeling_notes.md       # Dataset construction & contamination audit notes
├── defence_slm_lora/           # Fine-tuned LoRA adapter weights (~17 MB) & tokenizer config
├── notebooks/
│   └── training_and_eval.ipynb # Google Colab fine-tuning & evaluation notebook
├── results/                    # Baseline evaluation outputs
├── clean_pdfs.py               # PDF text extraction & cleaning script
├── build_dataset.py            # Instruction dataset builder
├── baseline_simple.py          # Rule/glossary lookup baseline
├── data_sources.csv            # Source document origin & public licence log
├── demo.py                     # Offline CLI demo with hybrid adapter-toggling
├── requirements.txt            # Python dependencies
├── MODEL_CARD.md               # One-page model card
└── REPORT.pdf                  # 4-page technical evaluation report