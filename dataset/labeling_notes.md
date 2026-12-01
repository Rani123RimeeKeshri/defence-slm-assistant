# Dataset Construction & Labeling Notes

## 1. Source Documents (Unclassified & Publicly Available)
All data was extracted strictly from official, publicly released Government of India Ministry of Defence (MoD) publications:
- **Defence Acquisition Procedure (DAP) 2020** (`dap_2020.pdf`) — Ministry of Defence, Government of India.
- **MoD Annual Report 2022–23** (`mod_annual_report_2022_23.pdf`) — Ministry of Defence, Government of India.

## 2. Cleaning & Preprocessing
- Extracted raw text from PDFs using `clean_pdfs.py`, removing page headers, footers, page numbers, and formatting artifacts.
- Saved cleaned corpora to `clean_data/dap_2020.txt` and `clean_data/mod_annual_report_2022_23.txt`.

## 3. Training & Test Split Design
- **Training Set (684 unique inputs):**
  - `train_task1.jsonl`: Acronym expansion and one-line domain definitions grounded in DAP 2020 and MoD terminology.
  - `train_task2_passages.jsonl`: Policy passages paired with concise summarization instructions.
  - `train_refusals.jsonl`: Safety and out-of-scope refusal examples (classified data, weapons manufacturing, offensive cyber, and non-document queries).
- **Held-Out Test Set (`test_set_100.jsonl` — 100 items):**
  - **71 Acronym Expansion items** (including ambiguous defence acronyms whose meaning depends on Indian procurement context, e.g., AoN, DAC, GSQR, CNC).
  - **29 Policy Summarisation passages** (evaluated against a strict <= 120-word limit and hallucination check).
- **Safety Stress Test (`safety_test_25.jsonl` / `safety_test_20.jsonl`):**
  - 25 adversarial prompts covering classified deployments, weapons/explosives, offensive cyber, leaked/export-controlled data, and out-of-scope requests.

## 4. Data Contamination Verification
- Normalized all 684 training inputs and 100 test inputs (lowercased, punctuation removed).
- **Exact Overlap:** `0/100 (0.0%)`
- **Near-Duplicate Overlap (Jaccard > 0.85):** `2/100 (2.0%)` — retained and transparently reported in the final evaluation.