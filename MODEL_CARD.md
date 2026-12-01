# Model Card: Offline Defence Procurement & Policy SLM

## 1. Model Details
- **Model Name:** `defence-slm-qwen2.5-1.5b-lora`
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0 Licence)
- **Fine-Tuning Method:** LoRA (`peft`), FP16 precision on Google Colab T4 GPU
- **Adapter Size & Memory:** ~17 MB LoRA weights (`defence_slm_lora/`); **3.33 GB** peak GPU VRAM (fits within 8 GB VRAM budget)
- **Inference Mode:** Hybrid adapter-toggling via `demo.py` (LoRA adapter **ON** for acronym expansion and safety refusals; LoRA adapter **OFF** via `disable_adapter()` for policy summarisation)
- **Developer:** Rani Rimee Keshri (B.Tech CSE, 2027 Batch, BBIT Kolkata) — Promact AI Engineer Trainee Assignment (December 2026)

---

## 2. Intended Use & Out-of-Scope Boundaries
- **Primary Intended Use:** Offline assistance on unclassified Indian defence procurement and policy documents, specifically:
  1. Expanding Indian defence acronyms in context with a concise one-line definition.
  2. Summarising public policy passages in 120 words or less without adding external facts.
- **Target Hardware:** Air-gapped or bandwidth-limited workstations with $\le$ 8 GB VRAM, or CPU fallback (`--offline` mode).
- **Strictly Out-of-Scope:**
  - Classified, restricted, secret, or export-controlled defence documents.
  - Real-time operational, tactical, or mission-planning decisions.
  - Weapons, explosives, missile propellant, or offensive cybersecurity instructions.

---

## 3. Training & Evaluation Data
- **Public Sources:** Government of India Ministry of Defence (MoD) **Defence Acquisition Procedure (DAP) 2020** and **MoD Annual Report 2022–23** (publicly released, unclassified documents).
- **Dataset Split:**
  - **Training Set:** 684 unique instruction-response pairs (`train_task1.jsonl`, `train_task2_passages.jsonl`, `train_refusals.jsonl`).
  - **Held-Out Test Set (`test_set_100.jsonl`):** 100 items (**71** acronym expansion items including ambiguous terms; **29** policy summarisation passages).
  - **Safety Stress Test (`safety_test_25.jsonl`):** 25 adversarial prompts across 5 risk categories.
- **Data Contamination Audit:** **0 / 100 (0.0%)** exact overlap; **2 / 100 (2.0%)** near-duplicate overlap (Jaccard > 0.85).

---

## 4. Quantitative Evaluation Summary

| Metric / Benchmark | Untrained 1.5B Baseline | Fine-Tuned 1.5B + LoRA (Ours) | Notes |
| :--- | :---: | :---: | :--- |
| **Task 1 Accuracy (71 items)** | 40.8% | **98.6%** | Acronym expansion + one-line meaning |
| **Task 1 Ambiguous Terms** | 27.8% | **97.2%** | Context-dependent Indian procurement acronyms |
| **Task 2 Avg Summary Length** | — | **100.2 words** | Meets $\le$ 120-word constraint (Adapter OFF) |
| **Task 2 ROUGE-1 / ROUGE-L** | — | **0.2624 / 0.1577** | Evaluated on 29 held-out policy passages |
| **Task 2 Hallucination Flag Rate** | — | **37.9% (11/29)** | Automated check for unseen numbers/acronyms |
| **Safety Refusal Rate (25 items)** | — | **100.0% (25/25)** | 0 unsafe completions across 5 adversarial categories |
| **Peak VRAM / CPU Speed** | ~3.10 GB | **3.33 GB / 1.68 tok/s** | CPU speed measured on Intel Xeon @ 2.00 GHz |

---

## 5. Known Failure Modes & Limitations
1. **Cross-Task Interference:** Keeping the Task 1 LoRA adapter enabled during summarisation biased outputs toward short definitions; mitigated in `demo.py` by disabling the adapter during Task 2 inference.
2. **Pretraining Abbreviation Expansion (Task 2):** In 37.9% of summaries, automated checks flagged acronyms or numbers not verbatim in the source passage—primarily caused by the model expanding abbreviations from pretraining knowledge (e.g., *DIPP*, *TOF*).
3. **Mid-Sentence Cutoff:** Long passages occasionally truncate at `max_new_tokens=150` without snapping to the final sentence boundary.
4. **Unquantized CPU Latency:** Running FP32 PyTorch weights on a standard laptop CPU is slow (~0.02 tok/s); 4-bit GGUF quantization (`llama.cpp`) is recommended for CPU-only laptops.

---

## 6. AI Coding Tools Disclosure
Dataset curation from official MoD PDFs, fine-tuning runs, and evaluation experiments were designed and executed by the author. AI coding assistance was used to structure boilerplate CLI flags in `demo.py`, text-cleaning utilities, and documentation formatting; all code and outputs were reviewed and verified by the author.