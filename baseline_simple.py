import os
import re
import json
from collections import Counter

os.makedirs("results", exist_ok=True)

# 1. Rule-based Dictionary (built from DAP 2020 abbreviations)
ACRONYM_DICT = {
    "QR": "Qualitative Requirements",
    "L1": "Lowest Bidder",
    "RFI": "Request for Information",
    "RFP": "Request for Proposal",
    "ToT": "Transfer of Technology",
    "AoN": "Acceptance of Necessity",
    "IC": "Indigenous Content",
    "OEM": "Original Equipment Manufacturer",
    "PBG": "Performance Bank Guarantee",
    "CNC": "Contract Negotiation Committee",
    "SOC": "Statement of Case",
    "ATC": "Acceptance Test Criteria",
    "DP": "Delivery Period",
    "LD": "Liquidated Damages",
    "MT": "Maintainability",
    "GSQR": "General Staff Qualitative Requirements",
    "IDDM": "Indigenously Designed, Developed and Manufactured",
    "DAC": "Defence Acquisition Council",
    "DPB": "Defence Procurement Board",
    "DAP": "Defence Acquisition Procedure",
    "DRDO": "Defence Research and Development Organisation",
    "DPSU": "Defence Public Sector Undertaking",
    "TEC": "Technical Evaluation Committee",
    "FET": "Field Evaluation Trials",
    "NCNC": "No Cost No Commitment",
    "SHQ": "Service Headquarters",
    "MoD": "Ministry of Defence",
    "OFB": "Ordnance Factory Board",
    "IGA": "Inter-Governmental Agreement",
    "DGAQA": "Directorate General of Aeronautical Quality Assurance",
}

def extractive_summary(text, max_words=120):
    """Simple frequency-based extractive summariser (no ML model)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip().split()) >= 6]
    if not sentences:
        return " ".join(text.split()[:max_words])

    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    freq = Counter(words)

    scored = []
    for idx, sent in enumerate(sentences):
        s_words = re.findall(r"[a-zA-Z]{4,}", sent.lower())
        score = sum(freq[w] for w in s_words) / (len(s_words) + 1)
        scored.append((score, idx, sent))

    # Pick highest-scoring sentences in original order within 120 words
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = []
    word_count = 0
    for score, idx, sent in scored:
        w = len(sent.split())
        if word_count + w <= max_words:
            selected.append((idx, sent))
            word_count += w

    selected.sort(key=lambda x: x[0])
    return " ".join(s for _, s in selected)

# Load 100-item test set
with open("dataset/test_set_100.jsonl", "r", encoding="utf-8") as f:
    test_items = [json.loads(line) for line in f]

task1_total = 0
task1_correct = 0
ambig_total = 0
ambig_correct = 0
task2_outputs = []

for item in test_items:
    if item["task"] == "acronym":
        task1_total += 1
        acr = item["acronym"]
        expected_expansion = item["output"].split(":")[0].strip().lower()
        pred_expansion = ACRONYM_DICT.get(acr, "").strip().lower()

        is_match = (pred_expansion == expected_expansion)
        if is_match:
            task1_correct += 1
        if item["is_ambiguous"]:
            ambig_total += 1
            if is_match:
                ambig_correct += 1

    elif item["task"] == "summarise":
        summary = extractive_summary(item["input"], max_words=120)
        task2_outputs.append({
            "input": item["input"],
            "predicted_summary": summary,
            "word_count": len(summary.split())
        })

with open("results/baseline_simple_task2.jsonl", "w", encoding="utf-8") as f:
    for row in task2_outputs:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("=== BASELINE 1: SIMPLE (NO-MODEL) RESULTS ===")
print(f"Task 1 Overall Exact-Match Accuracy:   {task1_correct}/{task1_total} ({100*task1_correct/task1_total:.1f}%)")
print(f"Task 1 Ambiguous Exact-Match Accuracy: {ambig_correct}/{ambig_total} ({100*ambig_correct/ambig_total:.1f}%)")
print(f"Task 2 Summaries Generated:            {len(task2_outputs)} (Avg words: {sum(x['word_count'] for x in task2_outputs)/len(task2_outputs):.1f})")
print("Task 2 Hallucination Rate:             0.0% (strictly extractive from source)")
print("Saved Task 2 outputs to results/baseline_simple_task2.jsonl")