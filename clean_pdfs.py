import pymupdf
import re
import os
import csv

RAW_DIR = "raw_data"
OUT_DIR = "clean_data"
os.makedirs(OUT_DIR, exist_ok=True)

def clean_page_text(text):
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        # Remove blank lines and standalone page numbers (e.g., "12", "- 45 -", "Page 12")
        if not line:
            continue
        if re.fullmatch(r"[-–—\s]*\d+[-–—\s]*", line):
            continue
        if re.fullmatch(r"Page\s*\d+(\s*of\s*\d+)?", line, re.IGNORECASE):
            continue
        # Remove common repeated headers and footers
        if re.search(r"^(DEFENCE ACQUISITION PROCEDURE|MINISTRY OF DEFENCE|ANNUAL REPORT\s*2022-23)$", line, re.IGNORECASE):
            continue
        cleaned_lines.append(line)

    text = " ".join(cleaned_lines)
    # Rejoin broken hyphenated words (e.g., "pro- curement" -> "procurement")
    text = re.sub(r"-\s+", "", text)
    # Normalize extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_and_clean(pdf_filename, out_filename):
    pdf_path = os.path.join(RAW_DIR, pdf_filename)
    doc = pymupdf.open(pdf_path)
    all_pages = []

    for i, page in enumerate(doc):
        # Crop top 8% and bottom 8% to remove headers, footers, and page numbers
        rect = page.rect
        clip = pymupdf.Rect(0, rect.height * 0.08, rect.width, rect.height * 0.92)
        raw_text = page.get_text("text", clip=clip)
        cleaned = clean_page_text(raw_text)
        if len(cleaned) > 50:  # Skip nearly empty pages
            all_pages.append(cleaned)

    full_text = "\n\n".join(all_pages)
    out_path = os.path.join(OUT_DIR, out_filename)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Done: {out_filename} | Pages kept: {len(all_pages)} | Size: {size_mb:.2f} MB")

# Process both PDFs
extract_and_clean("dap_2020.pdf", "dap_2020.txt")
extract_and_clean("mod_annual_report_2022_23.pdf", "mod_annual_report_2022_23.txt")

# Automatically generate data_sources.csv for the report appendix
with open("data_sources.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["source_name", "filename", "download_date", "license"])
    writer.writerow(["Defence Acquisition Procedure (DAP) 2020", "dap_2020.pdf", "2026-11-28", "Openly published Govt of India document (ddpmod.gov.in)"])
    writer.writerow(["MoD Annual Report 2022-23", "mod_annual_report_2022_23.pdf", "2026-11-28", "Openly published Govt of India document (mod.gov.in)"])

print("data_sources.csv has been created!")