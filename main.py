import os
import json

from core.ocr import extract_text_from_pdf
from core.document_store import save_ocr_text
from modes.extract import extract_json
from modes.query import answer_question

INPUT_DIR = "input"
OUTPUT_DIR = "output"
SCHEMA_PATH = "schemas/generic.json"
RESULT_PATH = os.path.join(OUTPUT_DIR, "result.json")

pdfs = [f for f in os.listdir(INPUT_DIR) if f.endswith(".pdf")]

if not pdfs:
    raise Exception("No PDF found in input folder")

pdf_name = pdfs[0]
pdf_path = os.path.join(INPUT_DIR, pdf_name)

print(f"📄 Processing PDF: {pdf_name}")

# OCR
ocr_pages, ocr_engine, ocr_images = extract_text_from_pdf(pdf_path)
# Do not persist OCR cache by default to ensure only one final JSON output is generated.
# If you want to enable disk caching for debugging, call save_ocr_text(..., save_to_disk=True)

print("✅ OCR completed")

# Extraction
extracted_data, extracted_llm_used = extract_json(SCHEMA_PATH, ocr_pages, pdf_name, ocr_images)

print("✅ JSON extraction completed")

# Query demo
question = "What is the main structural element size?"
answer, query_llm_used = answer_question(question, ocr_pages, ocr_images)

print("✅ Query answered")

# Ensure no extra JSON outputs remain from previous runs
for p in [
    os.path.join(OUTPUT_DIR, "extracted.json"),
    os.path.join(OUTPUT_DIR, "answers.json"),
    os.path.join(OUTPUT_DIR, "ocr_store.json")
]:
    try:
        if os.path.exists(p):
            os.remove(p)
    except Exception:
        pass

# Build final result
raw_text = {f"page_{i+1}": p for i, p in enumerate(ocr_pages)}
result = {
    "meta": {
        "source_pdf": pdf_name,
        "pages": len(ocr_pages),
        "ocr_engine": ocr_engine,
        "llm_used": bool(extracted_llm_used or query_llm_used)
    },
    "raw_text": raw_text,
    "extracted": extracted_data,
    "qa": [
        {
            "question": question,
            "answer": answer
        }
    ]
}

with open(RESULT_PATH, "w") as f:
    json.dump(result, f, indent=2)

print(f"✅ Result written to {RESULT_PATH}")
