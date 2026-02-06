import json
import os

STORE_PATH = "output/ocr_store.json"

def save_ocr_text(pdf_name, pages, ocr_engine=None, save_to_disk=False):
    """
    Store OCR pages and optional engine metadata under pdf_name.

    By default this function does NOT write to disk (save_to_disk=False).
    This keeps the pipeline from producing extra JSON files; use save_to_disk=True
    only for debugging or explicit caching.
    """
    if not save_to_disk:
        # no-op to avoid creating extra output files
        return

    data = {}
    if os.path.exists(STORE_PATH):
        with open(STORE_PATH) as f:
            data = json.load(f)

    entry = {
        "pages": pages
    }
    if ocr_engine:
        entry["ocr_engine"] = ocr_engine

    data[pdf_name] = entry

    with open(STORE_PATH, "w") as f:
        json.dump(data, f, indent=2)

def load_ocr_text(pdf_name):
    if not os.path.exists(STORE_PATH):
        return None

    with open(STORE_PATH) as f:
        data = json.load(f)

    return data.get(pdf_name)
