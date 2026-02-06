import pdfplumber
import pytesseract

def extract_text_from_pdf(pdf_path):
    """
    Returns (pages, ocr_engine).
    - pages: list of strings, one per page (empty string if none)
    - ocr_engine: 'tesseract' if OCR fallback used at least once, otherwise 'pdfplumber'
    """
    pages = []
    ocr_engine = "pdfplumber"
    images = []  # list of bytes (PNG) for each page

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            # capture page image as PNG bytes for vision LLMs
            try:
                pil_img = page.to_image(resolution=300).original
                from io import BytesIO
                buf = BytesIO()
                pil_img.save(buf, format="PNG")
                images.append(buf.getvalue())
            except Exception:
                images.append(None)

            if text:
                pages.append(text)
            else:
                # OCR fallback (only if Tesseract installed)
                try:
                    img = pil_img
                    ocr_text = pytesseract.image_to_string(img)
                    pages.append(ocr_text)
                    ocr_engine = "tesseract"
                except:
                    pages.append("")

    return pages, ocr_engine, images
