"""Validates an uploaded PDF and renders its pages to images (+ text layer, if the PDF has one)."""
import pymupdf
from PIL import Image

from app import config


class BadPDF(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def load_pdf_pages(data: bytes) -> tuple[list[Image.Image], list[str]]:
    if not data:
        raise BadPDF(400, "Empty file.")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise BadPDF(413, f"File is larger than {config.MAX_FILE_MB} MB.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise BadPDF(400, "File is corrupt or not a PDF.")
    if doc.needs_pass:
        raise BadPDF(422, "PDF is password-protected.")
    if doc.page_count == 0:
        raise BadPDF(400, "PDF has no pages (corrupt or not a PDF).")
    if doc.page_count > config.MAX_PAGES:
        raise BadPDF(422, f"PDF has {doc.page_count} pages; the limit is {config.MAX_PAGES}.")

    images, texts = [], []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=config.RENDER_DPI)
            images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
            texts.append(page.get_text())
    except Exception:
        raise BadPDF(400, "PDF pages could not be rendered (corrupt file).")
    return images, texts
