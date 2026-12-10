"""Grounding: a value is returned only if it can be found in the page's own text.

Page text comes from the PDF text layer when there is one (exact, free), otherwise from RapidOCR
(a small CPU OCR model). This is independent of the VLM, so it catches values the VLM invented.
"""
import re

from dateutil import parser as dateparser
from rapidfuzz import fuzz

from app.schema import Receipt, to_number

FUZZY_THRESHOLD = 85  # tolerates a couple of OCR character errors in names
DATE_RE = r"\d{1,4}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}\s?[A-Za-z]{3,9}\.?,?\s?\d{2,4}"
_ocr = None


def page_lines(image, pdf_text: str = "") -> list[str]:
    if len(pdf_text.strip()) > 20:  # digital PDF: trust its text layer
        return pdf_text.splitlines()
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR

        _ocr = RapidOCR()
    import numpy as np

    result = _ocr(np.array(image.convert("RGB")))
    return list(result.txts or [])


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


class DocText:
    """Searchable view of a page's text: normalised string, every number, every date."""

    def __init__(self, lines: list[str]):
        joined = " ".join(lines)
        self.text = _norm(joined)
        self.numbers = [n for tok in re.findall(r"\d[\d.,]*", joined) if (n := to_number(tok)) is not None]
        self.dates = set()
        for candidate in re.findall(DATE_RE, joined):
            for dayfirst in (True, False):
                try:
                    self.dates.add(dateparser.parse(candidate, dayfirst=dayfirst).date().isoformat())
                except (ValueError, OverflowError):
                    pass

    def has_text(self, value) -> bool:
        v = _norm(value)
        if len(v) <= 3:  # too short for fuzzy matching
            return bool(v) and v in self.text
        return fuzz.partial_ratio(v, self.text) >= FUZZY_THRESHOLD

    def has_number(self, value) -> bool:
        return any(abs(n - abs(value)) < 0.01 for n in self.numbers)

    def has_date(self, iso: str) -> bool:
        return iso in self.dates


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1.0, 0.01 * abs(b))


def sanity_checks(r: dict) -> dict:
    """Arithmetic checks. They flag problems (True/False, None = not checkable); they do not delete values,
    because real receipts add service charges and discounts that break the simple formulas."""
    amounts = [i["amount"] for i in r["line_items"]]
    items_ok = None
    if r["subtotal"] is not None and amounts and None not in amounts:
        items_ok = _close(sum(amounts), r["subtotal"])
    total_ok = None
    if None not in (r["subtotal"], r["tax"], r["total"]):
        total_ok = _close(r["subtotal"] + r["tax"], r["total"])
    return {"line_items_sum_to_subtotal": items_ok, "subtotal_plus_tax_equals_total": total_ok}


def ground(receipt: Receipt, lines: list[str]) -> dict:
    """Keep verified values, null out unverified ones, drop line items whose name is not on the page."""
    doc = DocText(lines)
    verification = {}

    def keep(key, value, found):
        if value is None:
            verification[key] = "not_found"
            return None
        verification[key] = "verified" if found(value) else "unverified"
        return value if verification[key] == "verified" else None

    out = {
        "store_name": keep("store_name", receipt.store_name, doc.has_text),
        "date": keep("date", receipt.date, doc.has_date),
        "line_items": [],
        "subtotal": keep("subtotal", receipt.subtotal, doc.has_number),
        "tax": keep("tax", receipt.tax, doc.has_number),
        "total": keep("total", receipt.total, doc.has_number),
    }
    dropped = 0
    for item in receipt.line_items:
        if not doc.has_text(item.name):
            dropped += 1
            continue
        key = f"line_items[{len(out['line_items'])}]"
        verification[f"{key}.name"] = "verified"
        row = {"name": item.name}
        for field in ("qty", "unit_price", "amount"):
            row[field] = keep(f"{key}.{field}", getattr(item, field), doc.has_number)
        out["line_items"].append(row)

    out["_verification"] = verification
    out["_checks"] = {"unverified_line_items_dropped": dropped, **sanity_checks(out)}
    return out
