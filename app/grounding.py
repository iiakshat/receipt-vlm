import re

import numpy as np
from dateutil import parser as dateparser
from rapidfuzz import fuzz

from app.schema import to_number

FUZZY_THRESHOLD = 85
DATE_RE = r"\d{1,4}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}\s?[A-Za-z]{3,9}\.?,?\s?\d{2,4}"
_ocr = None


def page_lines(image, pdf_text=""):
    if len(pdf_text.strip()) > 20:
        return pdf_text.splitlines()
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR
        _ocr = RapidOCR()
    return list(_ocr(np.array(image.convert("RGB"))).txts or [])


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


class DocText:
    def __init__(self, lines):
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

    def has_text(self, value):
        v = _norm(value)
        if len(v) <= 3:
            return bool(v) and v in self.text
        return fuzz.partial_ratio(v, self.text) >= FUZZY_THRESHOLD

    def has_number(self, value):
        return any(abs(n - abs(value)) < 0.01 for n in self.numbers)

    def has_date(self, iso):
        return iso in self.dates


def _close(a, b):
    return abs(a - b) <= max(1.0, 0.01 * abs(b))


def sanity_checks(r):
    amounts = [i["amount"] for i in r["line_items"]]
    items_ok = total_ok = None
    if r["subtotal"] is not None and amounts and None not in amounts:
        items_ok = _close(sum(amounts), r["subtotal"])
    if None not in (r["subtotal"], r["tax"], r["total"]):
        total_ok = _close(r["subtotal"] + r["tax"], r["total"])
    return {"line_items_sum_to_subtotal": items_ok, "subtotal_plus_tax_equals_total": total_ok}


def ground(receipt, lines):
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
