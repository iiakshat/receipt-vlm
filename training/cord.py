"""Converts CORD v2 labels into our output schema (the training target and the evaluation ground truth)."""
import json

from app.schema import to_number


def _text(v):
    if isinstance(v, list):
        v = " ".join(str(x) for x in v)
    return v.strip() if isinstance(v, str) and v.strip() else None


def _first(v):  # a few CORD groups are lists instead of single values
    return v[0] if isinstance(v, list) and v else v


def cord_to_target(ground_truth: str) -> dict:
    gt = json.loads(ground_truth)["gt_parse"]
    menu = gt.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    items = []
    for m in menu:
        name = _text(m.get("nm"))
        if name:
            items.append({
                "name": name,
                "qty": to_number(_first(m.get("cnt"))),
                "unit_price": to_number(_first(m.get("unitprice"))),
                "amount": to_number(_first(m.get("price"))),
            })
    sub = _first(gt.get("sub_total")) or {}
    total = _first(gt.get("total")) or {}
    return {
        # Public CORD v2 does not label store name or date (removed for privacy) -> always null here.
        "store_name": None,
        "date": None,
        "line_items": items,
        "subtotal": to_number(_first(sub.get("subtotal_price"))),
        "tax": to_number(_first(sub.get("tax_price"))),
        "total": to_number(_first(total.get("total_price"))),
    }


def document_words(ground_truth: str) -> list[str]:
    """Human-labelled text of the receipt. Independent of our OCR, so it is a fair reference
    for measuring hallucination ('is this value actually printed on the receipt?')."""
    gt = json.loads(ground_truth)
    return [w["text"] for line in gt.get("valid_line", []) for w in line.get("words", [])]
