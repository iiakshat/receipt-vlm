"""CPU-only tests: parsing, grounding, metrics, PDF validation and the one-job-at-a-time policy.
The VLM itself is replaced by a fake, so these run anywhere:  python -m pytest -q
"""
import asyncio
import json
import time

import pymupdf
import httpx
import pytest

from app import main
from app.extractor import parse_output
from app.grounding import DocText, ground
from app.pdf_utils import BadPDF, load_pdf_pages
from app.schema import Receipt, to_iso_date, to_number
from app.service import merge_pages
from training.cord import cord_to_target, document_words
from training.evaluate import field_scores, hallucination_rate


@pytest.mark.parametrize("raw, expected", [
    ("25.000", 25000), ("1,346,000", 1346000), ("12,50", 12.5), ("1,234.50", 1234.5),
    ("2x", 2), ("x 3", 3), ("Rp 15.500", 15500), ("-45", -45), ("abc", None), (None, None), (7, 7),
])
def test_to_number(raw, expected):
    assert to_number(raw) == expected


def test_to_iso_date():
    assert to_iso_date("2019-03-25") == "2019-03-25"
    assert to_iso_date("25/03/2019") == "2019-03-25"
    assert to_iso_date("2019-13-45") is None
    assert to_iso_date("no date here") is None


def test_parse_output_handles_fences_and_garbage():
    r = parse_output('```json\n{"store_name": "Kopi", "total": "25,000", "line_items": [{"name": "Latte", "qty": 1}, {"qty": 2}]}\n```')
    assert r.total == 25000 and r.store_name == "Kopi"
    assert [i.name for i in r.line_items] == ["Latte"]  # nameless item dropped, rest kept
    assert parse_output("Sorry, I cannot read this.") is None
    assert parse_output('{"total": ') is None


CORD_GT = json.dumps({
    "gt_parse": {
        "menu": [{"nm": "Nasi Goreng", "cnt": "2 x", "unitprice": "25,000", "price": "50,000"},
                 {"nm": ["Es", "Teh"], "cnt": "1", "price": "8,000"}],
        "sub_total": {"subtotal_price": "58,000", "tax_price": "5,800"},
        "total": {"total_price": "63,800"},
    },
    "valid_line": [{"words": [{"text": t}]} for t in
                   ["Nasi", "Goreng", "2", "x", "25,000", "50,000", "Es", "Teh", "1", "8,000",
                    "Subtotal", "58,000", "Tax", "5,800", "Total", "63,800"]],
})


def test_cord_to_target():
    t = cord_to_target(CORD_GT)
    assert t["line_items"][0] == {"name": "Nasi Goreng", "qty": 2, "unit_price": 25000, "amount": 50000}
    assert t["line_items"][1]["name"] == "Es Teh"
    assert (t["subtotal"], t["tax"], t["total"]) == (58000, 5800, 63800)
    assert t["store_name"] is None and t["date"] is None
    menu_as_dict = json.dumps({"gt_parse": {"menu": {"nm": "Kopi", "price": "9.000"}}})
    assert cord_to_target(menu_as_dict)["line_items"][0]["amount"] == 9000


def test_ground_keeps_found_values_and_nulls_invented_ones():
    lines = ["WARUNG BU SRI", "Tgl 25/03/2019", "Nasi Goreng 2 x 25.000 50.000", "Es Teh 1 8.000",
             "Subtotal 58.000", "Tax 5.800", "Total 63.800"]
    pred = Receipt(store_name="Warung Bu Sri", date="2019-03-25", subtotal=58000, tax=5800,
                   total=99999,  # invented
                   line_items=[{"name": "Nasi Goreng", "qty": 2, "unit_price": 25000, "amount": 50000},
                               {"name": "Es Teh", "qty": 1, "amount": 8000},
                               {"name": "Chicken Burger", "amount": 30000}])  # invented
    out = ground(pred, lines)
    v = out["_verification"]
    assert out["store_name"] == "Warung Bu Sri" and v["store_name"] == "verified"
    assert out["date"] == "2019-03-25" and v["date"] == "verified"
    assert out["total"] is None and v["total"] == "unverified"
    assert [i["name"] for i in out["line_items"]] == ["Nasi Goreng", "Es Teh"]
    assert v["line_items[1].unit_price"] == "not_found"
    assert out["_checks"]["unverified_line_items_dropped"] == 1
    assert out["_checks"]["line_items_sum_to_subtotal"] is True
    assert out["_checks"]["subtotal_plus_tax_equals_total"] is None  # total was nulled, cannot check


def test_doctext_fuzzy_name_tolerates_ocr_noise():
    doc = DocText(["NAS1 GORENG SPECIAL 25.000"])
    assert doc.has_text("Nasi Goreng Special")
    assert not doc.has_text("Chicken Burger")


def test_merge_pages():
    p1 = Receipt(store_name="A", line_items=[{"name": "x", "amount": 1}])
    p2 = Receipt(store_name="B", line_items=[{"name": "y", "amount": 2}], total=3)
    m = merge_pages([p1, p2])
    assert m.store_name == "A" and m.total == 3 and [i.name for i in m.line_items] == ["x", "y"]


def test_metrics_and_hallucination():
    gt = cord_to_target(CORD_GT)
    words = document_words(CORD_GT)
    perfect = {"gt": gt, "pred": gt, "grounded": gt, "doc_words": words}
    wrong = {"gt": gt, "doc_words": words, "pred": dict(gt, total=99999), "grounded": dict(gt, total=None)}
    s = field_scores([perfect], "pred")
    assert s["ALL (micro)"]["f1"] == 1.0 and s["ALL (micro)"]["exact_match"] == 1.0
    assert field_scores([wrong], "pred")["total"]["precision"] == 0.0
    assert hallucination_rate([wrong], "pred") > 0
    assert hallucination_rate([wrong], "grounded") == 0


def _pdf_bytes(pages=1, password=None):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), "Total 10.000")
    kwargs = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password, "owner_pw": password} if password else {}
    return doc.tobytes(**kwargs)


def test_pdf_validation():
    images, texts = load_pdf_pages(_pdf_bytes(2))
    assert len(images) == 2 and "Total" in texts[0]
    for data, status in [(b"", 400), (b"not a pdf", 400), (_pdf_bytes(6), 422),
                         (_pdf_bytes(1, password="pw"), 422), (b"%PDF" + b"0" * (11 * 1024 * 1024), 413)]:
        with pytest.raises(BadPDF) as e:
            load_pdf_pages(data)
        assert e.value.status == status


def test_five_parallel_requests_one_job_at_a_time(monkeypatch):
    running, max_running = 0, 0

    def fake_extract(model, processor, images, texts, deadline):
        nonlocal running, max_running
        running += 1
        max_running = max(max_running, running)
        time.sleep(0.3)  # pretend to use the GPU
        running -= 1
        return {"line_items": [], "_verification": {}, "_checks": {}}

    monkeypatch.setattr(main, "extract_pdf", fake_extract)
    main.ml.update(model=None, processor=None)
    pdf = _pdf_bytes()

    async def fire():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(client.post("/extract", files={"file": ("r.pdf", pdf)}) for _ in range(5)))

    codes = sorted(r.status_code for r in asyncio.run(fire()))
    assert codes == [200, 200, 200, 429, 429]  # 1 running + 2 waiting are served, the rest rejected
    assert max_running == 1  # never two jobs on the GPU at once
