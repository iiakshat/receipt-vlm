"""Sends each file made by make_test_pdfs.py to POST /extract, one at a time, and prints the status.

    python scripts/bad_input_test.py [URL] [FOLDER]
"""
import json
import sys

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/extract"
FOLDER = sys.argv[2] if len(sys.argv) > 2 else "samples"
FILES = ["receipt.pdf", "two_pages.pdf", "empty.pdf", "not_a_pdf.pdf", "corrupt.pdf",
         "password_protected.pdf", "too_many_pages.pdf", "too_large.pdf"]

for name in FILES:
    with open(f"{FOLDER}/{name}", "rb") as f:
        r = httpx.post(URL, files={"file": (name, f.read(), "application/pdf")}, timeout=600)
    body = r.json()
    shown = body.get("detail") if r.status_code != 200 else json.dumps(body)[:200] + " ..."
    print(f"{name:24s} HTTP {r.status_code}  {shown}")
