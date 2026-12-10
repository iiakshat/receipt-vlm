"""Builds test PDFs from held-out CORD test receipts, plus bad inputs for the API tests.

    python scripts/make_test_pdfs.py samples
"""
import os
import sys

import pymupdf
from datasets import load_dataset

out = sys.argv[1] if len(sys.argv) > 1 else "samples"
os.makedirs(out, exist_ok=True)
test = load_dataset("naver-clova-ix/cord-v2", split="test")
images = [test[i]["image"].convert("RGB") for i in range(7)]

images[0].save(f"{out}/receipt.pdf", resolution=150)
images[1].save(f"{out}/two_pages.pdf", save_all=True, append_images=[images[2]], resolution=150)
images[0].save(f"{out}/too_many_pages.pdf", save_all=True, append_images=images[1:7], resolution=150)  # 7 pages
pymupdf.open(f"{out}/receipt.pdf").save(
    f"{out}/password_protected.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret")
with open(f"{out}/corrupt.pdf", "wb") as f:
    f.write(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> garbage garbage")
with open(f"{out}/not_a_pdf.pdf", "wb") as f:
    f.write(b"hello, I am a text file")
with open(f"{out}/empty.pdf", "wb") as f:
    pass
with open(f"{out}/too_large.pdf", "wb") as f:
    f.write(b"%PDF-1.4\n" + os.urandom(11 * 1024 * 1024))  # 11 MB > 10 MB limit
print("Wrote", sorted(os.listdir(out)))
