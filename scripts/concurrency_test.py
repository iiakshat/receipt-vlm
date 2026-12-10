"""Sends 5 requests to POST /extract at the same moment and prints what happened to each.

    python scripts/concurrency_test.py [URL] [PDF]

Expected with the default policy (1 running + 2 waiting): three 200s answered one after another
(the GPU runs one job at a time), two 429s answered immediately.
"""
import asyncio
import sys
import time

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/extract"
PDF = sys.argv[2] if len(sys.argv) > 2 else "samples/receipt.pdf"


async def send(client, i, pdf, t0):
    r = await client.post(URL, files={"file": ("receipt.pdf", pdf, "application/pdf")})
    body = r.json()
    detail = f"total={body.get('total')} items={len(body.get('line_items', []))}" if r.status_code == 200 \
        else f"{body.get('detail')} (Retry-After: {r.headers.get('retry-after')})"
    print(f"request {i}: HTTP {r.status_code}  answered after {time.perf_counter() - t0:5.1f}s  {detail}", flush=True)
    return r.status_code


async def main():
    pdf = open(PDF, "rb").read()
    async with httpx.AsyncClient(timeout=600) as client:
        t0 = time.perf_counter()
        print(f"Sending 5 parallel requests to {URL} ...")
        codes = await asyncio.gather(*(send(client, i, pdf, t0) for i in range(1, 6)))
    print("status codes:", sorted(codes))


asyncio.run(main())
