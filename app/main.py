"""FastAPI service. POST /extract: PDF in, JSON out, same response. One GPU job at a time.

Policy for other requests: up to MAX_WAITING wait in line (a short burst is served, not rejected);
beyond that -> 429 immediately; waiting longer than QUEUE_TIMEOUT_S -> 503. Both carry Retry-After.
"""
import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app import config
from app.extractor import load_model, load_processor
from app.pdf_utils import BadPDF, load_pdf_pages
from app.schema import ExtractionResponse
from app.service import JobTimeout, extract_pdf

ml = {}
gpu_lock = asyncio.Lock()
active = 0  # requests running + waiting


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["model"], ml["processor"] = load_model(), load_processor()  # loaded once, at startup
    yield


app = FastAPI(title="Receipt extraction (fine-tuned Qwen2.5-VL-3B)", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"model_loaded": "model" in ml, "busy": gpu_lock.locked(), "active_requests": active}


@app.post("/extract", response_model=ExtractionResponse, response_model_by_alias=True)
async def extract(file: UploadFile = File(...)):
    global active
    # Validate before queueing, so bad files never wait for (or block) the GPU.
    data = await file.read(config.MAX_FILE_MB * 1024 * 1024 + 1)
    try:
        images, texts = await run_in_threadpool(load_pdf_pages, data)
    except BadPDF as e:
        raise HTTPException(e.status, str(e))

    if active >= 1 + config.MAX_WAITING:
        raise HTTPException(429, "Busy: one job is running and the queue is full.", headers={"Retry-After": "30"})
    active += 1
    try:
        try:
            await asyncio.wait_for(gpu_lock.acquire(), timeout=config.QUEUE_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise HTTPException(503, "Timed out waiting for the GPU.", headers={"Retry-After": "30"})
        try:
            deadline = time.monotonic() + config.REQUEST_TIMEOUT_S
            return await run_in_threadpool(extract_pdf, ml["model"], ml["processor"], images, texts, deadline)
        except JobTimeout:
            raise HTTPException(504, f"Extraction took longer than {config.REQUEST_TIMEOUT_S:.0f}s.")
        finally:
            gpu_lock.release()  # only after the GPU work has really finished
    finally:
        active -= 1
