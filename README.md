# Receipt extraction with a fine-tuned small VLM

`POST /extract` takes a PDF and returns validated JSON in the same response.
A QLoRA-fine-tuned **Qwen2.5-VL-3B** reads the page images, and a separate OCR grounding step removes
any value it cannot find on the page.

```
PDF upload → validate → render pages (PyMuPDF, 150 dpi) → Qwen2.5-VL-3B + LoRA → Pydantic validation
           → grounding (PDF text layer or RapidOCR) → sanity checks → JSON response
```

**Core rule:** the service never returns a value that isn't on the page. Unverified values become
`null` and are marked `"unverified"` in `_verification`.

| | |
|---|---|
| Adapter | `https://huggingface.co/<your-username>/qwen2.5-vl-3b-cord-receipts-lora` |
| Evaluation | [reports/evaluation.md](reports/evaluation.md), [reports/resolution.md](reports/resolution.md) |
| Feasibility report | [reports/feasibility.md](reports/feasibility.md) |
| Concurrency test output | [reports/concurrency_output.txt](reports/concurrency_output.txt) |
| Bad-input test output | [reports/bad_input_output.txt](reports/bad_input_output.txt), [reports/timeout_output.txt](reports/timeout_output.txt) |

## Quick start

**Everything (train, evaluate, run the API), free Colab T4:** open
[notebooks/colab_pipeline.ipynb](notebooks/colab_pipeline.ipynb) in Colab, add `HF_TOKEN` to Colab Secrets
and run the cells in order.

**API only, on any machine with an NVIDIA GPU:**
```bash
docker build -t receipt-vlm .
docker run --gpus all -p 8000:8000 -e ADAPTER_ID=<your-username>/qwen2.5-vl-3b-cord-receipts-lora receipt-vlm
curl -F "file=@receipt.pdf" localhost:8000/extract
python scripts/concurrency_test.py http://localhost:8000/extract samples/receipt.pdf
```

**Tests, CPU only, no model needed:** `pip install -r requirements.txt && python -m pytest -q`

## Layout

```
app/          the service
  config.py      every setting (env-overridable)
  schema.py      Pydantic schema + number/date coercion
  extractor.py   model loading, prompt, generation, JSON parsing
  pdf_utils.py   PDF validation + rendering
  grounding.py   OCR, value verification, sanity checks
  service.py     PDF pages -> final JSON (multi-page merge)
  main.py        FastAPI app, one-job-at-a-time policy
training/
  cord.py        CORD v2 labels -> our schema
  train.py       QLoRA fine-tuning
  evaluate.py    zero-shot vs fine-tuned metrics
scripts/       test PDFs, 5-parallel-request test, bad-input test
notebooks/     the Colab notebook that runs everything
tests/         CPU unit tests (incl. the concurrency policy with a fake model)
reports/       generated reports + feasibility report
```

## Design decisions: why this, and why not that

### Dataset: CORD v2
- **Why:** 1,000 real receipt photos (800 train / 100 validation / 100 test) with labelled line items,
  subtotal, tax and total. The held-out **test split is never used for training**; the train split is the
  only data the model learns from.
- **Why not SROIE:** it labels only company, date, address and total, with **no line items**, which are
  the hardest and largest part of our schema.
- **Why not DocILE:** it's invoices, not receipts, needs a separate access request, and is much larger
  than a free T4 can train on in a session.
- **Known gap:** public CORD v2 **does not label store name or date**. They were removed for privacy, and
  notebook step 1 prints the label groups to confirm this. So the training targets are always `null` for
  those two fields: the fine-tuned model learns to return `null` rather than guess, and those fields are
  left out of the metrics. Fixing this would mean adding SROIE (which has company and date) to the
  training mix.

### Model: Qwen2.5-VL-3B-Instruct
| Candidate | Why not chosen |
|---|---|
| **Qwen2.5-VL-3B** ✅ | Chosen. Strongest document-reading benchmarks in the ≤4B class, native dynamic resolution (no forced square resize of a tall receipt), already follows JSON instructions (so a meaningful zero-shot baseline exists), mature fine-tuning support in transformers/PEFT. |
| SmolVLM (256M–2.2B) | Much cheaper, but noticeably weaker at reading small printed text and digits, the core of this task. |
| Florence-2 (0.23B/0.77B) | Fast and good at OCR, but it's a task-token model, not an instruction follower. Zero-shot it can't produce our JSON, so the zero-shot comparison would be empty, and long structured outputs are awkward for it. A good choice for a cost-first follow-up. |
| PaliGemma 2 (3B) | Fixed square resolutions (224/448/896). A tall receipt is either squashed or, at 896, becomes ~4k image tokens, too heavy for a T4. Weak zero-shot without task fine-tuning. |
| Qwen2-VL-2B | Previous generation of the same family. Kept as the fallback if memory got tight; it wasn't needed. |
| Anything >4B (e.g. Qwen2.5-VL-7B) | Outside the brief's limit. |

### Fine-tuning: QLoRA
- **4-bit NF4 base + LoRA adapters (r=16, α=32, dropout 0.05)**: the 3B weights drop from ~7 GB (fp16) to
  ~2 GB, so training fits a free 16 GB T4. Only ~1% of the parameters are trained.
- **LoRA on the language model only (attention + MLP projections), not the vision encoder**: the encoder
  already reads text well. What the model lacks is the mapping into our exact schema (and the habit of
  writing `null`), which lives in the language model. This also saves memory.
- **Vision encoder kept un-quantized, in fp32**: it has to read small digits, so we don't quantize it.
  The T4 has no bf16 (the dtype Qwen was trained in), and fp16 activations can overflow; fp32 is safe and
  costs about 1.3 GB.
- **Loss only on the JSON answer**: prompt and image tokens are masked with -100.
- **Batch size 1 × gradient accumulation 8, LR 2e-4 cosine, 2 epochs (~200 optimiser steps), paged 8-bit
  AdamW, gradient checkpointing**: standard QLoRA settings sized for T4 memory. Checkpoints go to Google
  Drive every 25 steps, so a Colab disconnect costs at most 25 steps.
- **Same prompt in training, evaluation and the API** (`chat_prompt()`): the zero-shot vs fine-tuned
  comparison changes only the weights, nothing else.

### Image resolution: ~768 image tokens per page (`max_pixels = 768·28·28 ≈ 0.6 MP`)
Qwen2.5-VL turns every 28×28-pixel patch into one token, so resolution controls both accuracy and memory.
A CORD photo (~1 MP) is scaled to about 640×940. Receipt digits stay readable at that size, while the
sequence (~768 image + ~400 text tokens) fits comfortably in training memory.
- **512 tokens** is cheaper but small fonts start to blur.
- **1024+ tokens** cost more memory and time for little gain on receipts.

Notebook step 6 measures F1, latency and memory at 512 / 768 / 1024 tokens; the results are in
[reports/resolution.md](reports/resolution.md).

### Output control
- **Greedy decoding** (`do_sample=False`): deterministic output, with no sampling to invent values.
- **Pydantic validation with lenient coercion**: `"25,000"` → `25000`, any readable date → ISO, items
  without a name are dropped. If the output still isn't valid JSON, that page returns an **empty result**
  (all `null`), never a guess. The service response is therefore always schema-valid (100%). The raw
  model validity rate is reported separately.

### Grounding: the core of hallucination control
1. **Page text**: the PDF text layer when present (digital PDFs: exact and free), otherwise
   **RapidOCR** (PP-OCR models on ONNX Runtime: CPU-only, pip-installable, good on receipt photos).
   - *Why not Tesseract:* weaker on photographed receipts and needs a system package.
   - *Why not EasyOCR/PaddleOCR:* heavier, and EasyOCR wants the GPU, which the VLM is using.
2. **Each value is checked against that text, by type**:
   - names: fuzzy match ≥ 85 (rapidfuzz partial ratio), which tolerates small OCR errors like `NAS1` vs `NASI`
   - numbers: parsed back to numbers, so `25.000`, `25,000` and `Rp25.000` all match `25000`
   - dates: every date-like string on the page is parsed, then compared in ISO form
3. **Verified** values are kept. **Unverified** values become `null` and are marked `"unverified"`.
   A line item whose name isn't on the page is dropped entirely (counted in
   `_checks.unverified_line_items_dropped`). Fields the model left empty are marked `"not_found"`.
4. **Sanity checks** (`line items sum to subtotal`, `subtotal + tax = total`, tolerance 1%) are reported
   in `_checks` as `true`/`false`/`null`. They **flag but don't delete**: real receipts add service
   charges and discounts that break these simple formulas, so a failed check doesn't mean a value was
   invented.
5. **Measured, not assumed**: the hallucination rate is computed against CORD's *human-labelled* words,
   not our own OCR, so the grounding step isn't graded by itself.

### Concurrency: one GPU job at a time
- The model is loaded **once** at startup (FastAPI lifespan). Uvicorn runs **one worker**, because each
  worker would load its own copy of the model.
- An `asyncio.Lock` guards the GPU. The policy:
  - **1 running + up to 2 waiting**: a short burst gets served, not rejected.
  - **More than that → 429 immediately**, with `Retry-After`, so the client backs off and can retry
    elsewhere. Holding it in an endless queue would make it wait minutes and probably time out anyway.
  - **Waiting longer than 120 s → 503** with `Retry-After`.
  - **A job exceeding its 180 s budget → 504.** Generation is stopped cooperatively (`max_time`), and the
    lock is released only after GPU work has really finished, so two jobs never overlap on the GPU.
- **Why not an unbounded queue:** the API is synchronous, so the client holds the connection open. With a
  ~10–20 s/page model, an unbounded queue turns a burst into multi-minute waits and client timeouts.
- **Why not reject everything while busy:** a burst of 2–3 requests is normal, and serving it costs only
  a short wait.
- Bad files are rejected **before** queueing, so they never wait for or block the GPU.
- Expected result of `scripts/concurrency_test.py`: three `200` responses answered one after another,
  and two `429` responses answered immediately. The same policy is unit-tested with a fake model in
  `tests/test_core.py`.

| Bad input | Response |
|---|---|
| empty file, not a PDF, corrupt | 400 |
| larger than 10 MB | 413 |
| password-protected, more than 5 pages | 422 |
| queue full | 429 (+ Retry-After) |
| waited too long for the GPU | 503 (+ Retry-After) |
| extraction over time budget | 504 |

**Multi-page PDFs:** each page is extracted separately, then merged. Store name and date come from the
first page that has them, totals from the last page that has them (totals are printed at the end), and
line items are concatenated. Grounding uses the text of all pages.

## Evaluation (held-out CORD v2 test split, 100 receipts)
- **Field-level precision / recall / F1** for subtotal, tax, total and line-item name / qty /
  unit_price / amount. Line items are compared as multisets per receipt, so item order doesn't matter.
- **Exact match**, per field and per whole receipt.
- **JSON validity** of the raw model output.
- **Hallucination rate**, before and after grounding.
- **Latency** p50/p95 per page (VLM + OCR), **peak GPU memory**, and **cost per 1,000 pages**.

Every number is computed from saved per-receipt outputs (`results/*.jsonl`), so the metrics can be
re-checked without a GPU.

## Limitations (honest)
- No store name or date labels in CORD (see above). Those two fields rely on the model returning `null`.
- Grounding checks that a value is *on the page*, not that it's in the *right field*. A real number from
  the page put in the wrong field (e.g. cash paid reported as total) passes grounding; the sanity checks
  catch some of these.
- Small numbers (qty `1`, `2`) are almost always found somewhere on the page, so their verification is weak.
- Training, evaluation and the API were run on a free Colab T4. The Dockerfile is provided but couldn't
  be run there, because Colab has no Docker.
- OCR runs inside the GPU lock (simpler, adds about a second per page). In production it would run
  before taking the lock.
- Not done: an OCR + text-only LLM comparison pipeline (optional in the brief).

## Use of AI tools
No paid LLM API is used for extraction or for data preparation. The training data is CORD v2 exactly as
published. An AI coding assistant helped write the code; every part of it is explained above.
