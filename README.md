# receipt-vlm

PDF in, receipt JSON out. Qwen2.5-VL-3B fine-tuned with QLoRA on CORD v2, plus an OCR check that nulls any value not found on the page.

Adapter: https://huggingface.co/fakeakshat/qwen2.5-vl-3b-cord-receipts-lora

Results: [evaluation](reports/evaluation.md), [resolution](reports/resolution.md), [feasibility](reports/feasibility.md), [concurrency test](reports/concurrency_output.txt), [bad inputs](reports/bad_input_output.txt)

## Results (100 held-out CORD v2 test receipts, one T4)

| | Zero-shot | Fine-tuned | Fine-tuned + grounding (service) |
|---|---|---|---|
| Micro F1 | 0.629 | 0.855 | 0.806 |
| Hallucination rate | 16.4% | 2.1% | 0.4% |
| Raw JSON validity | 99% | 100% | 100% |
| Latency per page p50 / p95 | 14.2 / 31.4 s | 20.8 / 51.9 s | same |
| Peak GPU memory | 4.9 GB | 5.1 GB | |
| Cost per 1,000 pages ($0.35/h T4) | $1.38 | $2.02 | |

Raw per-receipt outputs are in `results/*.jsonl`. To recompute the tables without a GPU, run `python -m training.evaluate report results/zeroshot.jsonl results/finetuned.jsonl`. The executed Colab notebook, with its outputs, is `notebooks/colab_pipeline.ipynb`.

## Run

Training and eval: open `notebooks/colab_pipeline.ipynb` in Colab (T4), add `HF_TOKEN` to secrets, run all.

API:
```
docker build -t receipt-vlm .
docker run --gpus all -p 8000:8000 -e ADAPTER_ID=fakeakshat/qwen2.5-vl-3b-cord-receipts-lora receipt-vlm
curl -F "file=@receipt.pdf" localhost:8000/extract
python scripts/concurrency_test.py
```

## Choices

- Dataset: CORD v2. SROIE has no line items, DocILE is invoices and too big for a T4. Test split (100) is never trained on. CORD has no store name or date labels, so those are always null in training and left out of metrics.
- Model: Qwen2.5-VL-3B. Best document reading under 4B, handles tall receipts without squashing, and follows JSON instructions zero-shot so the baseline means something. SmolVLM is weaker on small digits, Florence-2 can't follow a JSON prompt, PaliGemma 2 needs square inputs.
- Fine-tuning: 4-bit NF4 base, LoRA r=16 on the language model only. Vision encoder is not quantized and runs in fp32 (T4 has no bf16, fp16 overflows). Loss only on the JSON answer. Batch 1 x 8 accumulation, lr 2e-4, 1 epoch (100 steps). The adapter is `checkpoint-100`.
- Training note: planned 2 epochs, Colab cut the session at step ~110. fp16 overflowed in the backward pass (T4 has no bf16), so grad_norm was nan or 0 from step 40 on and the optimizer skipped or made no updates. Loss had already dropped from 0.48 to ~0.05 by step 30 and stayed there, so most of the learning happened in the first ~40 steps. On a bf16 GPU (L4, A100) this wouldn't happen.
- Resolution: max 768 image tokens per page (~640x940 for a CORD photo). 512 blurs small text, 1024 costs more for little gain. Measured in `reports/resolution.md`.
- Output: greedy decoding, Pydantic validation, numbers and dates normalised. If the model output isn't valid JSON the page returns all nulls.
- Grounding: page text from the PDF text layer, or RapidOCR for scanned pages. Names are fuzzy matched, numbers and dates are parsed and compared. Anything not found becomes null and is marked `unverified`. Line items with names not on the page are dropped. Sum checks (items = subtotal, subtotal + tax = total) are reported in `_checks` but don't delete values, since discounts and service charges break them.
- Hallucination rate is measured against CORD's human-labelled words, not our own OCR.
- Concurrency: model loaded once, one uvicorn worker, an asyncio lock around the GPU. One job runs and up to 2 wait. More than that gets 429 straight away, waiting over 120s gets 503, a job over 180s gets 504. An unbounded queue just turns a burst into client timeouts on a synchronous API. Bad files are rejected before they queue.
- Bad input: empty/corrupt/not PDF 400, over 10 MB 413, password or more than 5 pages 422.
- Multi-page: each page extracted, then merged (header from the first page, totals from the last, items concatenated).

## Limitations

- No store name or date training data.
- Grounding checks a value is on the page, not that it's in the right field.
- Small quantities like 1 or 2 almost always appear somewhere, so their check is weak.
- Training effectively stopped after ~40 steps (fp16 overflow, see above).
- Dockerfile not tested (Colab has no Docker).
- OCR runs inside the GPU lock.

No paid LLM APIs were used for extraction or data prep. An AI coding assistant helped write the code.
