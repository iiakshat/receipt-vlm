# Feasibility: is a small fine-tuned VLM a good fit for production receipt extraction?

> **TODO before submitting:** replace every `‹…›` with the number from `reports/evaluation.md`
> (fine-tuned column) and `reports/resolution.md`, then re-read the verdict.

## Verdict
‹Yes / Yes with conditions / No›. On the held-out CORD test set, the fine-tuned 3B model reaches
micro-F1 ‹x.xx› (zero-shot: ‹x.xx›) at ‹x.x› s per page on one T4, using ‹x.x› GB of GPU memory.
Grounding cuts the hallucination rate from ‹x.x %› to ‹x.x %›. It does this by dropping values it can't
confirm, which costs ‹x.xx› of recall.

It's a good fit when ‹volume / latency requirement, e.g. "a few thousand receipts a day, answers within
~30 s"›. It's not the right tool for ‹high-volume real-time / dense multi-page invoices›.

## The numbers (one NVIDIA T4, 4-bit model, 768 image tokens/page)

| | Zero-shot | Fine-tuned | Fine-tuned + grounding |
|---|---|---|---|
| Micro F1 (all labelled fields) | ‹ › | ‹ › | ‹ › |
| Whole-receipt exact match | ‹ › | ‹ › | ‹ › |
| Raw JSON validity | ‹ › | ‹ › | 100% (service output) |
| Hallucination rate | ‹ › | ‹ › | ‹ › |
| Latency / page p50 / p95 | ‹ › | ‹ › | ‹ › |
| Peak GPU memory | ‹ › GB | ‹ › GB | — |

**Cost per 1,000 pages:** with p50 = ‹t› s/page, one T4 does 3600 / ‹t› ≈ ‹N› pages/hour.
At an assumed ‹$0.35›/h for a T4 (check your provider; spot instances are cheaper), that's
**‹$x.xx› per 1,000 pages** for GPU time, not counting idle time. At 50% average utilisation,
double it.

**Ways to bring cost and latency down**, not yet measured:
- Serve with an fp16 base and a merged LoRA adapter instead of 4-bit bitsandbytes, which is slow at
  generation.
- Use vLLM with continuous batching.
- Use an L4 or A10G GPU.
- Emit shorter JSON keys.

## Resolution trade-off (first 30 test receipts)
| Image tokens / page | F1 | p50 latency | Peak memory |
|---|---|---|---|
| 512 | ‹ › | ‹ › | ‹ › |
| 768 (chosen) | ‹ › | ‹ › | ‹ › |
| 1024 | ‹ › | ‹ › | ‹ › |

‹One sentence: where the curve flattens and why 768 was kept.›

## Where it fails
Look through `results/finetuned.jsonl` for the lowest-scoring receipts and fill in real examples.

- **Dense tables / long receipts:** many line items mean long outputs. Each extra item adds tokens, so
  latency grows linearly, and the chance of skipping or merging an item rises. ‹observed: …›
- **Poor scans / blur / creases / low light:** the model and the OCR both misread digits. Grounding then
  turns the value into `null` (safe, but lower recall), unless both misread it the same way.
  ‹observed: …›
- **Rotation:** CORD photos are mostly upright. Sideways or upside-down pages are not corrected
  (no orientation detection), so expect a sharp drop. Possible fix: PyMuPDF/OCR angle detection
  before inference.
- **Small fonts:** they fall below what 768 tokens can resolve; see the resolution table.
- **Multi-page documents:** pages are extracted separately and merged with simple rules (header from
  the first page, totals from the last). A line item split across a page break comes out as two
  fragments. Latency scales with page count.
- **Field confusion:** a real number put in the wrong field (cash paid as total) passes grounding.
  The `subtotal + tax = total` check flags some of these.
- **Store name and date:** not labelled in CORD, so they were not learned and not measured.

## Optional comparison: OCR + text-only model
Not run. Expected trade-off: much cheaper (OCR + a small text LLM on CPU or a small GPU) and good on
clean digital PDFs, but it loses the layout. It can't reliably tell which price belongs to which item
on a column-aligned receipt, which is exactly where the VLM helps.

## Recommendation
‹e.g. "Use it for back-office receipt processing at ‹N›/day on one T4/L4, with grounding on and
`unverified` fields sent to human review. Before real-time or high-volume use, move serving to fp16 +
vLLM and add rotation correction."›
