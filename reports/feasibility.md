# Feasibility

## Verdict

Yes, with conditions. On one T4, fine-tuned Qwen2.5-VL-3B (4-bit) with grounding reaches micro-F1 0.806, against 0.656 for the zero-shot model with the same grounding. It takes 20.8 s per page at p50 and 5.1 GB of GPU memory. Grounding cuts hallucinated values from 2.1% to 0.4% (zero-shot: 16.4% to 0.5%), which costs 0.10 of recall.

It fits back-office batch processing where a person reviews `unverified` fields. As served today (about 170 pages an hour per T4) it is not ready for real-time or high-volume use.

## Numbers

100 held-out CORD v2 test receipts, never trained on. One T4, 4-bit base, 768 image tokens per page. Source: [evaluation.md](evaluation.md).

| | Zero-shot | Zero-shot + grounding | Fine-tuned | Fine-tuned + grounding (service) |
|---|---|---|---|---|
| Micro precision / recall / F1 | 0.543 / 0.748 / 0.629 | 0.654 / 0.657 / 0.656 | 0.856 / 0.854 / 0.855 | 0.868 / 0.752 / **0.806** |
| Whole-receipt exact match | 0.08 | 0.05 | 0.26 | 0.20 |
| Raw JSON validity | 99% | | 100% | 100% (invalid output becomes nulls) |
| Hallucination rate | 16.4% | 0.5% | 2.1% | **0.4%** |
| Latency per page p50 / p95 (VLM + OCR) | 14.2 / 31.4 s | same | 20.8 / 51.9 s | same |
| Peak GPU memory (allocated / reserved) | 4.94 / 5.44 GB | | 5.06 / 5.60 GB | |

Fine-tuning helps most on totals (F1 0.557 to 0.911) and unit prices (0.265 to 0.797). The hallucination rate is measured against CORD's human-labelled words, not against our own OCR, so grounding is not grading itself.

**Cost per 1,000 pages:** at p50 = 20.8 s, one T4 does 3600 / 20.8 ≈ 173 pages an hour. At an assumed $0.35/h, that is **$2.02 per 1,000 pages** of GPU time. At 50% average utilisation it is $4.04, and at the p95 latency it is $5.05.

**Why the fine-tuned model is slower:** its answers are shorter (median 254 characters against 425 zero-shot), yet the VLM step takes 18.1 s instead of 11.9 s. The likely cause is the unmerged LoRA layers running on top of 4-bit bitsandbytes layers at every generated token. This is not measured. Merging the adapter into an fp16 base, or serving with vLLM, should cut latency. Neither was tried.

**One job at a time:** in the 5-request test ([concurrency_output.txt](concurrency_output.txt)), 2 requests got 429 within 0.3 s. The other 3 finished one after another at 23.6, 39.3 and 55.0 s, about 15.7 s per job.

## Resolution trade-off

Fine-tuned model, first 30 test receipts. Source: [resolution.md](resolution.md).

| Image tokens / page | F1 before / after grounding | Hallucination before grounding | p50 latency | Peak memory |
|---|---|---|---|---|
| 512 | 0.813 / 0.731 | 6.6% | 20.8 s | 5.00 GB |
| 768 (default) | 0.830 / 0.746 | 2.1% | 20.8 s | 5.06 GB |
| 1024 | 0.851 / 0.768 | 2.4% | 21.8 s | 5.12 GB |

At 512 tokens the model hallucinates 3 times as often: small digits blur and get misread. Going from 768 to 1024 adds 0.02 F1 for 5% more latency and 0.06 GB. On 30 receipts that gap is only a handful of values, so it is within noise. Latency barely moves with resolution because generating the JSON, not reading the image, dominates the time. 768 stays the default; `MAX_PIXELS` switches it to 1024.

## Where it fails

- **Long receipts.** Latency grows with item count: 17.8 s median for 0–2 items (67 receipts), 28.0 s for 3–5, 51.9 s for 6–10, and 71.8 s for the one receipt with 11 or more. The item count is wrong on 20 of 100 receipts, including 4 of the 10 with 6 or more items. Items get skipped or merged.
- **Wrong field.** 8 of 100 totals are wrong before grounding. Grounding catches only 2, because the other 6 are numbers that really are printed on the receipt. Example: receipt #44 gives a total of 50,000 where the true total is 30,000, most likely the cash paid. Grounding checks that a value is on the page, not that it is in the right field. The `subtotal + tax = total` check flags some of these cases.
- **Subtotal precision is 0.65:** the model fills in a subtotal on receipts where CORD labels none.
- **Grounding costs recall,** mostly on quantity (0.93 to 0.70) and amount (0.89 to 0.78). This is the price of nulling anything the OCR can't confirm.
- **Poor scans, rotation, small fonts:** not measured separately. CORD is mostly upright phone photos. There is no orientation correction, so expect sideways pages to fail. The 512-token run above shows what happens when text gets too small.
- **Multi-page documents:** pages are extracted separately and merged (header from the first page, totals from the last). The two-page test PDF returns one merged result ([bad_input_output.txt](bad_input_output.txt)), but merge accuracy is not evaluated. An item split across a page break comes out as two.
- **Store name and date:** CORD v2 does not label them, so they were not learned or measured.
- **Training was cut short.** fp16 overflow on the T4 (no bf16) stopped useful updates after about 40 of 100 steps. These numbers come from an undertrained adapter.

## OCR + text-only LLM

Not run. It would be cheaper and fine on clean digital PDFs. However, it loses the layout, so matching prices to items on column-aligned receipts gets unreliable, and that is where the VLM helps most.

## Recommendation

Use it for back-office receipt processing, up to about 4,000 pages a day per T4, with grounding on and `unverified` fields sent to human review. Before real-time or high-volume use:

1. Retrain in bf16 on an L4 or A100, so training runs past step 40.
2. Merge the adapter and serve with fp16 and vLLM.
3. Add rotation correction.
4. Check that each value sits next to its label (for example "TOTAL"), not only that it appears on the page.
