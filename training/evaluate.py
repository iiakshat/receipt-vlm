"""Evaluation on the held-out CORD v2 test split (100 receipts, never used for training).

    python -m training.evaluate run --adapter "" --out results/zeroshot.jsonl            # zero-shot
    python -m training.evaluate run --adapter checkpoints/final --out results/finetuned.jsonl
    python -m training.evaluate report results/zeroshot.jsonl results/finetuned.jsonl --md reports/evaluation.md

`run` saves one JSON line per receipt (raw output, prediction, grounded prediction, ground truth, timings),
so metrics can be recomputed without the GPU.
"""
import argparse
import json
import os
import time
from collections import Counter

SCALARS = ["subtotal", "tax", "total"]  # store_name and date are not labelled in CORD v2
ITEM_FIELDS = ["name", "qty", "unit_price", "amount"]
FIELDS = SCALARS + [f"line_items.{f}" for f in ITEM_FIELDS]


# ---------------------------------------------------------------- run the model (GPU)
def run(adapter: str, out: str, n: int, max_pixels: int):
    import torch
    from datasets import load_dataset

    from app.extractor import load_model, load_processor, parse_output, run_vlm
    from app.grounding import ground, page_lines
    from app.schema import Receipt
    from training.cord import cord_to_target, document_words

    model, processor = load_model(adapter), load_processor(max_pixels)
    test = load_dataset("naver-clova-ix/cord-v2", split="test")
    n = min(n, len(test))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    with open(out, "w", encoding="utf-8") as f:
        for i in range(n):
            example = test[i]
            image = example["image"].convert("RGB")
            t = time.perf_counter()
            raw = run_vlm(model, processor, image)
            vlm_s = time.perf_counter() - t
            pred = parse_output(raw)
            t = time.perf_counter()
            lines = page_lines(image)
            ocr_s = time.perf_counter() - t
            f.write(json.dumps({
                "id": i, "json_valid": pred is not None, "raw": raw,
                "pred": (pred or Receipt()).model_dump(),
                "grounded": ground(pred or Receipt(), lines),
                "gt": cord_to_target(example["ground_truth"]),
                "doc_words": document_words(example["ground_truth"]),
                "vlm_s": vlm_s, "ocr_s": ocr_s,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                "peak_gpu_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            }, ensure_ascii=False) + "\n")
            print(f"{i + 1}/{n}  {vlm_s:.1f}s  json_valid={pred is not None}", flush=True)


# ---------------------------------------------------------------- metrics (CPU)
def _norm(v):
    return round(float(v), 2) if isinstance(v, (int, float)) else " ".join(str(v).lower().split())


def _values(receipt: dict, field: str) -> Counter:
    """All values of a field in one receipt, as a multiset (line items can repeat)."""
    if field.startswith("line_items."):
        key = field.split(".")[1]
        return Counter(_norm(i[key]) for i in receipt["line_items"] if i.get(key) is not None)
    v = receipt.get(field)
    return Counter() if v is None else Counter([_norm(v)])


def field_scores(records: list[dict], which: str) -> dict:
    """Per-field precision / recall / F1 (micro, over values) and exact-match rate (per receipt)."""
    rows, all_tp, all_pred, all_gt = {}, 0, 0, 0
    for field in FIELDS:
        tp = n_pred = n_gt = exact = 0
        for r in records:
            pred, gt = _values(r[which], field), _values(r["gt"], field)
            tp += sum((pred & gt).values())
            n_pred += sum(pred.values())
            n_gt += sum(gt.values())
            exact += pred == gt
        rows[field] = _prf(tp, n_pred, n_gt) | {"exact_match": exact / len(records)}
        all_tp, all_pred, all_gt = all_tp + tp, all_pred + n_pred, all_gt + n_gt
    rows["ALL (micro)"] = _prf(all_tp, all_pred, all_gt) | {
        "exact_match": sum(all(_values(r[which], f) == _values(r["gt"], f) for f in FIELDS) for r in records)
        / len(records)}
    return rows


def _prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def hallucination_rate(records: list[dict], which: str) -> float:
    """Share of non-null predicted values that are NOT printed on the receipt.
    Reference = CORD's human-labelled words, not our OCR, so grounding is not graded by itself."""
    from app.grounding import DocText

    bad = total = 0
    for r in records:
        doc, rec = DocText(r["doc_words"]), r[which]
        values = [(rec[f], doc.has_number) for f in SCALARS]
        values += [(i[k], doc.has_text if k == "name" else doc.has_number)
                   for i in rec["line_items"] for k in ITEM_FIELDS]
        for value, found in values:
            if value is not None:
                total += 1
                bad += not found(value)
    return bad / total if total else 0.0


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


def summary(records: list[dict], gpu_usd_per_hour: float) -> dict:
    page_s = [r["vlm_s"] + r["ocr_s"] for r in records]
    p50 = _pct(page_s, 0.5)
    return {
        "receipts": len(records),
        "JSON validity rate (raw model output)": sum(r["json_valid"] for r in records) / len(records),
        "Micro F1 before grounding": field_scores(records, "pred")["ALL (micro)"]["f1"],
        "Micro F1 after grounding": field_scores(records, "grounded")["ALL (micro)"]["f1"],
        "Whole-receipt exact match before grounding": field_scores(records, "pred")["ALL (micro)"]["exact_match"],
        "Whole-receipt exact match after grounding": field_scores(records, "grounded")["ALL (micro)"]["exact_match"],
        "Hallucination rate before grounding": hallucination_rate(records, "pred"),
        "Hallucination rate after grounding": hallucination_rate(records, "grounded"),
        "Latency per page p50 (s, VLM+OCR)": p50,
        "Latency per page p95 (s, VLM+OCR)": _pct(page_s, 0.95),
        "VLM-only latency p50 (s)": _pct([r["vlm_s"] for r in records], 0.5),
        "Peak GPU memory allocated (GB)": max(r["peak_gpu_gb"] for r in records),
        "Peak GPU memory reserved (GB)": max(r["peak_gpu_reserved_gb"] for r in records),
        f"Cost per 1,000 pages (USD, GPU at ${gpu_usd_per_hour}/h, p50)": p50 * 1000 / 3600 * gpu_usd_per_hour,
    }


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def report(paths: list[str], limit: int, gpu_usd_per_hour: float) -> str:
    runs = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            runs[os.path.basename(path).removesuffix(".jsonl")] = [json.loads(line) for line in f][:limit]
    names = list(runs)
    sums = {n: summary(r, gpu_usd_per_hour) for n, r in runs.items()}
    md = ["## Summary", "", "| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    md += [f"| {m} | " + " | ".join(_fmt(sums[n][m]) for n in names) + " |" for m in sums[names[0]]]
    for name, recs in runs.items():
        for which, label in (("pred", "before grounding"), ("grounded", "after grounding")):
            md += ["", f"## {name}: per-field scores {label}", "",
                   "| Field | Precision | Recall | F1 | Exact match |", "|---|---|---|---|---|"]
            for field, s in field_scores(recs, which).items():
                md.append(f"| {field} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['exact_match']:.3f} |")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--adapter", default="")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--max_pixels", type=int, default=768 * 28 * 28)
    rep = sub.add_parser("report")
    rep.add_argument("paths", nargs="+")
    rep.add_argument("--limit", type=int, default=None, help="use only the first N receipts of each run")
    rep.add_argument("--gpu_usd_per_hour", type=float, default=0.35, help="assumed T4 price; check your cloud")
    rep.add_argument("--md", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.adapter, a.out, a.n, a.max_pixels)
    else:
        text = report(a.paths, a.limit, a.gpu_usd_per_hour)
        if a.md:
            os.makedirs(os.path.dirname(a.md) or ".", exist_ok=True)
            open(a.md, "w", encoding="utf-8").write(text)
        print(text)
