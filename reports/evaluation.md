## Summary

| Metric | zeroshot | finetuned |
|---|---|---|
| receipts | 100 | 100 |
| JSON validity rate (raw model output) | 0.990 | 1.000 |
| Micro F1 before grounding | 0.629 | 0.855 |
| Micro F1 after grounding | 0.656 | 0.806 |
| Whole-receipt exact match before grounding | 0.080 | 0.260 |
| Whole-receipt exact match after grounding | 0.050 | 0.200 |
| Hallucination rate before grounding | 0.164 | 0.021 |
| Hallucination rate after grounding | 0.005 | 0.004 |
| Latency per page p50 (s, VLM+OCR) | 14.181 | 20.769 |
| Latency per page p95 (s, VLM+OCR) | 31.399 | 51.891 |
| VLM-only latency p50 (s) | 11.982 | 18.193 |
| Peak GPU memory allocated (GB) | 4.942 | 5.061 |
| Peak GPU memory reserved (GB) | 5.442 | 5.601 |
| Cost per 1,000 pages (USD, GPU at $0.35/h, p50) | 1.379 | 2.019 |

## zeroshot: per-field scores before grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.515 | 0.769 | 0.617 | 0.510 |
| tax | 0.412 | 0.512 | 0.457 | 0.680 |
| total | 0.545 | 0.568 | 0.557 | 0.540 |
| line_items.name | 0.628 | 0.721 | 0.672 | 0.390 |
| line_items.qty | 0.760 | 0.964 | 0.850 | 0.640 |
| line_items.unit_price | 0.166 | 0.657 | 0.265 | 0.240 |
| line_items.amount | 0.627 | 0.711 | 0.667 | 0.430 |
| ALL (micro) | 0.543 | 0.748 | 0.629 | 0.080 |

## zeroshot: per-field scores after grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.671 | 0.754 | 0.710 | 0.640 |
| tax | 0.553 | 0.512 | 0.532 | 0.710 |
| total | 0.839 | 0.547 | 0.662 | 0.550 |
| line_items.name | 0.669 | 0.693 | 0.681 | 0.400 |
| line_items.qty | 0.841 | 0.723 | 0.778 | 0.520 |
| line_items.unit_price | 0.216 | 0.597 | 0.317 | 0.350 |
| line_items.amount | 0.835 | 0.618 | 0.710 | 0.420 |
| ALL (micro) | 0.654 | 0.657 | 0.656 | 0.050 |

## finetuned: per-field scores before grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.646 | 0.985 | 0.780 | 0.650 |
| tax | 0.735 | 0.878 | 0.800 | 0.870 |
| total | 0.906 | 0.916 | 0.911 | 0.900 |
| line_items.name | 0.781 | 0.725 | 0.752 | 0.520 |
| line_items.qty | 0.949 | 0.932 | 0.940 | 0.790 |
| line_items.unit_price | 0.875 | 0.731 | 0.797 | 0.850 |
| line_items.amount | 0.936 | 0.886 | 0.910 | 0.730 |
| ALL (micro) | 0.856 | 0.854 | 0.855 | 0.260 |

## finetuned: per-field scores after grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.660 | 0.954 | 0.780 | 0.650 |
| tax | 0.791 | 0.829 | 0.810 | 0.860 |
| total | 0.912 | 0.874 | 0.892 | 0.860 |
| line_items.name | 0.801 | 0.689 | 0.741 | 0.500 |
| line_items.qty | 0.962 | 0.695 | 0.807 | 0.590 |
| line_items.unit_price | 0.882 | 0.672 | 0.763 | 0.830 |
| line_items.amount | 0.955 | 0.776 | 0.857 | 0.660 |
| ALL (micro) | 0.868 | 0.752 | 0.806 | 0.200 |
