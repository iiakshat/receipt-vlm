## Summary

| Metric | res_512_tokens | res_768_tokens | res_1024_tokens |
|---|---|---|---|
| receipts | 30 | 30 | 30 |
| JSON validity rate (raw model output) | 1.000 | 1.000 | 1.000 |
| Micro F1 before grounding | 0.813 | 0.830 | 0.851 |
| Micro F1 after grounding | 0.731 | 0.746 | 0.768 |
| Whole-receipt exact match before grounding | 0.133 | 0.133 | 0.133 |
| Whole-receipt exact match after grounding | 0.100 | 0.100 | 0.100 |
| Hallucination rate before grounding | 0.066 | 0.021 | 0.024 |
| Hallucination rate after grounding | 0.005 | 0.000 | 0.004 |
| Latency per page p50 (s, VLM+OCR) | 20.821 | 20.769 | 21.821 |
| Latency per page p95 (s, VLM+OCR) | 40.966 | 43.092 | 44.896 |
| VLM-only latency p50 (s) | 18.716 | 18.453 | 19.531 |
| Peak GPU memory allocated (GB) | 4.999 | 5.061 | 5.122 |
| Peak GPU memory reserved (GB) | 5.486 | 5.601 | 5.763 |
| Cost per 1,000 pages (USD, GPU at $0.35/h, p50) | 2.024 | 2.019 | 2.122 |

## res_512_tokens: per-field scores before grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.600 | 0.947 | 0.735 | 0.600 |
| tax | 0.600 | 0.750 | 0.667 | 0.800 |
| total | 0.931 | 0.931 | 0.931 | 0.933 |
| line_items.name | 0.739 | 0.708 | 0.723 | 0.467 |
| line_items.qty | 0.906 | 0.906 | 0.906 | 0.667 |
| line_items.unit_price | 0.714 | 0.625 | 0.667 | 0.800 |
| line_items.amount | 0.855 | 0.855 | 0.855 | 0.667 |
| ALL (micro) | 0.800 | 0.826 | 0.813 | 0.133 |

## res_512_tokens: per-field scores after grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.593 | 0.842 | 0.696 | 0.533 |
| tax | 0.800 | 0.667 | 0.727 | 0.800 |
| total | 1.000 | 0.862 | 0.926 | 0.867 |
| line_items.name | 0.763 | 0.625 | 0.687 | 0.433 |
| line_items.qty | 0.857 | 0.562 | 0.679 | 0.433 |
| line_items.unit_price | 0.778 | 0.438 | 0.560 | 0.733 |
| line_items.amount | 0.958 | 0.667 | 0.786 | 0.600 |
| ALL (micro) | 0.832 | 0.651 | 0.731 | 0.100 |

## res_768_tokens: per-field scores before grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.633 | 1.000 | 0.776 | 0.633 |
| tax | 0.667 | 0.833 | 0.741 | 0.833 |
| total | 0.931 | 0.931 | 0.931 | 0.933 |
| line_items.name | 0.735 | 0.694 | 0.714 | 0.500 |
| line_items.qty | 0.894 | 0.922 | 0.908 | 0.667 |
| line_items.unit_price | 0.917 | 0.688 | 0.786 | 0.833 |
| line_items.amount | 0.882 | 0.870 | 0.876 | 0.600 |
| ALL (micro) | 0.819 | 0.840 | 0.830 | 0.133 |

## res_768_tokens: per-field scores after grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.607 | 0.895 | 0.723 | 0.567 |
| tax | 0.727 | 0.667 | 0.696 | 0.767 |
| total | 0.963 | 0.897 | 0.929 | 0.900 |
| line_items.name | 0.754 | 0.639 | 0.692 | 0.467 |
| line_items.qty | 0.860 | 0.578 | 0.692 | 0.433 |
| line_items.unit_price | 0.900 | 0.562 | 0.692 | 0.800 |
| line_items.amount | 0.907 | 0.710 | 0.797 | 0.567 |
| ALL (micro) | 0.821 | 0.683 | 0.746 | 0.100 |

## res_1024_tokens: per-field scores before grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.600 | 0.947 | 0.735 | 0.600 |
| tax | 0.667 | 0.833 | 0.741 | 0.833 |
| total | 0.966 | 0.966 | 0.966 | 0.967 |
| line_items.name | 0.786 | 0.764 | 0.775 | 0.533 |
| line_items.qty | 0.897 | 0.953 | 0.924 | 0.733 |
| line_items.unit_price | 0.846 | 0.688 | 0.759 | 0.800 |
| line_items.amount | 0.886 | 0.899 | 0.892 | 0.667 |
| ALL (micro) | 0.831 | 0.872 | 0.851 | 0.133 |

## res_1024_tokens: per-field scores after grounding

| Field | Precision | Recall | F1 | Exact match |
|---|---|---|---|---|
| subtotal | 0.593 | 0.842 | 0.696 | 0.533 |
| tax | 0.727 | 0.667 | 0.696 | 0.767 |
| total | 1.000 | 0.931 | 0.964 | 0.933 |
| line_items.name | 0.794 | 0.694 | 0.741 | 0.500 |
| line_items.qty | 0.864 | 0.594 | 0.704 | 0.467 |
| line_items.unit_price | 0.818 | 0.562 | 0.667 | 0.767 |
| line_items.amount | 0.912 | 0.754 | 0.825 | 0.633 |
| ALL (micro) | 0.833 | 0.712 | 0.768 | 0.100 |
