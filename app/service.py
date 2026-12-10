"""PDF pages -> grounded, schema-valid JSON. Runs while holding the GPU lock."""
import time

from app.extractor import parse_output, run_vlm
from app.grounding import ground, page_lines
from app.schema import ExtractionResponse, Receipt


class JobTimeout(Exception):
    pass


def merge_pages(pages: list[Receipt]) -> Receipt:
    """Multi-page PDF -> one receipt: header fields from the first page that has them,
    totals from the last page that has them (totals are printed at the end), items concatenated."""
    def first(field):
        return next((getattr(p, field) for p in pages if getattr(p, field) is not None), None)

    def last(field):
        return next((getattr(p, field) for p in reversed(pages) if getattr(p, field) is not None), None)

    return Receipt(
        store_name=first("store_name"), date=first("date"),
        line_items=[item for p in pages for item in p.line_items],
        subtotal=last("subtotal"), tax=last("tax"), total=last("total"),
    )


def extract_pdf(model, processor, images, texts, deadline: float) -> dict:
    pages, lines, valid = [], [], 0
    for image, text in zip(images, texts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise JobTimeout()
        receipt = parse_output(run_vlm(model, processor, image, max_time=remaining))
        valid += receipt is not None
        pages.append(receipt or Receipt())  # invalid model output -> empty result, never a guess
        lines += page_lines(image, text)
    if time.monotonic() > deadline:  # generation was cut off by max_time: the output is incomplete
        raise JobTimeout()

    result = ground(merge_pages(pages), lines)
    result["_checks"].update(pages=len(images), pages_with_valid_model_json=valid)
    return ExtractionResponse.model_validate(result).model_dump(by_alias=True)
