"""Loads the VLM (once) and turns one page image into a Receipt."""
import json
from typing import Optional

from app import config
from app.schema import Receipt

PROMPT = (
    "Extract this receipt as JSON with exactly these keys: "
    '{"store_name": string|null, "date": "YYYY-MM-DD"|null, '
    '"line_items": [{"name": string, "qty": number|null, "unit_price": number|null, "amount": number|null}], '
    '"subtotal": number|null, "tax": number|null, "total": number|null}. '
    "Copy values exactly as printed. Write numbers without thousand separators. "
    "Use null for anything that is not printed on the receipt. Output only the JSON."
)


def chat_prompt(processor) -> str:
    """The exact text the model sees (image placeholder + instruction). Shared by training, eval and the API."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_processor(max_pixels: int = config.MAX_PIXELS):
    from transformers import AutoProcessor

    # max_pixels caps how many image tokens one page becomes: the main accuracy-vs-memory knob.
    return AutoProcessor.from_pretrained(config.MODEL_ID, min_pixels=config.MIN_PIXELS, max_pixels=max_pixels)


def load_model(adapter: str = config.ADAPTER_ID):
    import torch
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    quant = BitsAndBytesConfig(
        load_in_4bit=True,  # 3B weights: ~7 GB in fp16 -> ~2 GB in 4-bit
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4 has no bfloat16
        llm_int8_skip_modules=["visual", "lm_head"],  # don't quantize the vision encoder: it must read small digits
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.MODEL_ID, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}
    )
    for name, module in model.named_modules():
        if name.endswith("visual"):
            module.float()  # Qwen was trained in bf16; fp16 can overflow in the ViT. fp32 costs ~1.3 GB, is safe.
            break
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def run_vlm(model, processor, image, max_time: Optional[float] = None) -> str:
    """One page image -> the model's raw text answer. Greedy decoding: deterministic, no creative sampling."""
    import torch

    inputs = processor(text=[chat_prompt(processor)], images=[image.convert("RGB")], return_tensors="pt")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False, max_time=max_time)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def parse_output(text: str) -> Optional[Receipt]:
    """Raw model text -> validated Receipt, or None if it is not valid JSON for our schema."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        return Receipt.model_validate(json.loads(text[start:end + 1]))
    except (ValueError, TypeError):  # JSONDecodeError and pydantic ValidationError are ValueErrors
        return None
