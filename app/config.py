"""Every tunable setting in one place. Override any of them with an environment variable."""
import os


def _env(name, default, cast=str):
    return cast(os.getenv(name, default))


# Model
MODEL_ID = _env("MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
ADAPTER_ID = _env("ADAPTER_ID", "")  # HF repo id or local folder of the LoRA adapter. "" = zero-shot base model
MAX_PIXELS = _env("MAX_PIXELS", 768 * 28 * 28, int)  # ~768 image tokens per page (README: "Image resolution")
MIN_PIXELS = 256 * 28 * 28
MAX_NEW_TOKENS = _env("MAX_NEW_TOKENS", 1024, int)

# Input limits
RENDER_DPI = _env("RENDER_DPI", 150, int)
MAX_FILE_MB = _env("MAX_FILE_MB", 10, int)
MAX_PAGES = _env("MAX_PAGES", 5, int)

# One-job-at-a-time policy (README: "Concurrency")
MAX_WAITING = _env("MAX_WAITING", 2, int)  # requests allowed to wait while one job runs; more get 429
QUEUE_TIMEOUT_S = _env("QUEUE_TIMEOUT_S", 120, float)  # max wait for the GPU before 503
REQUEST_TIMEOUT_S = _env("REQUEST_TIMEOUT_S", 180, float)  # max time for one job once it has the GPU (504)
