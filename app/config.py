import os

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
ADAPTER_ID = os.getenv("ADAPTER_ID", "")
MAX_PIXELS = int(os.getenv("MAX_PIXELS", 768 * 28 * 28))
MIN_PIXELS = 256 * 28 * 28
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", 1024))

RENDER_DPI = int(os.getenv("RENDER_DPI", 150))
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", 10))
MAX_PAGES = int(os.getenv("MAX_PAGES", 5))

MAX_WAITING = int(os.getenv("MAX_WAITING", 2))
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", 120))
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", 180))
