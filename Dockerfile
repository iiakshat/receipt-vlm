FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app
# OpenCV (used by RapidOCR) needs these system libraries
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Download the OCR models at build time, not on the first request
RUN python -c "from rapidocr import RapidOCR; RapidOCR()"

COPY app app

# Set ADAPTER_ID to your Hugging Face adapter repo at run time (empty = zero-shot base model)
ENV ADAPTER_ID="" HF_HOME=/models
EXPOSE 8000
# Exactly one worker: each worker would load its own model copy and break "one GPU job at a time".
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
