# Production Microservice Image for DermAI Skin Disease Inference
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    HOST=0.0.0.0 \
    PRELOAD_MODEL=true

WORKDIR /app

# Install minimal OS libraries required by OpenCV headless & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep container image lightweight (~700MB instead of ~3GB)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# Install API and image processing dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy microservice code and ONNX/PyTorch model weights
COPY api.py model_engine.py ./
COPY best_model_10class.pth best_model_10class.onnx imagenet_gate.onnx imagenet_classes.json ./
COPY static/ ./static/

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')" || exit 1

CMD ["sh", "-c", "uvicorn api:app --host ${HOST} --port ${PORT} --workers 1"]
