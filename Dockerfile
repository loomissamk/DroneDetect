FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxrender1 \
    libxext6 \
    libfontconfig1 \
    libfreetype6 \
    libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY ScannerWithModel.py .
COPY brand_kb.py .
COPY best_model_v3.pt .

# Default: headless mode (no display)
ENV QT_QPA_PLATFORM=offscreen
ENV MODEL_PATH=best_model_v3.pt

EXPOSE 8501
# Host mapping: -p 8600:8501 (8501-8599 reserved by LlamaFarm)

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import torch; m=torch.load('best_model_v3.pt',map_location='cpu',weights_only=True); print('ok')" || exit 1

CMD ["python", "ScannerWithModel.py"]
