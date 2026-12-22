FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_CONFIG_DIR=/tmp/ultralytics HOME=/tmp
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY configs/inference/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY scripts/inference_docker.py /app/inference.py
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/models /app/input /app/output && chown appuser:appuser /app/output
USER appuser
ENTRYPOINT ["python", "/app/inference.py"]
CMD ["--imgsz", "416", "--device", "cpu"]
