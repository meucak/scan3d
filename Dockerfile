FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=3 \
    OPENBLAS_NUM_THREADS=3 \
    MKL_NUM_THREADS=3 \
    PORT=8100

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt \
    && python3 -c "import cv2, onnxruntime, skimage.measure, scipy.optimize; assert hasattr(cv2, 'aruco'); assert hasattr(cv2, 'SIFT_create'); print('CV/ORT/SKIMAGE OK:', cv2.__version__, onnxruntime.__version__)"

COPY backend /app/backend
COPY docs /app/docs

RUN mkdir -p /app/data/scans /app/data/logs /app/models

EXPOSE 8100

CMD ["python3", "-m", "uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "1", "--limit-concurrency", "64"]
