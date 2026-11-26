FROM yeicor/colmap-openmvs:cpu-latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=3 \
    OPENBLAS_NUM_THREADS=3 \
    MKL_NUM_THREADS=3 \
    OPENMVS_BIN=/usr/local/bin/OpenMVS \
    PATH="/opt/venv/bin:/usr/local/bin/OpenMVS:${PATH}" \
    PORT=8100

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
    curl \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

WORKDIR /app

# Install lean CPU-only PyTorch (~180 MB, zero CUDA bloat) for local TripoSR 360° AI 3D
RUN /opt/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu

COPY backend/requirements.txt /app/requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r /app/requirements.txt \
    && /opt/venv/bin/python3 -c "import torch, cv2, onnxruntime, trimesh, fast_simplification, gradio_client, skimage.measure, transformers; assert hasattr(cv2, 'aruco'); print('ALL SOTA STACK OK:', torch.__version__, cv2.__version__, trimesh.__version__)" \
    && colmap -h >/dev/null 2>&1 \
    && test -x /usr/local/bin/OpenMVS/DensifyPointCloud \
    && test -x /usr/local/bin/OpenMVS/ReconstructMesh \
    && test -x /usr/local/bin/OpenMVS/RefineMesh \
    && test -x /usr/local/bin/OpenMVS/TextureMesh

COPY backend /app/backend
COPY docs /app/docs

RUN mkdir -p /app/data/scans /app/data/logs /app/models

ENV ATEN_CPU_CAPABILITY=default \
    DNNL_MAX_CPU_ISA=AVX \
    MKL_ENABLE_INSTRUCTIONS=SSE4_2

EXPOSE 8100

ENTRYPOINT []
CMD ["/opt/venv/bin/python3", "-m", "uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "1", "--limit-concurrency", "64"]
