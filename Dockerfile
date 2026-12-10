# CourtSense: single-camera padel analytics (pipeline + web app), model weights included.
#   docker build -t courtsense .
#   docker run --gpus all -p 8000:8000 -v ./artifacts:/app/artifacts -v ./data:/app/data courtsense
# Without an NVIDIA GPU, drop --gpus all: everything runs on the CPU (much slower).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_OFFLINE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch with CUDA 12.8 (ships its own CUDA/cuDNN libraries; the host only needs the NVIDIA driver)
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt requirements-tools.txt ./
# ultralytics pulls in the GUI build of OpenCV; keep only the headless one
RUN pip install -r requirements.txt -r requirements-tools.txt \
 && (pip uninstall -y opencv-python opencv-contrib-python || true) \
 && pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95

# code
COPY configs ./configs
COPY courtsense ./courtsense
COPY web ./web
COPY services ./services
COPY training ./training
COPY eval ./eval
COPY tools ./tools
COPY tests ./tests
COPY docs ./docs
COPY README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY docker/entrypoint.sh /usr/local/bin/courtsense-entrypoint
RUN sed -i 's/\r$//' /usr/local/bin/courtsense-entrypoint && chmod +x /usr/local/bin/courtsense-entrypoint

# model weights (see THIRD_PARTY_NOTICES.md for their licences): local ones are copied,
# missing ones are downloaded from the GitHub release (e.g. when building from a fresh clone)
COPY models/ ./models/
RUN python tools/fetch_weights.py

RUN mkdir -p artifacts data/uploads /tmp/ultralytics
VOLUME ["/app/artifacts", "/app/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://127.0.0.1:8000/ >/dev/null || exit 1

ENTRYPOINT ["courtsense-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
