FROM python:3.13-slim-trixie AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_OFFLINE=true \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements/cuda.txt requirements/
RUN python -m pip install --only-binary=:all: -r requirements/cuda.txt
COPY requirements/ requirements/
RUN python -m pip install --only-binary=:all: -r requirements/local.txt && python -m pip check

COPY pyproject.toml .
COPY safetyvision/ safetyvision/
COPY scripts/ scripts/
COPY tests/ tests/
USER 10001:10001
ENV HOME=/tmp
CMD ["python", "scripts/check_cuda.py"]

FROM runtime AS sliced
USER root
RUN python -m pip install --only-binary=:all: sahi==0.18.0 shapely==2.2.0 && python -m pip check
USER 10001:10001

FROM runtime AS tracking
USER root
RUN python -m pip install --only-binary=:all: lap==0.5.14 trackeval==1.3.0 && python -m pip check
USER 10001:10001

FROM runtime AS parity
USER root
RUN python -m pip install --only-binary=:all: onnx==1.24.0 onnxruntime-gpu==1.32.0 && python -m pip check
USER 10001:10001

FROM runtime AS default
