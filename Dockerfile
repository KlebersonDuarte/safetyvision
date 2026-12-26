FROM python:3.13-slim-trixie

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
COPY scripts/ scripts/
COPY tests/ tests/
USER 10001:10001
ENV HOME=/tmp
CMD ["python", "scripts/check_cuda.py"]
