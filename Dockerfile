# syntax=docker/dockerfile:1.7

FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:${PATH}"

RUN apt-get -o Acquire::ForceIPv4=true update && \
    apt-get -o Acquire::ForceIPv4=true install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        python3-pip \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv && \
    pip install --no-cache-dir --upgrade pip setuptools wheel uv

WORKDIR /build

# Layer 1: heavy CUDA PyTorch wheels cached independently from app code (bounded parallel download via uv).
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 \
    uv pip install --python /opt/venv/bin/python \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch torchvision

# Layer 2: install project dependencies from pyproject.toml before copying src/ to preserve build cache.
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    mkdir -p src/detector_worker && \
    touch src/detector_worker/__init__.py && \
    UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 \
    uv pip install --python /opt/venv/bin/python --no-build-isolation .

# Layer 3: install actual package source (fast, no dependency re-download).
COPY src/ ./src/
COPY configs/ ./configs/
RUN uv pip install --python /opt/venv/bin/python --no-cache --no-deps --no-build-isolation .


FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    ULTRALYTICS_AUTOINSTALL=false \
    YOLO_OFFLINE=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics

RUN apt-get -o Acquire::ForceIPv4=true update && \
    apt-get -o Acquire::ForceIPv4=true install -y --no-install-recommends \
        python3.12 \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 && \
    rm -rf /var/lib/apt/lists/*

# Use deterministic non-root UID/GID 1000:1000 so shared host snapshot bind mounts preserve permissions.
RUN userdel -r ubuntu 2>/dev/null || true && \
    groupadd -g 1000 appuser && \
    useradd -u 1000 -g 1000 -m -s /bin/sh appuser

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appuser /build/configs /app/configs

RUN mkdir -p /app/models /app/snapshots /app/data/outbox /tmp/ultralytics && \
    chown -R appuser:appuser /app /tmp/ultralytics

USER appuser

ENTRYPOINT ["detector-worker"]
