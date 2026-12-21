# Vehicle Detector Worker

A 24/7 multi-camera RTSP and video vehicle detection, tracking, and virtual line-crossing worker built with Python, Ultralytics YOLO, ByteTrack, and CUDA FP16/TensorRT acceleration.

## Features

- **Multi-Camera 24/7 RTSP Pipeline:** Threaded per-camera OpenCV/FFmpeg TCP capture with latest-frame overwrite slots and exponential reconnect backoff.
- **Batched GPU Inference:** Shared CUDA FP16 / TensorRT inference loop across cameras with configurable batch sizes and horizontal worker sharding (`--shard-index` / `--shard-total`).
- **Domain Class Normalization:** Normalizes vehicles into `four_wheeler` (car, bus, truck) and `motorcycle` while filtering out pedestrians.
- **ROI & Double Virtual Line Crossing:** Normalized (`0.0`–`1.0`) polygon ROI and directional entry/exit line crossing with per-camera isolated ByteTracker instances.
- **Resilient Event Delivery:** SQLite-backed offline outbox queue with UUIDv4 idempotency keys, JPEG crossing snapshots, periodic worker heartbeats, and live config hot-reload via HTTP.

## Requirements

- Python 3.12 (`>=3.12,<3.13`)
- NVIDIA GPU with CUDA 12.6+ (or CUDA 12.8+ for RTX 50-series / Blackwell) for production RTSP workloads

## Quick Start (Local)

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install PyTorch for your CUDA version (example: CUDA 12.6)
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision

# Install detector-worker
pip install -e .[dev]
```

### Run on a Video File (Evaluation / Calibration)

```bash
detector-worker run-video --video ./samples/sample_road.mp4 --config ./configs/cameras.example.yaml --camera-id cam-sample-road-r4
```

### Run 24/7 RTSP Worker Against an HTTP Control Plane

```bash
detector-worker run-rtsp --backend-url http://127.0.0.1:8080 --worker-id worker-gpu-01 --snapshots-dir ./data/snapshots --outbox-path ./data/outbox/events.sqlite --heartbeat-interval 30
```

For multi-worker GPU/CPU scaling (e.g. 16–24 cameras across 2 workers), shard cameras deterministically:

```bash
# Worker 1 (shard 0 of 2)
detector-worker run-rtsp --backend-url http://backend:8080 --worker-id worker-gpu-01 --shard-index 0 --shard-total 2

# Worker 2 (shard 1 of 2)
detector-worker run-rtsp --backend-url http://backend:8080 --worker-id worker-gpu-02 --shard-index 1 --shard-total 2
```

## Docker Build

```bash
DOCKER_BUILDKIT=1 docker build -t vehicle-detector-worker:latest .
```

Mount your model weights directory to `/app/models`, snapshots directory to `/app/snapshots`, and outbox directory to `/app/data/outbox`.

## HTTP Backend Contract

When `--backend-url` is configured, the worker communicates with any compatible REST backend (optionally authenticating via the `X-Worker-Key` header):

- `GET /api/v1/cameras` — Discover active camera configurations
- `GET /api/v1/cameras/{camera_id}/config` — Fetch updated ROI / counting zone config when `config_version` changes
- `POST /api/v1/crossing-events` — Deliver idempotent crossing events (UUIDv4 `event_id`)
- `POST /api/v1/workers/heartbeat` — Report per-camera stream status, effective FPS, and GPU metrics

## Testing & Quality Checks

```bash
pytest
ruff check src tests eval
mypy src
```

## License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see the [LICENSE](LICENSE) file for details.
