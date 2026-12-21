# Vehicle Detector Worker

A Python worker for real-time vehicle detection, multi-object tracking, and directional virtual line-crossing on recorded videos and 24/7 multi-camera RTSP streams.

Built on Ultralytics YOLO, ByteTrack, OpenCV, and CUDA FP16/TensorRT batched inference.

## Features

- **Multi-Camera RTSP Pipeline:** Threaded per-camera TCP capture (`RtspFrameReader`) with latest-frame overwrite slots to prevent lag buildup and exponential backoff reconnects.
- **Batched GPU Inference:** Shared CUDA FP16 / TensorRT inference loop across active cameras with configurable batch sizes and deterministic horizontal sharding (`--shard-index` / `--shard-total`).
- **Vehicle Class Normalization:** Classifies detections into `four_wheeler` (`car`, `bus`, `truck`) and `motorcycle` while filtering out non-vehicle classes such as pedestrians.
- **ROI & Double Virtual Line Crossing:** Supports resolution-independent normalized coordinates (`0.0`–`1.0`) for ROI polygons, directional `in`/`out`/`both` counting zones, and multi-lane/multi-branch gates with isolated per-camera `ByteTracker` instances.
- **Offline Video Processing & Evaluation:** Deterministic `.mp4` processing with optional trim ranges (`--start-sec` / `--end-sec`), JSON event exports, 1:1 cropped vehicle JPEG snapshots, annotated debug video rendering, and batch ground-truth accuracy evaluation.

## Requirements

- Python `3.12` (`>=3.12,<3.13`)
- NVIDIA GPU with CUDA `12.6+` (or `12.8+` for Blackwell / RTX 50-series) recommended for multi-camera RTSP workloads; CPU mode is supported for lightweight video testing

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install PyTorch matching your CUDA version (example: CUDA 12.6)
pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision

# Install package and dev tools
pip install -e ".[dev]"
```

Place a YOLO model checkpoint (for example `yolo26s.pt`) in the project root or set `DETECTOR_MODEL_PATH` / `--model`.

## Usage

### 1. Inspect Video Metadata

```bash
detector-worker inspect-video --source ./samples/sample_road.mp4
```

### 2. Run Counting on a Local Video

```bash
detector-worker run-video \
  --config ./configs/cameras.example.yaml \
  --camera-id cam-sample-road-r4 \
  --source ./samples/sample_road.mp4 \
  --events-output ./data/events.json \
  --snapshots-dir ./data/snapshots \
  --debug-output ./data/debug_annotated.mp4
```

Optional trimming flags: `--start-sec 10 --end-sec 120 --max-frames 3000`.

### 3. Run Multi-Camera 24/7 RTSP Worker

Define your camera streams, ROI polygons, and virtual lines in a YAML file (see `configs/cameras.example.yaml`), then start the worker:

```bash
detector-worker run-rtsp \
  --config ./configs/cameras.example.yaml \
  --worker-id worker-gpu-01 \
  --snapshots-dir ./data/snapshots
```

To distribute larger camera counts across multiple worker processes or containers, use deterministic sharding:

```bash
# Worker 1 (shard 0 of 2)
detector-worker run-rtsp --config ./configs/cameras.yaml --worker-id worker-gpu-01 --shard-index 0 --shard-total 2

# Worker 2 (shard 1 of 2)
detector-worker run-rtsp --config ./configs/cameras.yaml --worker-id worker-gpu-02 --shard-index 1 --shard-total 2
```

### 4. Batch Accuracy Evaluation

Compare counted totals against labeled ground-truth counts using an evaluation manifest (`configs/eval_manifest.example.yaml`):

```bash
python eval/evaluate_dataset.py --manifest ./configs/eval_manifest.example.yaml
```

## Configuration

### Camera YAML Schema

See [`configs/cameras.example.yaml`](configs/cameras.example.yaml) for a full template. Key fields per camera:

- `camera_id`, `site_id`, `gate_type` (`four_wheeler`, `motorcycle`, or `mixed`)
- `rtsp_url` (required for `run-rtsp`)
- `target_fps`, `confidence_threshold`, `min_track_frames`, `track_buffer_seconds`, `count_ttl_seconds`
- `roi_polygon`: list of normalized `{ x, y }` vertices (`0.0`–`1.0`)
- `counting_zone`: `entry_line`, `exit_line`, `in_direction` (`entry_to_exit` / `exit_to_entry`), and `direction_mode` (`in` / `out` / `both`)

### Environment Variables

Copy `.env.example` to `.env` or pass variables directly:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `WORKER_ID` | `worker-local-01` | Identifier for this worker instance |
| `DETECTOR_MODEL_PATH` | `yolo26s.pt` | Path to YOLO `.pt` or TensorRT `.engine` weights |
| `DETECTOR_DEVICE` | `auto` | Inference device (`auto`, `cuda:0`, `cpu`) |
| `DETECTOR_USE_FP16` | `true` | Enable FP16 half-precision inference on CUDA |
| `DETECTOR_IMG_SIZE` | `960` | Model inference image size (`320`–`1920`) |
| `DETECTOR_MAX_BATCH_SIZE` | `8` | Maximum frames batched per GPU inference step (`1`–`32`) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## Docker

Build the GPU runtime image:

```bash
DOCKER_BUILDKIT=1 docker build -t vehicle-detector-worker:latest .
```

Run with NVIDIA GPU access and mounted config/weights:

```bash
docker run --rm --gpus all \
  -v $(pwd)/models:/app/models:ro \
  -v $(pwd)/configs:/app/configs:ro \
  -v $(pwd)/snapshots:/app/snapshots \
  vehicle-detector-worker:latest \
  run-rtsp --config /app/configs/cameras.example.yaml --snapshots-dir /app/snapshots
```

## Project Layout

```text
src/detector_worker/
├── capture/        # RTSP threaded reader and deterministic MP4 reader
├── config/         # Pydantic settings and camera/zone YAML schemas
├── counter/        # Geometry, ByteTracker, and DoubleLineCounter
├── domain/         # Shared domain types, enums, and error definitions
├── inference/      # YOLO engine, ROI filtering, and class normalization
├── observability/  # Structured logging and GPU metrics collection
├── pipeline/       # Multi-camera orchestrator and offline video runner
├── sink/           # Snapshot writer, debug MP4 annotator, and event sinks
└── main.py         # CLI entrypoint (`detector-worker`)
eval/               # Batch accuracy evaluation runner
configs/            # Example camera and evaluation manifest templates
tests/              # Unit test suite
```

## Development & Testing

```bash
pytest
mypy src
ruff check src tests eval
```

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [`LICENSE`](LICENSE) for details.
