from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx

from detector_worker.domain.types import CrossingEvent, Direction, GateType, VehicleType
from detector_worker.sink.http_sink import BackendApiClient, HttpBackendSink


def _sample_event() -> CrossingEvent:
    return CrossingEvent(
        event_id=str(uuid4()),
        site_id="site-mall-central",
        camera_id="cam-gate-north-r4",
        gate_type=GateType.FOUR_WHEELER,
        vehicle_type=VehicleType.FOUR_WHEELER,
        direction=Direction.IN,
        track_id=5,
        confidence=0.88,
        crossed_at="2026-11-26T08:15:30.125Z",
    )


def test_http_sink_handles_outage_retry_and_409_idempotency(tmp_path: Path) -> None:
    calls: list[str] = []
    status_sequence = [503, 201, 409]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        status = status_sequence.pop(0)
        return httpx.Response(status, json={"success": status < 300})

    sink = HttpBackendSink(
        backend_base_url="http://backend.local",
        outbox_path=tmp_path / "events.sqlite",
        transport=httpx.MockTransport(handler),
        start_background_worker=False,
    )
    try:
        sink.publish(_sample_event())
        sink.publish(_sample_event())

        # First flush hits 503 outage -> both events stay safely queued in SQLite.
        assert sink.flush_once() == 0
        assert sink.pending_count == 2

        # Next flush gets 201 (event 1) and 409 duplicate (event 2) -> both marked delivered.
        assert sink.flush_once() == 2
        assert sink.pending_count == 0
        assert calls == [
            "/api/v1/crossing-events",
            "/api/v1/crossing-events",
            "/api/v1/crossing-events",
        ]
    finally:
        sink.close()


def test_backend_api_client_fetch_config_and_heartbeat() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/cameras/cam-gate-north-r4/config":
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "message": "camera config retrieved",
                    "data": {
                        "camera_id": "cam-gate-north-r4",
                        "site_id": "site-mall-central",
                        "config_version": 3,
                        "gate_type": "four_wheeler",
                        "rtsp_url": "rtsp://mediamtx:8554/cam-gate-north-r4",
                        "target_fps": 12.0,
                        "confidence_threshold": 0.35,
                        "min_track_frames": 4,
                        "track_buffer_seconds": 6.0,
                        "count_ttl_seconds": 180.0,
                        "roi_polygon": [
                            {"x": 0.1, "y": 0.2},
                            {"x": 0.9, "y": 0.2},
                            {"x": 0.9, "y": 0.9},
                        ],
                        "counting_zone": {
                            "entry_line": [{"x": 0.1, "y": 0.55}, {"x": 0.9, "y": 0.55}],
                            "exit_line": [{"x": 0.1, "y": 0.68}, {"x": 0.9, "y": 0.68}],
                            "in_direction": "entry_to_exit",
                        },
                    },
                },
            )
        if request.url.path == "/api/v1/workers/heartbeat":
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "message": "heartbeat recorded",
                    "data": {
                        "worker_id": "worker-01",
                        "cameras": [
                            {
                                "camera_id": "cam-gate-north-r4",
                                "config_version": 4,
                                "needs_reload": True,
                            }
                        ],
                    },
                },
            )
        return httpx.Response(404)

    client = BackendApiClient("http://backend.local", transport=httpx.MockTransport(handler))
    try:
        cfg = client.fetch_camera_config("cam-gate-north-r4")
        assert cfg.camera_id == "cam-gate-north-r4"
        assert cfg.config_version == 3

        hints = client.send_heartbeat(
            "worker-01",
            [
                {
                    "camera_id": "cam-gate-north-r4",
                    "status": "online",
                    "effective_fps": 12.1,
                    "config_version": 3,
                    "reconnect_count": 0,
                }
            ],
        )
        assert len(hints) == 1
        assert hints[0]["needs_reload"] is True
    finally:
        client.close()


def test_backend_api_client_sends_worker_key_and_metrics() -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_headers, captured_body
        captured_headers = dict(request.headers)
        captured_body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"success": True, "data": {"cameras": []}})

    client = BackendApiClient(
        "http://backend.local",
        api_key="secret-worker-token",
        transport=httpx.MockTransport(handler),
    )
    try:
        client.send_heartbeat(
            "worker-gpu-01",
            [{"camera_id": "cam-1", "status": "online", "effective_fps": 12.0}],
            metrics={"active_cameras": 1, "gpu_util_pct": 42.5, "vram_used_mb": 1400.0},
        )
    finally:
        client.close()

    assert captured_headers.get("x-worker-key") == "secret-worker-token"
    assert captured_body.get("metrics") == {
        "active_cameras": 1,
        "gpu_util_pct": 42.5,
        "vram_used_mb": 1400.0,
    }
