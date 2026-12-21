"""Asynchronous HTTP event flusher, heartbeat sender, and config fetcher for an HTTP backend API."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from detector_worker.config.camera_schema import CameraConfig
from detector_worker.domain.errors import ConfigurationError
from detector_worker.domain.types import CrossingEvent
from detector_worker.sink.sqlite_outbox import SqliteEventOutbox

logger = logging.getLogger(__name__)


class HttpBackendSink:
    """Non-blocking crossing event sink backed by SqliteEventOutbox + background flusher."""

    def __init__(
        self,
        backend_base_url: str,
        outbox_path: Path,
        *,
        api_key: str | None = None,
        request_timeout_seconds: float = 5.0,
        poll_interval_seconds: float = 0.5,
        retry_backoff_seconds: float = 2.0,
        transport: httpx.BaseTransport | None = None,
        start_background_worker: bool = True,
    ) -> None:
        self._base_url = backend_base_url.rstrip("/")
        self._outbox = SqliteEventOutbox(outbox_path)
        headers = {"X-Worker-Key": api_key.strip()} if api_key and api_key.strip() else None
        self._client = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=request_timeout_seconds,
            transport=transport,
        )
        self._poll_interval = poll_interval_seconds
        self._retry_backoff = retry_backoff_seconds

        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        if start_background_worker:
            self._worker_thread = threading.Thread(
                target=self._run_flush_loop,
                name="http-outbox-flusher",
                daemon=True,
            )
            self._worker_thread.start()

    @property
    def pending_count(self) -> int:
        return self._outbox.pending_count()

    def publish(self, event: CrossingEvent) -> None:
        self._outbox.enqueue(event)
        self._wake_event.set()

    def flush_once(self, batch_size: int = 50) -> int:
        pending = self._outbox.fetch_pending(limit=batch_size)
        if not pending:
            return 0

        delivered = 0
        for record in pending:
            ok, err_msg = self._post_record(record.payload_json)
            if ok:
                self._outbox.mark_delivered(record.event_id)
                delivered += 1
                continue

            self._outbox.record_attempt_failure(record.event_id, err_msg)
            logger.warning(
                "crossing event delivery deferred",
                extra={
                    "event_id": record.event_id,
                    "retry_count": record.retry_count + 1,
                    "error": err_msg,
                },
            )
            break

        return delivered

    def flush(self, timeout_seconds: float = 10.0) -> int:
        deadline = time.monotonic() + timeout_seconds
        total_delivered = 0

        while time.monotonic() < deadline:
            if self._outbox.pending_count() == 0:
                break
            delivered = self.flush_once()
            total_delivered += delivered
            if delivered == 0:
                time.sleep(min(0.25, max(0.05, deadline - time.monotonic())))

        return total_delivered

    def close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
        self._client.close()
        self._outbox.close()

    def _run_flush_loop(self) -> None:
        while not self._stop_event.is_set():
            delivered = self.flush_once()
            if delivered > 0 and self._outbox.pending_count() > 0:
                continue

            wait_time = (
                self._retry_backoff if self._outbox.pending_count() > 0 else self._poll_interval
            )
            self._wake_event.wait(timeout=wait_time)
            self._wake_event.clear()

    def _post_record(self, payload_json: str) -> tuple[bool, str]:
        try:
            payload = json.loads(payload_json)
            response = self._client.post("/api/v1/crossing-events", json=payload)
        except httpx.HTTPError as exc:
            return (False, str(exc))

        # 2xx = stored; 409 Conflict = idempotent duplicate already stored on the backend.
        if 200 <= response.status_code < 300 or response.status_code == 409:
            return (True, "")

        return (False, f"HTTP {response.status_code}: {response.text[:200]}")


class BackendApiClient:
    """Thin control-plane client for heartbeats, camera discovery, and config sync."""

    def __init__(
        self,
        backend_base_url: str,
        *,
        api_key: str | None = None,
        request_timeout_seconds: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"X-Worker-Key": api_key.strip()} if api_key and api_key.strip() else None
        self._client = httpx.Client(
            base_url=backend_base_url.rstrip("/"),
            headers=headers,
            timeout=request_timeout_seconds,
            transport=transport,
        )

    def fetch_camera_config(self, camera_id: str) -> CameraConfig:
        response = self._client.get(f"/api/v1/cameras/{camera_id}/config")
        response.raise_for_status()
        body = response.json()
        data = body.get("data")
        if not isinstance(data, Mapping):
            raise ConfigurationError(f"unexpected config response for camera {camera_id}")
        return CameraConfig.model_validate(data)

    def list_cameras(self) -> list[CameraConfig]:
        response = self._client.get("/api/v1/cameras", params={"page": 1, "per_page": 100})
        response.raise_for_status()
        body = response.json()
        rows = body.get("data")
        if not isinstance(rows, list):
            return []

        configs: list[CameraConfig] = []
        for item in rows:
            if not isinstance(item, Mapping):
                continue
            rtsp_url = str(item.get("rtsp_url") or "").strip()
            if not rtsp_url:
                continue
            try:
                configs.append(CameraConfig.model_validate(item))
            except ValidationError as exc:
                logger.warning(
                    "skipping invalid remote camera config",
                    extra={"camera_id": item.get("camera_id"), "error": str(exc)},
                )
        return configs

    def send_heartbeat(
        self,
        worker_id: str,
        cameras: Sequence[Mapping[str, Any]],
        metrics: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "worker_id": worker_id,
            "reported_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "cameras": list(cameras),
        }
        if metrics:
            payload["metrics"] = dict(metrics)
        response = self._client.post("/api/v1/workers/heartbeat", json=payload)
        response.raise_for_status()
        body = response.json()
        data = body.get("data") or {}
        camera_hints = data.get("cameras") or []
        return [dict(item) for item in camera_hints]

    def close(self) -> None:
        self._client.close()
