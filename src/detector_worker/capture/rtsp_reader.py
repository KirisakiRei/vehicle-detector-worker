"""Threaded RTSP reader with latest-frame overwrite slot, TCP transport, and watchdog reconnect."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import UTC, datetime

import cv2
import numpy as np

from detector_worker.domain.types import CameraStatus, FramePacket
from detector_worker.observability.logging import mask_rtsp_credentials

logger = logging.getLogger(__name__)


def compute_reconnect_backoff(
    attempt: int,
    *,
    base_seconds: float = 1.0,
    max_seconds: float = 30.0,
) -> float:
    exponent = max(0, attempt - 1)
    return float(min(max_seconds, base_seconds * (2**exponent)))


class RtspFrameReader:
    """Continuously decodes an RTSP stream in a background thread (latest-frame slot)."""

    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        *,
        stall_timeout_seconds: float = 5.0,
        max_backoff_seconds: float = 30.0,
        loop_file_source: bool = False,
    ) -> None:
        self._camera_id = camera_id
        self._rtsp_url = rtsp_url
        self._masked_url = mask_rtsp_credentials(rtsp_url)
        self._stall_timeout = stall_timeout_seconds
        self._max_backoff = max_backoff_seconds
        self._loop_file_source = loop_file_source

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_seq: int = 0
        self._latest_packet: FramePacket | None = None
        self._status: CameraStatus = CameraStatus.OFFLINE
        self._last_frame_monotonic: float | None = None
        self._last_frame_utc: datetime | None = None
        self._reconnect_count: int = 0

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def rtsp_url(self) -> str:
        return self._rtsp_url

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"rtsp-reader-{self._camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, join_timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            self._thread = None
        with self._lock:
            self._status = CameraStatus.OFFLINE

    def get_latest_frame(self, last_seen_seq: int) -> tuple[int, FramePacket | None]:
        with self._lock:
            if self._latest_packet is None or self._latest_seq <= last_seen_seq:
                return (self._latest_seq, None)
            return (self._latest_seq, self._latest_packet)

    def health_snapshot(
        self,
        now_monotonic: float | None = None,
    ) -> tuple[CameraStatus, datetime | None, int]:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        with self._lock:
            status = self._status
            if (
                status == CameraStatus.ONLINE
                and self._last_frame_monotonic is not None
                and (now - self._last_frame_monotonic) > self._stall_timeout
            ):
                status = CameraStatus.DEGRADED
            return (status, self._last_frame_utc, self._reconnect_count)

    def _run_loop(self) -> None:
        attempt = 0

        while not self._stop_event.is_set():
            capture = cv2.VideoCapture(self._rtsp_url, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not capture.isOpened():
                capture.release()
                attempt += 1
                self._mark_reconnecting()
                backoff = compute_reconnect_backoff(attempt, max_seconds=self._max_backoff)
                logger.warning(
                    "camera stream connection failed",
                    extra={
                        "camera_id": self._camera_id,
                        "source": self._masked_url,
                        "attempt": attempt,
                        "backoff_seconds": backoff,
                    },
                )
                self._stop_event.wait(timeout=backoff)
                continue

            attempt = 0
            self._set_status(CameraStatus.ONLINE)
            logger.info(
                "camera connected",
                extra={"camera_id": self._camera_id, "source": self._masked_url},
            )

            self._read_until_stalled(capture)
            capture.release()

            if self._stop_event.is_set():
                break

            if self._loop_file_source:
                continue

            attempt += 1
            reconnect_count = self._mark_reconnecting()
            backoff = compute_reconnect_backoff(attempt, max_seconds=self._max_backoff)
            logger.warning(
                "stream stalled, reconnecting",
                extra={
                    "camera_id": self._camera_id,
                    "backoff_seconds": backoff,
                    "reconnect_count": reconnect_count,
                },
            )
            self._stop_event.wait(timeout=backoff)

    def _read_until_stalled(self, capture: cv2.VideoCapture) -> None:
        last_ok_monotonic = time.monotonic()
        frame_index = 0

        while not self._stop_event.is_set():
            ok, frame = capture.read()
            now = time.monotonic()

            if ok and frame is not None:
                last_ok_monotonic = now
                captured_utc = datetime.now(UTC)
                packet = FramePacket(
                    camera_id=self._camera_id,
                    frame_index=frame_index,
                    timestamp_monotonic=now,
                    captured_at_utc=captured_utc,
                    frame=np.asarray(frame, dtype=np.uint8),
                )
                with self._lock:
                    self._latest_seq += 1
                    self._latest_packet = packet
                    self._last_frame_monotonic = now
                    self._last_frame_utc = captured_utc
                    self._status = CameraStatus.ONLINE
                frame_index += 1
                continue

            if self._loop_file_source:
                return

            if (now - last_ok_monotonic) >= self._stall_timeout:
                return

            self._stop_event.wait(timeout=0.05)

    def _mark_reconnecting(self) -> int:
        with self._lock:
            self._reconnect_count += 1
            self._status = CameraStatus.RECONNECTING
            return self._reconnect_count

    def _set_status(self, status: CameraStatus) -> None:
        with self._lock:
            self._status = status
