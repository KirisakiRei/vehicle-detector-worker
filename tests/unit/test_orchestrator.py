from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from detector_worker.capture.rtsp_reader import RtspFrameReader, compute_reconnect_backoff
from detector_worker.config.camera_schema import (
    CameraConfig,
    CountingZoneSchema,
    NormalizedPointSchema,
)
from detector_worker.domain.types import (
    BoundingBox,
    CameraStatus,
    CrossingEvent,
    Detection,
    FramePacket,
    GateType,
    VehicleType,
)
from detector_worker.pipeline.orchestrator import MultiCameraOrchestrator


class _FakeReader:
    def __init__(self, camera_id: str, rtsp_url: str) -> None:
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.started = False
        self.stopped = False
        self._seq = 0
        self._frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def start(self) -> None:
        self.started = True

    def stop(self, join_timeout: float = 5.0) -> None:
        del join_timeout
        self.stopped = True

    def push_frame(self, timestamp_monotonic: float) -> None:
        self._seq += 1
        self._ts = timestamp_monotonic

    def get_latest_frame(self, last_seen_seq: int) -> tuple[int, FramePacket | None]:
        if self._seq <= last_seen_seq:
            return (self._seq, None)
        return (
            self._seq,
            FramePacket(
                camera_id=self.camera_id,
                frame_index=self._seq,
                timestamp_monotonic=self._ts,
                captured_at_utc=datetime.now(UTC),
                frame=self._frame,
            ),
        )

    def health_snapshot(
        self,
        now_monotonic: float | None = None,
    ) -> tuple[CameraStatus, datetime | None, int]:
        del now_monotonic
        return (CameraStatus.ONLINE, datetime.now(UTC), 0)


class _BatchRecordingDetector:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self._step = 0

    def predict_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        gate_types: Sequence[GateType],
        confidence_thresholds: Sequence[float],
    ) -> list[list[Detection]]:
        del confidence_thresholds
        self.batch_sizes.append(len(frames))
        results: list[list[Detection]] = []
        y2 = 100.0 + self._step * 25.0
        for gate in gate_types:
            vehicle_type = (
                VehicleType.MOTORCYCLE if gate == GateType.MOTORCYCLE else VehicleType.FOUR_WHEELER
            )
            results.append(
                [
                    Detection(
                        bbox=BoundingBox(
                            x1=120.0,
                            y1=max(0.0, y2 - 40.0),
                            x2=200.0,
                            y2=min(239.0, y2),
                        ),
                        vehicle_type=vehicle_type,
                        confidence=0.9,
                    )
                ]
            )
        self._step += 1
        return results


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[CrossingEvent] = []

    def publish(self, event: CrossingEvent) -> None:
        self.events.append(event)

    def flush(self, timeout_seconds: float = 10.0) -> int:
        del timeout_seconds
        return len(self.events)

    def close(self) -> None:
        return None


def _cam_cfg(
    camera_id: str,
    gate_type: GateType,
    version: int = 1,
    rtsp_url: str | None = None,
) -> CameraConfig:
    return CameraConfig(
        camera_id=camera_id,
        site_id="site-mall-central",
        config_version=version,
        gate_type=gate_type,
        rtsp_url=rtsp_url or f"rtsp://mediamtx:8554/{camera_id}",
        target_fps=10.0,
        min_track_frames=3,
        counting_zone=CountingZoneSchema(
            entry_line=(
                NormalizedPointSchema(x=0.1, y=0.50),
                NormalizedPointSchema(x=0.9, y=0.50),
            ),
            exit_line=(
                NormalizedPointSchema(x=0.1, y=0.65),
                NormalizedPointSchema(x=0.9, y=0.65),
            ),
        ),
    )


def test_reconnect_backoff_grows_exponentially_with_cap() -> None:
    assert compute_reconnect_backoff(1) == 1.0
    assert compute_reconnect_backoff(2) == 2.0
    assert compute_reconnect_backoff(3) == 4.0
    assert compute_reconnect_backoff(10, max_seconds=30.0) == 30.0


def test_orchestrator_batches_multi_camera_frames_and_hot_reloads_config() -> None:
    readers: dict[str, _FakeReader] = {}

    def make_reader(cfg: CameraConfig) -> _FakeReader:
        reader = _FakeReader(cfg.camera_id, cfg.rtsp_url or "")
        readers[cfg.camera_id] = reader
        return reader

    detector = _BatchRecordingDetector()
    sink = _RecordingSink()
    orchestrator = MultiCameraOrchestrator(
        worker_id="worker-test-01",
        camera_configs=[
            _cam_cfg("cam-r4", GateType.FOUR_WHEELER),
            _cam_cfg("cam-moto", GateType.MOTORCYCLE),
        ],
        detector=detector,
        event_sink=sink,
        reader_factory=make_reader,
    )

    # Simulate 5 synchronized frame steps across 2 cameras -> must invoke batch size 2.
    for step in range(5):
        now = step * 0.2
        readers["cam-r4"].push_frame(now)
        readers["cam-moto"].push_frame(now)
        orchestrator.process_once(now_monotonic=now)

    assert len(detector.batch_sizes) == 5
    assert all(size == 2 for size in detector.batch_sizes)
    assert orchestrator.get_camera_counts("cam-r4") == (1, 0)
    assert orchestrator.get_camera_counts("cam-moto") == (1, 0)
    assert len(sink.events) == 2

    # Hot-reload cam-r4 to v2 with identical RTSP URL -> should NOT stop existing stream.
    old_r4_reader = readers["cam-r4"]
    orchestrator.queue_config_reload(_cam_cfg("cam-r4", GateType.FOUR_WHEELER, version=2))
    orchestrator.process_once(now_monotonic=10.0)

    assert orchestrator.get_config_version("cam-r4") == 2
    assert old_r4_reader.stopped is False
    assert orchestrator.get_camera_counts("cam-moto") == (1, 0)


class _FakeControlClient:
    def __init__(
        self,
        *,
        hints: list[dict[str, Any]] | None = None,
        configs: dict[str, CameraConfig] | None = None,
        fail_heartbeat: bool = False,
    ) -> None:
        self._hints = hints or []
        self._configs = configs or {}
        self._fail_heartbeat = fail_heartbeat
        self.heartbeats: list[tuple[str, list[dict[str, Any]]]] = []
        self.closed = False

    def send_heartbeat(
        self,
        worker_id: str,
        cameras: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        if self._fail_heartbeat:
            raise RuntimeError("backend unreachable")
        self.heartbeats.append((worker_id, [dict(c) for c in cameras]))
        return list(self._hints)

    def fetch_camera_config(self, camera_id: str) -> CameraConfig:
        return self._configs[camera_id]

    def close(self) -> None:
        self.closed = True


def test_heartbeat_triggers_hot_reload_and_restarts_reader_on_url_change() -> None:
    created_readers: list[_FakeReader] = []

    def make_reader(cfg: CameraConfig) -> _FakeReader:
        reader = _FakeReader(cfg.camera_id, cfg.rtsp_url or "")
        created_readers.append(reader)
        return reader

    updated_cfg = _cam_cfg(
        "cam-r4",
        GateType.FOUR_WHEELER,
        version=3,
        rtsp_url="rtsp://mediamtx:8554/cam-r4-v2",
    )
    control = _FakeControlClient(
        hints=[{"camera_id": "cam-r4", "config_version": 3, "needs_reload": True}],
        configs={"cam-r4": updated_cfg},
    )
    orchestrator = MultiCameraOrchestrator(
        worker_id="worker-hb-01",
        camera_configs=[_cam_cfg("cam-r4", GateType.FOUR_WHEELER, version=1)],
        detector=_BatchRecordingDetector(),
        control_client=control,
        reader_factory=make_reader,
    )

    assert orchestrator.sync_heartbeat_once() == 1
    assert len(control.heartbeats) == 1
    assert control.heartbeats[0][0] == "worker-hb-01"

    orchestrator.process_once(now_monotonic=1.0)
    assert orchestrator.get_config_version("cam-r4") == 3
    assert len(created_readers) == 2
    assert created_readers[0].stopped is True
    assert created_readers[1].started is True
    assert created_readers[1].rtsp_url == "rtsp://mediamtx:8554/cam-r4-v2"


def test_heartbeat_failure_is_isolated_and_does_not_raise() -> None:
    orchestrator = MultiCameraOrchestrator(
        worker_id="worker-hb-err",
        camera_configs=[_cam_cfg("cam-r4", GateType.FOUR_WHEELER)],
        detector=_BatchRecordingDetector(),
        control_client=_FakeControlClient(fail_heartbeat=True),
        reader_factory=lambda cfg: _FakeReader(cfg.camera_id, cfg.rtsp_url or ""),
    )

    assert orchestrator.sync_heartbeat_once() == 0
    assert orchestrator.get_config_version("cam-r4") == 1


def test_rtsp_reader_marks_degraded_after_stall_timeout() -> None:
    reader = RtspFrameReader(
        camera_id="cam-watchdog",
        rtsp_url="rtsp://mediamtx:8554/cam-watchdog",
        stall_timeout_seconds=5.0,
    )
    reader._status = CameraStatus.ONLINE
    reader._last_frame_monotonic = 100.0
    reader._last_frame_utc = datetime.now(UTC)

    status_ok, _, _ = reader.health_snapshot(now_monotonic=103.0)
    status_stalled, _, _ = reader.health_snapshot(now_monotonic=106.0)
    assert status_ok == CameraStatus.ONLINE
    assert status_stalled == CameraStatus.DEGRADED


def test_auto_discover_adds_and_removes_cameras_dynamically() -> None:
    created_readers: dict[str, _FakeReader] = {}

    class _RosterControlClient:
        def __init__(self, initial: list[CameraConfig]) -> None:
            self.cameras = list(initial)

        def list_cameras(self) -> list[CameraConfig]:
            return list(self.cameras)

        def send_heartbeat(
            self,
            worker_id: str,
            cameras: Sequence[Mapping[str, Any]],
        ) -> list[dict[str, Any]]:
            del worker_id, cameras
            return []

        def fetch_camera_config(self, camera_id: str) -> CameraConfig:
            for cam in self.cameras:
                if cam.camera_id == camera_id:
                    return cam
            raise KeyError(camera_id)

        def close(self) -> None:
            return None

    cam1 = _cam_cfg("cam-1", GateType.FOUR_WHEELER)
    cam2 = _cam_cfg("cam-2", GateType.MOTORCYCLE)
    client = _RosterControlClient([cam1])

    def _factory(cfg: CameraConfig) -> _FakeReader:
        r = _FakeReader(cfg.camera_id, cfg.rtsp_url or "")
        created_readers[cfg.camera_id] = r
        return r

    orchestrator = MultiCameraOrchestrator(
        worker_id="worker-auto",
        camera_configs=[cam1],
        detector=_BatchRecordingDetector(),
        control_client=client,
        reader_factory=_factory,
        auto_discover=True,
    )
    orchestrator.start_readers()
    assert orchestrator.active_camera_ids() == {"cam-1"}

    # Add cam-2 on the backend API; next sync starts cam-2 automatically.
    client.cameras = [cam1, cam2]
    assert orchestrator.sync_heartbeat_once() == 1
    orchestrator.process_once(now_monotonic=1.0)
    assert orchestrator.active_camera_ids() == {"cam-1", "cam-2"}
    assert created_readers["cam-2"].started is True

    # Delete cam-1 on the backend API; next sync stops cam-1 automatically.
    client.cameras = [cam2]
    assert orchestrator.sync_heartbeat_once() == 1
    orchestrator.process_once(now_monotonic=2.0)
    assert orchestrator.active_camera_ids() == {"cam-2"}
    assert created_readers["cam-1"].stopped is True


def test_orchestrator_chunks_large_camera_bursts_by_max_batch_size() -> None:
    detector = _BatchRecordingDetector()
    configs = [_cam_cfg(f"cam-{i:02d}", GateType.MOTORCYCLE) for i in range(5)]
    readers: list[_FakeReader] = []

    def _make_reader(cfg: CameraConfig) -> _FakeReader:
        r = _FakeReader(cfg.camera_id, cfg.rtsp_url or "")
        r.push_frame(1.0)
        readers.append(r)
        return r

    orchestrator = MultiCameraOrchestrator(
        worker_id="worker-batch",
        camera_configs=configs,
        detector=detector,
        reader_factory=_make_reader,
        max_batch_size=2,
    )

    processed = orchestrator.process_once(now_monotonic=1.0)
    assert processed == 5
    assert detector.batch_sizes == [2, 2, 1]


def test_build_camera_filter_shards_32_cameras_with_zero_overlap() -> None:
    from detector_worker.main import build_camera_filter

    cameras = [
        _cam_cfg(
            f"cam-site-{i:02d}",
            GateType.MOTORCYCLE if i % 2 == 0 else GateType.FOUR_WHEELER,
        )
        for i in range(32)
    ]
    # Explicitly pin 1 camera to worker-0 regardless of CRC shard bucket.
    pinned = cameras[0].model_copy(update={"assigned_worker": "worker-0"})
    cameras[0] = pinned

    f0 = build_camera_filter(worker_id="worker-0", shard_index=0, shard_total=2)
    f1 = build_camera_filter(worker_id="worker-1", shard_index=1, shard_total=2)

    set0 = {c.camera_id for c in cameras if f0(c)}
    set1 = {c.camera_id for c in cameras if f1(c)}

    assert "cam-site-00" in set0
    assert "cam-site-00" not in set1
    assert set0.isdisjoint(set1)
    assert len(set0 | set1) == 32
