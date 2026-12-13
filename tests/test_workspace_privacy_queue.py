from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.data.plate import PlateBlur
from src.models.workspace import WorkspaceAsset
from src.services.search import workspace_processing as processing
from src.services.search.processing_progress import BRANCH_STAGES, ProgressStore, resume_stages
from src.services.search.workspace_repository import WorkspaceRepository


def plate_scanner_stub():
    scanner = PlateBlur.__new__(PlateBlur)
    scanner.previous_gray = None
    scanner.boxes = []
    scanner.motion = []
    scanner.scan_boxes = []
    scanner.scan_motion = []
    scanner.scan_index = 0
    return scanner


def test_recovery_does_not_seed_library_before_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(processing, "get_settings", lambda: SimpleNamespace(job_backend="rq"))
    assert processing.recover_privacy_jobs(tmp_path) == 0
    assert processing.recover_processing_jobs(tmp_path) == 0
    assert not WorkspaceRepository(tmp_path).library_path.exists()


def test_rq_privacy_id_uses_supported_characters(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr(processing, "get_settings", lambda: SimpleNamespace(job_backend="rq"))
    queued = []
    monkeypatch.setattr(processing, "_enqueue_rq", lambda *args: queued.append(args))
    processing.enqueue_asset_privacy("asset-123", tmp_path, source)
    job_id = queued[0][-1]
    assert job_id.startswith("privacy-asset-123-")
    assert job_id.replace("-", "").isalnum()


def test_rq_tracking_id_uses_supported_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(processing, "get_settings", lambda: SimpleNamespace(job_backend="rq"))
    monkeypatch.setattr(processing, "release_processing_slot", lambda: None)
    queued = []
    monkeypatch.setattr(processing, "_enqueue_rq", lambda *args: queued.append(args))
    assert processing.enqueue_asset_processing("asset-123", tmp_path)
    assert queued[0][-1] == "tracking-asset-123"


def test_privacy_failure_is_raised_for_rq_retry(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    states = []
    monkeypatch.setattr(processing, "_set_privacy_state", lambda *args: states.append(args[2]) or True)
    monkeypatch.setattr(processing, "HEAD_MODEL", Path(tmp_path / "missing.onnx"))
    with pytest.raises(FileNotFoundError):
        processing._process_privacy_asset("asset-123", tmp_path, source)
    assert states == ["processing", "failed"]


def test_plate_scan_skips_frame_when_vehicle_detector_misses():
    class EmptyBoxes:
        xyxy = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.empty((0, 4))))

    scanner = plate_scanner_stub()
    scanner.vehicle = SimpleNamespace(predict=lambda *_args, **_kwargs: [SimpleNamespace(boxes=EmptyBoxes())])
    scanner.plate = SimpleNamespace(detect=lambda _frame: pytest.fail("Plate scan must be limited to vehicle ROIs"))
    scanner.detection_interval = 5
    scanner.full_frame_detection = False
    assert scanner.boxes_for_frame(np.zeros((20, 20, 3), dtype=np.uint8), 0) == []


def test_plate_scan_runs_inside_vehicle_roi():
    class VehicleBoxes:
        xyxy = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([[10, 10, 30, 30]])))

    seen_shapes = []
    scanner = plate_scanner_stub()
    scanner.vehicle = SimpleNamespace(predict=lambda *_args, **_kwargs: [SimpleNamespace(boxes=VehicleBoxes())])
    scanner.plate = SimpleNamespace(detect=lambda crop: seen_shapes.append(crop.shape[:2]) or [[3, 4, 12, 14]])
    scanner.detection_interval = 5
    scanner.full_frame_detection = False

    assert scanner.boxes_for_frame(np.zeros((40, 40, 3), dtype=np.uint8), 0) == [[11.0, 12.0, 20.0, 22.0]]
    assert seen_shapes == [(24, 24)]


def test_full_frame_plate_scan_skips_vehicle_model_and_obeys_interval():
    seen_shapes = []
    scanner = plate_scanner_stub()
    scanner.vehicle = SimpleNamespace(predict=lambda *_args, **_kwargs: pytest.fail("Vehicle model must not run"))
    scanner.plate = SimpleNamespace(detect=lambda frame: seen_shapes.append(frame.shape[:2]) or [[1, 2, 8, 9]])
    scanner.detection_interval = 3
    scanner.full_frame_detection = True
    frame = np.zeros((20, 20, 3), dtype=np.uint8)

    assert scanner.boxes_for_frame(frame, 0) == [[1, 2, 8, 9]]
    scanner.boxes_for_frame(frame, 1)
    assert scanner.boxes_for_frame(frame, 3) == [[1, 2, 8, 9]]
    assert seen_shapes == [(20, 20), (20, 20)]


def test_plate_keeps_moving_when_optical_flow_stalls(monkeypatch):
    scanner = plate_scanner_stub()
    scanner.plate = SimpleNamespace(detect=lambda _frame: [[1, 2, 8, 9]])
    scanner.detection_interval = 10
    scanner.full_frame_detection = True
    calls = 0

    def flow(_previous, _current, boxes):
        nonlocal calls
        calls += 1
        moved = [
            [value + 4 if index % 2 == 0 else value for index, value in enumerate(box)]
            if calls == 1 else box[:]
            for box in boxes
        ]
        return moved, [calls == 1] * len(boxes)

    monkeypatch.setattr("src.data.plate._move_boxes", flow)
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    scanner.boxes_for_frame(frame, 0)
    scanner.boxes_for_frame(frame, 1)
    assert scanner.boxes_for_frame(frame, 2) == [[9, 2, 16, 9]]


def test_plate_uses_scan_motion_when_flow_misses_sideways_movement(monkeypatch):
    scanner = plate_scanner_stub()
    detected = iter([[[20, 20, 40, 30]], [[10, 20, 30, 30]]])
    scanner.plate = SimpleNamespace(detect=lambda _frame: next(detected))
    scanner.detection_interval = 2
    scanner.full_frame_detection = True

    def no_confident_flow(_previous, _current, boxes):
        return [box[:] for box in boxes], [False] * len(boxes)

    monkeypatch.setattr("src.data.plate._move_boxes", no_confident_flow)
    frame = np.zeros((50, 50, 3), dtype=np.uint8)

    for index in range(3):
        scanner.boxes_for_frame(frame, index)
    assert scanner.boxes_for_frame(frame, 3) == [[5.0, 20, 25.0, 30]]


@pytest.mark.parametrize(("flow_reliable", "expected_x"), [(False, 18.0), (True, 14.0)])
def test_plate_uses_flow_confidence_before_carried_motion(monkeypatch, flow_reliable, expected_x):
    scanner = plate_scanner_stub()
    detected = iter([[[10, 10, 20, 20]], [[14, 10, 24, 20]]])
    scanner.plate = SimpleNamespace(detect=lambda _frame: next(detected))
    scanner.detection_interval = 2
    scanner.full_frame_detection = True
    calls = 0

    def flow(_previous, _current, boxes):
        nonlocal calls
        calls += 1
        moved = [
            [value + 4 if index % 2 == 0 else value for index, value in enumerate(box)]
            if calls == 1 else box[:]
            for box in boxes
        ]
        reliable = [True] * len(boxes) if calls == 1 else [flow_reliable] * len(boxes)
        return moved, reliable

    monkeypatch.setattr("src.data.plate._move_boxes", flow)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)

    scanner.boxes_for_frame(frame, 0)
    scanner.boxes_for_frame(frame, 1)
    scanner.boxes_for_frame(frame, 2)
    assert scanner.boxes_for_frame(frame, 3) == [[expected_x, 10, expected_x + 10, 20]]


@pytest.mark.parametrize("reserved", [False, True])
def test_recovery_preserves_indexed_vehicle_when_person_worker_is_interrupted(tmp_path, monkeypatch, reserved):
    repository = WorkspaceRepository(tmp_path)
    repository.add_asset(WorkspaceAsset(asset_id="asset-123", title="test.mp4", original_path="test.mp4",
        playback_path="test.mp4", width=640, height=480, duration_ms=1000, source_camera_id="camera",
        source_video_id="video", processing_status="partial", index_backend="qdrant"))
    store = ProgressStore(tmp_path, "asset-123")
    for key in ("upload", "prepare", "tracking", "selection", *BRANCH_STAGES["vehicle"]):
        store.update(key, 100, status="completed", force=True)
    if reserved:
        store.fail("person_attributes", TimeoutError("VLM offline"))
        store.reserve_resume(resume_stages("person_attributes"))
    else:
        store.update("person_attributes", 15, force=True)
    monkeypatch.setattr(processing, "get_settings", lambda: SimpleNamespace(job_backend="rq"))
    monkeypatch.setattr(processing, "_rq_status", lambda *args: "failed")
    assert processing.recover_processing_jobs(tmp_path) == 0
    assert repository.load().assets[0].processing_status == "partial"
    stages = {item["id"]: item["status"] for item in store.read()["stages"]}
    assert stages["person_attributes"] == "failed"
    assert all(stages[key] == "completed" for key in BRANCH_STAGES["vehicle"])
    assert store.completed("tracking")


def test_recovery_does_not_automatically_retry_a_terminal_partial_job(tmp_path, monkeypatch):
    repository = WorkspaceRepository(tmp_path)
    repository.add_asset(WorkspaceAsset(asset_id="asset-123", title="test.mp4", original_path="test.mp4",
        playback_path="test.mp4", width=640, height=480, duration_ms=1000, source_camera_id="camera",
        source_video_id="video", processing_status="partial", index_backend="qdrant"))
    ProgressStore(tmp_path, "asset-123").fail("person_attributes", TimeoutError("VLM offline"))
    monkeypatch.setattr(processing, "get_settings", lambda: SimpleNamespace(job_backend="rq"))
    monkeypatch.setattr(processing, "_enqueue_rq", lambda *args: pytest.fail("Terminal failed branch was requeued"))
    assert processing.recover_processing_jobs(tmp_path) == 0
