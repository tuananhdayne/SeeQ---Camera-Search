"""Sampling preserves source time and video length; ReID sessions end per video."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from ultralytics.engine.results import Boxes

from src.tracking import YOLOv8_ByteTrack_v3 as pipeline
from src.tracking import select_frames_v3 as selector
from src.tracking.workspace import TrackingOptions
from tests.test_tracking_v2 import video_input as video_input


def install_models(monkeypatch, sessions):
    class Encoder:
        sha256 = "test-weight"

        def __init__(self, *args, **kwargs):
            self.closed = False
            sessions.append(self)

        def encode_boxes(self, frame, boxes, confidences):
            assert not self.closed
            return [np.array([1, 0], dtype=np.float32) for _ in boxes]

        def close(self):
            self.closed = True

    class Detector:
        names = pipeline.CLASS_NAMES

        def __init__(self, weights):
            pass

        def predict(self, frame, **kwargs):
            data = np.array([[10, 10, 60, 120, 0.9, 0], [70, 10, 190, 70, 0.9, 2]], dtype=np.float32)
            return [SimpleNamespace(boxes=Boxes(data, frame.shape[:2]))]

    monkeypatch.setattr(pipeline, "YOLO", Detector)
    monkeypatch.setattr(pipeline, "OpenVINOOSNetAINEncoder", Encoder)


@pytest.mark.parametrize("fps, expected_frames", [(4, [1, 4, 6, 9, 11]), (5, [1, 3, 5, 7, 9, 11])])
def test_sampling_keeps_fractional_rate_original_ids_and_all_source_video_frames(
    video_input, tmp_path, monkeypatch, fps, expected_frames,
):
    input_root, source, _, record = video_input
    sessions = []
    install_models(monkeypatch, sessions)
    output = tmp_path / "sampling"
    options = TrackingOptions(model=pipeline.LOCAL_MODEL, reid_model=tmp_path / "unused.pth",
                              reid_enabled=True, reid_backend="openvino", tracking_fps=fps, classes=[0, 2], run_id="sampling")
    tracks = pipeline.run_tracking([(record, source)], input_root, output, options)
    boxes = [json.loads(line) for line in (output / "metadata/boxes.jsonl").read_text().splitlines()]
    assert sorted({box["frame_id"] for box in boxes}) == expected_frames
    assert all(box["timestamp"] == round((box["frame_id"] - 1) / 10, 3) for box in boxes)
    assert {track["object_class"] for track in tracks} == {"person", "car"}
    assert all(track["source_fps"] == 10 and track["analysis_fps"] == fps for track in tracks)
    capture = cv2.VideoCapture(str(output / "videos" / f"{record['video_id']}.mp4"))
    try:
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 12
        assert capture.get(cv2.CAP_PROP_FPS) == 10
    finally:
        capture.release()
    assert len(sessions) == 1 and sessions[0].closed
    chosen = selector.select_run(output, SimpleNamespace(max_frames=3, min_width=48, person_min_height=96,
                                                        vehicle_min_height=48, min_area_ratio=0.005,
                                                        min_candidates=5, min_gap=4), input_root)
    assert {frame["object_class"] for frame in chosen} == {"person", "car"}


def test_each_video_gets_a_new_reid_session(video_input, tmp_path, monkeypatch):
    input_root, source, _, record = video_input
    sessions = []
    install_models(monkeypatch, sessions)
    second = {**record, "video_id": "second"}
    options = TrackingOptions(model=pipeline.LOCAL_MODEL, reid_model=tmp_path / "unused.pth",
                              reid_enabled=True, reid_backend="openvino", tracking_fps=4, classes=[0, 2], run_id="sessions")
    pipeline.run_tracking([(record, source), (second, source)], input_root, tmp_path / "sessions", options)
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert all(session.closed for session in sessions)


def test_reid_is_released_when_tracking_fails(video_input, tmp_path, monkeypatch):
    input_root, source, _, record = video_input
    sessions = []
    install_models(monkeypatch, sessions)
    monkeypatch.setattr(pipeline, "process_video", lambda *args: (_ for _ in ()).throw(RuntimeError("decode failed")))
    options = TrackingOptions(model=pipeline.LOCAL_MODEL, reid_model=tmp_path / "unused.pth",
                              reid_enabled=True, reid_backend="openvino", classes=[0], run_id="failure")
    with pytest.raises(RuntimeError, match="decode failed"):
        pipeline.run_tracking([(record, source)], input_root, tmp_path / "failed", options)
    assert len(sessions) == 1 and sessions[0].closed


@pytest.mark.parametrize("fps, person_buffer, vehicle_buffer", [(10, 36, 12), (5, 18, 6)])
def test_tracker_lost_buffers_preserve_real_time_when_sampling(monkeypatch, fps, person_buffer, vehicle_buffer):
    sessions = []
    install_models(monkeypatch, sessions)
    model = pipeline.YOLO(None)
    options = TrackingOptions(model=pipeline.LOCAL_MODEL, reid_model=pipeline.DEFAULT_WEIGHTS,
                              classes=[0, 2], tracking_fps=fps)
    bank = pipeline.TrackerBank(model, pipeline.OpenVINOOSNetAINEncoder(None), options, source_fps=25)
    assert bank.trackers[0].max_frames_lost == person_buffer
    assert bank.trackers[2].max_frames_lost == vehicle_buffer


def test_sparse_crop_selection_keeps_two_endpoint_frames_instead_of_one_middle():
    from src.tracking.select_frames import choose_candidates

    frames = [{"frame_id": 94, "quality_score": 0.5}, {"frame_id": 96, "quality_score": 0.57},
              {"frame_id": 106, "quality_score": 0.51}]
    assert [frame["frame_id"] for frame in choose_candidates(frames, 3, 12)] == [96]
    selected = choose_candidates(frames, 3, 12, prefer_coverage=True)
    assert {frame["frame_id"] for frame in selected} == {94, 106}


def test_disabled_reid_tracks_people_and_vehicles_without_loading_osnet(video_input, tmp_path, monkeypatch):
    input_root, source, _, record = video_input
    install_models(monkeypatch, [])

    def forbidden(*args, **kwargs):
        pytest.fail("Disabled ReID tried to initialize OSNet")

    monkeypatch.setattr(pipeline, "OpenVINOOSNetAINEncoder", forbidden)
    monkeypatch.setattr(pipeline, "OSNetAINEncoder", forbidden)
    output = tmp_path / "no-reid"
    options = TrackingOptions(model=pipeline.LOCAL_MODEL, reid_model=tmp_path / "missing.pth",
                              reid_openvino_model=tmp_path / "missing.xml", classes=[0, 2], run_id="no_reid")
    second = {**record, "video_id": "second"}
    tracks = pipeline.run_tracking([(record, source), (second, source)], input_root, output, options)
    assert {track["object_class"] for track in tracks} == {"person", "car"}
    assert all(track["tracker_backend"] == "bytetrack" and track["reid_sample_count"] == 0 for track in tracks)
    assert len({track["global_id"] for track in tracks if track["object_type"] == "person"}) == 2
    for artifact in ("embeddings", "identity_links", "reid_candidates"):
        assert (output / "metadata" / f"{artifact}.jsonl").read_text() == ""
    boxes = [json.loads(line) for line in (output / "metadata/boxes.jsonl").read_text().splitlines()]
    assert len(boxes) == 24 and not any(box["reid_observed"] for box in boxes)
    run = json.loads((output / "metadata/run.json").read_text())
    assert run["status"] == "complete" and run["reid_sha256"] is None
    assert run["options"]["reid_enabled"] is False


def test_cli_reid_default_and_explicit_override(monkeypatch):
    from src.config import get_settings

    for enabled in (False, True):
        monkeypatch.setenv("TRACKING_REID_ENABLED", str(enabled).lower())
        get_settings.cache_clear()
        try:
            assert pipeline.parse_args([]).reid_enabled is enabled
            assert pipeline.parse_args(["--reid-enabled"]).reid_enabled is True
            assert pipeline.parse_args(["--no-reid-enabled"]).reid_enabled is False
        finally:
            get_settings.cache_clear()
    with pytest.raises(SystemExit):
        pipeline.parse_args(["--cross-camera", "--no-reid-enabled"])
