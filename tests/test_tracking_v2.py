"""Exercise v2 video/metadata exports and representative crops without model inference."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Boxes

from src.tracking import YOLOv8_ByteTrack_v2 as tracker
from src.tracking import select_frames_v2 as selector


@pytest.fixture
def video_input(tmp_path):
    input_root = tmp_path / "input"
    source = input_root / "videos" / "sample.avi"
    source.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (192, 128))
    assert writer.isOpened()
    try:
        for index in range(12):
            frame = np.zeros((128, 192, 3), dtype=np.uint8)
            frame[:, :, 0] = np.arange(192, dtype=np.uint8)
            frame[:, :, 1] = 40 + index * 10
            frame[:, :, 2] = np.arange(128, dtype=np.uint8)[:, None]
            writer.write(frame)
    finally:
        writer.release()
    metadata = input_root / "metadata" / "videos.jsonl"
    metadata.parent.mkdir()
    record = {
        "video_id": "video_a",
        "camera_id": "cam_a",
        "path": "videos/sample.avi",
        "fps": 10,
        "width": 192,
        "height": 128,
    }
    metadata.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return input_root, source, metadata, record


def install_model_stub(monkeypatch, detections):
    instances = []

    class FakeYOLO:
        names = tracker.CLASS_NAMES

        def __init__(self, _model):
            self.calls = []
            instances.append(self)

        def track(self, frame, **kwargs):
            index = len(self.calls)
            self.calls.append(kwargs)
            rows = np.asarray(detections(index), dtype=np.float32).reshape(-1, 7)
            return [SimpleNamespace(boxes=Boxes(torch.from_numpy(rows), frame.shape[:2]))]

    monkeypatch.setattr(tracker, "YOLO", FakeYOLO)
    return instances


def run_tracking(video_input, tmp_path, extra=()):
    input_root, _, metadata, _ = video_input
    output_root = tmp_path / "output"
    tracker.main(
        [
            "--input-root",
            str(input_root),
            "--metadata",
            str(metadata),
            "--output-root",
            str(output_root),
            "--crop-every",
            "3",
            *extra,
        ]
    )
    return output_root


def read_records(output_root, name):
    return [
        json.loads(line)
        for line in (output_root / "metadata" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_all_six_classes_export_with_correct_frame_timing_and_source_crops(monkeypatch, video_input, tmp_path):
    instances = install_model_stub(
        monkeypatch,
        lambda _: [[-2, 10, 250, 80, index + 1, 0.9, cls] for index, cls in enumerate(tracker.DEFAULT_CLASSES)],
    )
    output = run_tracking(video_input, tmp_path)
    tracks, boxes = read_records(output, "tracks"), read_records(output, "boxes")
    assert {t["object_class"] for t in tracks} == set(tracker.CLASS_NAMES.values())
    assert sum(t["object_type"] == "person" for t in tracks) == 1
    assert sum(t["object_type"] == "vehicle" for t in tracks) == 5
    assert len(boxes) == 72
    assert all(t["start_time"] == 0 and t["end_time"] == 1.1 for t in tracks)
    assert all(b["timestamp"] == round((b["frame_id"] - 1) / 10, 3) for b in boxes)
    assert all(b["bbox"] == [0, 10, 192, 80] for b in boxes)
    assert all(
        call["classes"] == [0, 1, 2, 3, 5, 7] and call["persist"] and call["tracker"] == "bytetrack.yaml"
        for call in instances[0].calls
    )
    assert [b["frame_id"] for b in boxes if b["bytetrack_id"] == 1 and "crop_path" in b] == [1, 4, 7, 10]
    cap = cv2.VideoCapture(str(video_input[1]))
    try:
        ok, frame = cap.read()
        assert ok
    finally:
        cap.release()
    ok, encoded = cv2.imencode(".jpg", frame[10:80, 0:192])
    assert ok
    saved = cv2.imread(str(output / tracks[0]["representative_crop"]))
    assert np.array_equal(saved, cv2.imdecode(encoded, cv2.IMREAD_COLOR))


def test_selector_keeps_horizontal_vehicle_and_rejects_short_person(monkeypatch, video_input, tmp_path):
    install_model_stub(
        monkeypatch,
        lambda _: [
            [10, 10, 150, 70, 1, 0.9, 2],
            [10, 10, 70, 80, 2, 0.9, 0],
        ],
    )
    output = run_tracking(video_input, tmp_path)
    selector.main(["--tracking-root", str(output), "--min-gap", "4"])
    frames = read_records(output, "frames")
    assert len(read_records(output, "tracks")) == 2  # Selection never removes tracking records.
    assert len(frames) == 3
    assert all(f["object_type"] == "vehicle" and f["object_class"] == "car" for f in frames)
    assert all((output / f["frame_path"]).is_file() for f in frames)
    selected_ids = sorted(f["frame_id"] for f in frames)
    assert all(right - left >= 4 for left, right in zip(selected_ids, selected_ids[1:]))


def test_class_changes_keep_observation_labels_and_exclude_mixed_track(monkeypatch, video_input, tmp_path):
    install_model_stub(
        monkeypatch,
        lambda index: [
            [10, 10, 150, 70, 1, 0.8, 7 if index == 0 else 2],
            [10, 10, 70, 120, 2, 0.9, 0 if index == 0 else 2],
        ],
    )
    output = run_tracking(video_input, tmp_path)
    tracks = {t["bytetrack_id"]: t for t in read_records(output, "tracks")}
    assert tracks[1]["object_class"] == "car"
    assert tracks[1]["class_observations"] == {"car": 11, "truck": 1}
    assert tracks[1]["class_changed"] and not tracks[1]["mixed_object_types"]
    assert tracks[2]["mixed_object_types"]
    assert read_records(output, "boxes")[0]["object_class"] == "truck"
    selector.main(["--tracking-root", str(output), "--min-gap", "4"])
    assert {f["track_id"] for f in read_records(output, "frames")} == {tracks[1]["track_id"]}


def test_each_video_uses_fresh_tracker_and_different_export_ids(monkeypatch, video_input, tmp_path):
    instances = install_model_stub(monkeypatch, lambda _: [[10, 10, 150, 70, 1, 0.9, 2]])
    _, _, metadata, record = video_input
    second = {**record, "video_id": "video_b"}
    metadata.write_text(json.dumps(record) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    output = run_tracking(video_input, tmp_path, ["--max-frames", "2"])
    tracks = read_records(output, "tracks")
    assert len(instances) == 2 and all(len(model.calls) == 2 for model in instances)
    assert len({t["track_id"] for t in tracks}) == 2
    assert len({t["crop_dir"] for t in tracks}) == 2
    assert all(t["start_frame"] == 1 and t["end_frame"] == 2 for t in tracks)


def test_selected_video_ignores_missing_unselected_source_and_snapshots_only_selection(
    monkeypatch, video_input, tmp_path
):
    install_model_stub(monkeypatch, lambda _: [])
    _, source, metadata, record = video_input
    missing = {**record, "video_id": "missing", "path": "videos/missing.avi"}
    metadata.write_text(json.dumps(missing) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    output = run_tracking(video_input, tmp_path, [str(source), "--max-frames", "1"])
    assert read_records(output, "videos") == [record]
    selector.main(["--tracking-root", str(output)])
    assert read_records(output, "frames") == []


@pytest.mark.parametrize("root", ["tracking", "tracking/demo", "processed", "raw", "."])
def test_output_override_cannot_overwrite_v1_or_source_data(root):
    with pytest.raises(ValueError, match="must be separate"):
        tracker.validate_output_root(tracker.REPO_ROOT / "data" / root, tracker.REPO_ROOT / "data/processed/demo")
