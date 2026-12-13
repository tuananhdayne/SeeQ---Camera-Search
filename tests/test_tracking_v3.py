"""V3 association, conservative cross-camera identities, and isolated output flow."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Boxes

from src.tracking import YOLOv8_ByteTrack_v3 as pipeline
from src.tracking import select_frames_v3 as selector
from src.tracking.osnet_reid import OSNetAINEncoder, OSNetPersonTracker
from src.tracking.reid_identity import link_identities, recording_interval, validate_topology
from tests.test_tracking_v2 import video_input as video_input


class FixedEncoder:
    sha256 = "test-model"

    def __init__(self, *args, **kwargs):
        self.features = [np.array([1.0, 0.0], dtype=np.float32)]
        self.calls = 0

    def encode_boxes(self, _frame, boxes, _confidences):
        self.calls += 1
        return [self.features[index % len(self.features)] for index in range(len(boxes))]


def detections(boxes):
    return Boxes(np.asarray(boxes, dtype=np.float32).reshape(-1, 6), (256, 256))


def test_reid_reactivates_lost_person_without_bbox_overlap():
    encoder = FixedEncoder()
    tracker = OSNetPersonTracker(encoder, buffer_frames=10)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    first = tracker.update(detections([[10, 10, 40, 110, 0.9, 0]]), img=frame)
    first_id = int(first[0, 4])
    for _ in range(3):
        assert tracker.update(detections([]), img=frame).size == 0
    returned = tracker.update(detections([[90, 10, 120, 110, 0.9, 0]]), img=frame)
    assert int(returned[0, 4]) == first_id


def test_appearance_prevents_iou_only_swap_between_two_people():
    encoder = FixedEncoder()
    encoder.features = [np.array([1, 0], dtype=np.float32), np.array([0, 1], dtype=np.float32)]
    tracker = OSNetPersonTracker(encoder)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    boxes = [[10, 10, 50, 110, 0.9, 0], [35, 10, 75, 110, 0.9, 0]]
    first = tracker.update(detections(boxes), img=frame)
    ids = {int(row[-1]): int(row[4]) for row in first}
    encoder.features.reverse()  # Different people occupy each other's previous position.
    second = tracker.update(detections(boxes), img=frame)
    assert {int(row[-1]): int(row[4]) for row in second} == {0: ids[1], 1: ids[0]}


def test_low_quality_detection_does_not_reuse_previous_embedding_as_new_sample():
    encoder = FixedEncoder()
    tracker = OSNetPersonTracker(encoder)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    tracker.update(detections([[10, 10, 50, 110, 0.9, 0]]), img=frame)
    encoder.features = [None]
    tracker.update(detections([[10, 10, 50, 110, 0.2, 0]]), img=frame)
    assert all(feature is None for feature in tracker.observation_features.values())


def test_osnet_preprocessing_batches_only_reliable_person_crops():
    class Backbone(torch.nn.Module):
        def forward(self, tensor):
            self.seen = tensor
            return torch.ones((len(tensor), 512))

    encoder = OSNetAINEncoder.__new__(OSNetAINEncoder)
    encoder.model, encoder.device, encoder.batch_size = Backbone(), torch.device("cpu"), 2
    encoder.min_width, encoder.min_height, encoder.min_conf = 24, 64, 0.35
    encoder.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    encoder.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    frame = np.zeros((128, 96, 3), dtype=np.uint8)
    frame[:, :, 2] = 255
    features = encoder.encode_boxes(frame, [[0, 0, 96, 128], [0, 0, 10, 20], [0, 0, 96, 128]], [0.9, 0.9, 0.1])
    assert features[1:] == [None, None]
    assert features[0].shape == (512,) and np.linalg.norm(features[0]) == pytest.approx(1)
    assert tuple(encoder.model.seen.shape) == (1, 3, 256, 128)
    assert float(encoder.model.seen[0, 0, 0, 0]) == pytest.approx((1 - 0.485) / 0.229)


def person(track_id, camera="a", video="v", start=0, end=1, recorded_at=None):
    return {
        "track_id": track_id,
        "camera_id": camera,
        "video_id": video,
        "object_type": "person",
        "start_time": start,
        "end_time": end,
        "recorded_at": recorded_at,
    }


def gallery(tracks, vectors=None):
    return {
        track["track_id"]: {"embedding": (vectors or {}).get(track["track_id"], [1, 0]), "sample_count": 5}
        for track in tracks
    }


def test_fragmented_tracklets_share_global_id_but_simultaneous_people_do_not():
    tracks = [person("first"), person("return", start=3, end=4), person("overlap", start=0.5, end=2)]
    mapping, links, _ = link_identities(tracks, gallery(tracks, {"overlap": [0, 1]}), run_id="r")
    assert mapping["first"] == mapping["return"]
    assert mapping["overlap"] != mapping["first"]
    assert len(links) == 1


def test_cross_camera_requires_opt_in_and_real_compatible_timestamps():
    tracks = [
        person("a", recorded_at="2026-10-07T10:00:00+07:00"),
        person("b", camera="b", video="w", recorded_at="2026-10-07T10:00:05+07:00"),
    ]
    features = gallery(tracks)
    mapping, _, _ = link_identities(tracks, features, run_id="r")
    assert mapping["a"] != mapping["b"]
    mapping, links, _ = link_identities(tracks, features, run_id="r", cross_camera=True)
    assert mapping["a"] == mapping["b"] and len(links) == 1
    tracks[1]["recorded_at"] = None
    mapping, links, candidates = link_identities(tracks, features, run_id="r", cross_camera=True)
    assert mapping["a"] != mapping["b"] and not links and candidates


def test_synthetic_or_different_recording_clocks_do_not_confirm_cross_camera_identity():
    tracks = [
        person("a", recorded_at="2026-10-07T10:00:00+07:00"),
        person("b", camera="b", video="w", recorded_at="2026-10-07T10:00:05"),
    ]
    mapping, _, _ = link_identities(tracks, gallery(tracks), run_id="r", cross_camera=True)
    assert mapping["a"] != mapping["b"]
    tracks[1]["start_time_is_synthetic"] = True
    assert recording_interval(tracks[1]) is None


def test_cross_camera_topology_direction_and_transition_time_are_enforced():
    tracks = [
        person("a", recorded_at="2026-10-07T10:00:00"),
        person("b", camera="b", video="w", recorded_at="2026-10-07T10:00:05"),
    ]
    topology = {"transitions": [{"from": "a", "to": "b", "min_seconds": 2, "max_seconds": 10}]}
    mapping, _, _ = link_identities(tracks, gallery(tracks), run_id="r", cross_camera=True, topology=topology)
    assert mapping["a"] == mapping["b"]
    topology["transitions"][0]["from"], topology["transitions"][0]["to"] = "b", "a"
    mapping, _, _ = link_identities(tracks, gallery(tracks), run_id="r", cross_camera=True, topology=topology)
    assert mapping["a"] != mapping["b"]


def test_overlapping_camera_views_require_explicit_pair():
    tracks = [
        person("a", recorded_at="2026-10-07T10:00:00"),
        person("b", camera="b", video="w", recorded_at="2026-10-07T10:00:00"),
    ]
    mapping, _, _ = link_identities(tracks, gallery(tracks), run_id="r", cross_camera=True)
    assert mapping["a"] != mapping["b"]
    mapping, _, _ = link_identities(
        tracks, gallery(tracks), run_id="r", cross_camera=True, topology={"overlapping_camera_pairs": [["a", "b"]]}
    )
    assert mapping["a"] == mapping["b"]


def test_ambiguous_lookalikes_are_not_merged():
    tracks = [person("a"), person("b"), person("c", start=3, end=4)]
    mapping, links, candidates = link_identities(tracks, gallery(tracks), run_id="r")
    assert len(set(mapping.values())) == 3 and not links
    assert candidates[-1]["reason"] == "ambiguous"


def test_vehicles_and_insufficient_reid_samples_are_not_appearance_linked():
    tracks = [person("a"), person("b", start=3, end=4), {**person("car"), "object_type": "vehicle"}]
    features = gallery(tracks)
    features["b"]["sample_count"] = 1
    mapping, _, _ = link_identities(tracks, features, run_id="r")
    assert mapping["a"] != mapping["b"] and mapping["car"] is None


@pytest.mark.parametrize("root", ["tracking", "tracking_v2", "tracking_v2/demo", "processed", "raw"])
def test_v3_output_cannot_overwrite_existing_flows(root):
    with pytest.raises(ValueError, match="separate"):
        pipeline.validate_output_root(
            (pipeline.REPO_ROOT / "data" / root).resolve(), pipeline.REPO_ROOT / "data/processed"
        )


def test_invalid_topology_fails_clearly():
    with pytest.raises(ValueError, match="lists"):
        validate_topology({"transitions": None})


@pytest.mark.parametrize("multi_camera", [False, True])
def test_v3_end_to_end_preserves_global_ids_and_horizontal_vehicle_crops(
    monkeypatch, video_input, tmp_path, multi_camera
):
    encoder = FixedEncoder()
    monkeypatch.setattr(pipeline, "OSNetAINEncoder", lambda *args, **kwargs: encoder)
    monkeypatch.setattr(pipeline, "OpenVINOOSNetAINEncoder", lambda *args, **kwargs: encoder)

    class Detector:
        names = pipeline.CLASS_NAMES

        def __init__(self, _model):
            pass

        def predict(self, frame, **kwargs):
            assert kwargs["classes"] == [0, 2]
            data = torch.tensor([[10, 10, 60, 120, 0.9, 0], [70, 10, 190, 70, 0.9, 2]])
            return [SimpleNamespace(boxes=Boxes(data, frame.shape[:2]))]

    monkeypatch.setattr(pipeline, "YOLO", Detector)
    input_root, _, metadata, record = video_input
    if multi_camera:
        first = {**record, "start_time": "2026-10-07T10:00:00+07:00"}
        second = {**record, "video_id": "video_b", "camera_id": "cam_b", "start_time": "2026-10-07T10:00:05+07:00"}
        metadata.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    output = tmp_path / "v3"
    pipeline.main(
        [
            "--input-root",
            str(input_root),
            "--metadata",
            str(metadata),
            "--output-root",
            str(output),
            "--classes",
            "0",
            "2",
            "--run-id",
            "test",
            "--reid-enabled",
            *(["--cross-camera"] if multi_camera else []),
        ]
    )
    selector.main(["--tracking-root", str(output), "--min-gap", "4"])

    def records(name):
        return [
            json.loads(line)
            for line in (output / "metadata" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]

    tracks, boxes, frames = records("tracks"), records("boxes"), records("frames")
    factor = 2 if multi_camera else 1
    assert len(tracks) == 2 * factor and len(boxes) == 12 * factor and len(frames) == 6 * factor
    assert encoder.calls == 6 * factor  # Six frames at 5 FPS; vehicles never go through the person encoder.
    assert all(track["analysis_fps"] == 5 and track["source_fps"] == 10 for track in tracks)
    if multi_camera:
        assert len({item["global_id"] for item in tracks if item["object_type"] == "person"}) == 1
        assert len(records("identity_links")) == 1
    assert all(box["timestamp"] == round((box["frame_id"] - 1) / 10, 3) for box in boxes)
    assert all(item["global_id"] is None for item in tracks if item["object_type"] == "vehicle")
    assert all(item["global_id"].startswith("test_person_") for item in tracks if item["object_type"] == "person")
    ids = {item["track_id"]: item["global_id"] for item in tracks}
    assert all(item["global_id"] == ids[item["track_id"]] for item in [*boxes, *frames])
    assert all((output / item["frame_path"]).is_file() for item in frames)
    for artifact in ("frames", "tracks"):
        assert (output / artifact / "persons").is_dir()
        assert (output / artifact / "vehicles").is_dir()
    for track in tracks:
        group = "persons" if track["object_type"] == "person" else "vehicles"
        assert Path(track["crop_dir"]).parts[:2] == ("tracks", group)
        assert Path(track["representative_crop"]).parts[:2] == ("tracks", group)
        assert (output / track["representative_crop"]).is_file()
    for item in frames:
        group = "persons" if item["object_type"] == "person" else "vehicles"
        assert Path(item["frame_path"]).parts[:2] == ("frames", group)
    for item in boxes:
        if "crop_path" in item:
            group = "persons" if item["object_type"] == "person" else "vehicles"
            assert Path(item["crop_path"]).parts[:2] == ("tracks", group)
            assert (output / item["crop_path"]).is_file()
    assert json.loads((output / "metadata/run.json").read_text())["status"] == "complete"
