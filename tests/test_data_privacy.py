"""Checks that pixelation covers full head regions in video frames."""

import threading
from types import SimpleNamespace

import cv2
import numpy as np

from src.data import privacy_worker
from src.data.head import HeadDetector
from src.data.plate import _move_boxes
from src.data.privacy import pixelate_faces
from src.data.privacy_worker import (
    MAX_OPTICAL_FLOW_FEATURES,
    _backfill_plates,
    _follow_heads,
    _new_plates,
    _retain_missed_heads,
)


class StubDetector:
    def __init__(self, boxes):
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.seen_shape = None

    def detect(self, frame):
        self.seen_shape = frame.shape
        return self.boxes


def test_pixelation_covers_expanded_head_around_face_in_lower_half_of_full_frame():
    original = np.arange(100 * 80 * 3, dtype=np.uint32).reshape(100, 80, 3).astype(np.uint8)
    frame = original.copy()
    detector = StubDetector([[20, 70, 40, 90]])

    count = pixelate_faces(frame, detector, block_size=8, margin=0.2)

    outside_head = np.ones((100, 80), dtype=bool)
    outside_head[54:98, 7:53] = False
    assert detector.seen_shape == original.shape
    assert count == 1
    assert np.array_equal(frame[outside_head], original[outside_head])
    assert np.any(frame[70:90, 20:40] != original[70:90, 20:40])


def test_frame_is_unchanged_when_no_face_is_detected():
    original = np.arange(30 * 40 * 3, dtype=np.uint32).reshape(30, 40, 3).astype(np.uint8)
    frame = original.copy()

    assert pixelate_faces(frame, StubDetector([])) == 0
    assert np.array_equal(frame, original)


def test_optical_flow_moves_head_box_between_detection_frames():
    previous = np.random.default_rng(4).integers(0, 256, (120, 120), dtype=np.uint8)
    current = cv2.warpAffine(previous, np.float32([[1, 0, 4], [0, 1, 3]]), (120, 120))

    moved_boxes, reliable = _move_boxes(previous, current, [[20, 20, 60, 60]])

    assert np.allclose(moved_boxes[0], [24, 23, 64, 63], atol=1.5)
    assert reliable == [True]

    stationary_boxes, stationary_reliable = _move_boxes(previous, previous, [[20, 20, 60, 60]])

    assert np.allclose(stationary_boxes[0], [20, 20, 60, 60])
    assert stationary_reliable == [True]


def test_scrfd_keeps_head_for_one_missed_scan_and_ignores_unreliable_flow(monkeypatch):
    first = [[20, 20, 60, 60]]
    heads, ages = _retain_missed_heads([], first, [0])
    assert heads == first and ages == [1]
    assert _retain_missed_heads([], heads, ages) == ([], [])
    assert _retain_missed_heads([[22, 20, 62, 60]], first, [0]) == ([[22, 20, 62, 60]], [0])

    points = np.array([[[25, 25]], [[35, 25]], [[25, 35]], [[35, 35]]], dtype=np.float32)
    requested = []

    def features(_image, max_corners, *_args):
        requested.append(max_corners)
        return points.copy()

    monkeypatch.setattr(cv2, "goodFeaturesToTrack", features)
    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", lambda _a, _b, found, _c:
                        (found + 50, np.zeros((len(found), 1), dtype=np.uint8), None))
    image = np.zeros((120, 120), dtype=np.uint8)
    assert _follow_heads(image, image, first) == first
    assert requested == [MAX_OPTICAL_FLOW_FEATURES]


def test_follow_heads_tracks_reliable_motion():
    previous = np.random.default_rng(5).integers(0, 256, (120, 120), dtype=np.uint8)
    current = cv2.warpAffine(previous, np.float32([[1, 0, 4], [0, 1, 3]]), (120, 120))

    moved = _follow_heads(previous, current, [[20, 20, 60, 60]])

    assert np.allclose(moved[0], [24, 23, 64, 63], atol=1.5)


def test_new_plate_is_backfilled_before_its_first_detection():
    texture = np.random.default_rng(7).integers(0, 256, (120, 120), dtype=np.uint8)
    pending = [
        {"frame": cv2.cvtColor(cv2.warpAffine(texture, np.float32([[1, 0, 3 * index], [0, 1, 0]]),
                                                    (120, 120)), cv2.COLOR_GRAY2BGR),
         "plates": []}
        for index in range(4)
    ]
    pending[-1]["plates"] = [[29, 20, 69, 60]]

    _backfill_plates(pending, pending[-1]["plates"])

    assert np.allclose(pending[0]["plates"][0], [20, 20, 60, 60], atol=1.5)
    assert np.allclose(pending[1]["plates"][0], [23, 20, 63, 60], atol=1.5)
    assert np.allclose(pending[2]["plates"][0], [26, 20, 66, 60], atol=1.5)


def test_backfill_only_starts_for_plates_not_already_tracked():
    assert _new_plates([[2, 2, 12, 12], [50, 50, 60, 60]], [[0, 0, 10, 10]]) == [[50, 50, 60, 60]]


def test_head_detector_maps_model_box_to_source_frame():
    detector = HeadDetector.__new__(HeadDetector)
    detector.size = 64
    detector.threshold = 0.2
    detector.input_name = "images"

    class Session:
        def run(self, _outputs, _inputs):
            return [np.array([[[32], [16], [16], [8], [0.9]]], dtype=np.float32)]

    detector.session = Session()

    boxes = detector.detect(np.zeros((60, 120, 3), dtype=np.uint8))

    assert len(boxes) == 1
    assert np.allclose(boxes[0], [45, 22.5, 75, 37.5], atol=0.1)


def test_evidence_image_uses_head_and_full_frame_plate_models(tmp_path, monkeypatch):
    source = tmp_path / "evidence.jpg"
    assert cv2.imwrite(str(source), np.zeros((80, 80, 3), dtype=np.uint8))
    head_model, face_model, plate_model = tmp_path / "head.onnx", tmp_path / "scrfd.onnx", tmp_path / "plate.onnx"
    head_model.touch()
    face_model.touch()
    plate_model.touch()
    monkeypatch.setattr(privacy_worker, "HEAD_MODEL", head_model)
    monkeypatch.setattr(privacy_worker, "SCRFD_MODEL", face_model)
    monkeypatch.setattr(privacy_worker, "PLATE_MODEL", plate_model)
    monkeypatch.setattr(privacy_worker, "_image_detectors", threading.local())
    monkeypatch.setattr(privacy_worker, "_image_plate", None)
    monkeypatch.setattr(privacy_worker, "HeadDetector", lambda model, **kwargs:
                        SimpleNamespace(detect=lambda image: [[10, 10, 30, 30]]))
    monkeypatch.setattr(privacy_worker, "SCRFDDetector", lambda model, **kwargs:
                        SimpleNamespace(detect=lambda image: [[12, 12, 25, 25]]))
    seen = []

    def plate_factory(_model, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(boxes_for_frame=lambda image, frame: [[50, 50, 70, 65]])

    monkeypatch.setattr(privacy_worker, "PlateBlur", plate_factory)
    monkeypatch.setattr(privacy_worker, "get_settings", lambda: SimpleNamespace(tracking_yolo_model=tmp_path / "unused.pt"))
    monkeypatch.setattr(privacy_worker, "pixelate_boxes", lambda image, boxes, *_args: seen.append(boxes))
    monkeypatch.setattr(privacy_worker, "pixelate_heads_from_faces", lambda image, boxes, *_args: seen.append(("faces", boxes)))

    result = privacy_worker.blurred_image(source, tmp_path)

    assert result.is_file()
    assert result.name.endswith("-scrfd-v1.jpg")
    assert seen == [{"full_frame_detection": True}, [[50, 50, 70, 65]], [[10, 10, 30, 30]],
                    ("faces", [[12, 12, 25, 25]])]
    privacy_worker.blur_image_for_storage(source, tmp_path)
    assert privacy_worker.cached_blurred_image(source, tmp_path).is_file()
