"""YOLOv8n vehicle ROIs and YOLOX licence-plate boxes for privacy video."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PLATE_MODEL = Path(__file__).resolve().parents[2] / "data/models/plate_yolox_tiny_640.onnx"
PLATE_SHA256 = "e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9"
PLATE_MODEL_URL = (
    "https://huggingface.co/faisalthaheem/open-lpr-models/resolve/"
    "detector-2026.10.1/onnx/plate_yolox_tiny_640.onnx"
)


def check_plate_model(path: Path = PLATE_MODEL) -> Path:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != PLATE_SHA256:
            raise ValueError("Plate detector checksum does not match the pinned model")
    return path


def _nms(boxes: list[list[float]], scores: list[float]) -> list[list[float]]:
    if not boxes:
        return []
    xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes]
    selected = cv2.dnn.NMSBoxes(xywh, scores, 0.3, 0.45)
    return [boxes[int(index)] for index in np.asarray(selected).reshape(-1)]


def _overlaps(box: list[float], old: list[float]) -> bool:
    width = max(0, min(box[2], old[2]) - max(box[0], old[0]))
    height = max(0, min(box[3], old[3]) - max(box[1], old[1]))
    return width * height > 0.2 * min((box[2] - box[0]) * (box[3] - box[1]),
                                      (old[2] - old[0]) * (old[3] - old[1]))


class PlateDetector:
    def __init__(self, path: Path = PLATE_MODEL):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, image: np.ndarray) -> list[list[float]]:
        height, width = image.shape[:2]
        scale = min(640 / width, 640 / height)
        resized_width, resized_height = round(width * scale), round(height * scale)
        pad_x, pad_y = round((640 - resized_width) / 2), round((640 - resized_height) / 2)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = cv2.resize(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (resized_width, resized_height)
        )
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        raw = self.session.run(None, {self.input_name: blob})[0][0]
        if raw.shape != (8400, 6):
            raise ValueError(f"Unexpected YOLOX plate output shape: {raw.shape}")
        scores = raw[:, 4] * raw[:, 5]
        selected = raw[scores >= 0.3]
        boxes, box_scores = [], []
        for cx, cy, box_width, box_height, object_score, class_score in selected:
            x1 = max(0.0, (float(cx - box_width / 2) - pad_x) / scale)
            y1 = max(0.0, (float(cy - box_height / 2) - pad_y) / scale)
            x2 = min(float(width), (float(cx + box_width / 2) - pad_x) / scale)
            y2 = min(float(height), (float(cy + box_height / 2) - pad_y) / scale)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                box_scores.append(float(object_score * class_score))
        return _nms(boxes, box_scores)


def _move_boxes(
    previous: np.ndarray, current: np.ndarray, boxes: list[list[float]]
) -> tuple[list[list[float]], list[bool]]:
    height, width = current.shape
    moved = []
    reliable = []
    for x1, y1, x2, y2 in boxes:
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        points = (
            cv2.goodFeaturesToTrack(previous[top:bottom, left:right], 20, 0.01, 2)
            if right - left >= 3 and bottom - top >= 3 else None
        )
        dx = dy = 0.0
        flow_reliable = False
        if points is not None:
            points += np.array([left, top], dtype=np.float32)
            next_points, valid, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
            if next_points is not None and valid is not None:
                valid_tracks = valid[:, 0] == 1
                delta = (next_points[valid_tracks] - points[valid_tracks]).reshape(-1, 2)
                if len(delta):
                    median = np.median(delta, axis=0)
                    dx, dy = median.tolist()
                    spread = np.median(np.linalg.norm(delta - median, axis=1))
                    required_tracks = max(3, math.ceil(len(points) * 0.25))
                    # Trust even zero motion only when enough LK tracks agree.
                    flow_reliable = len(delta) >= required_tracks and spread <= 2.0
        moved.append([max(0.0, x1 + dx), max(0.0, y1 + dy), min(float(width), x2 + dx), min(float(height), y2 + dy)])
        reliable.append(flow_reliable)
    return moved, reliable


class PlateBlur:
    """Detect plates periodically and follow their boxes between detections."""

    def __init__(self, yolo_model: Path, detection_interval: int = 5, full_frame_detection: bool = False):
        if detection_interval < 1:
            raise ValueError("Plate detection interval must be at least 1")
        check_plate_model()
        self.detection_interval = detection_interval
        self.full_frame_detection = full_frame_detection
        if full_frame_detection:
            self.vehicle = None
        else:
            from ultralytics import YOLO

            self.vehicle = YOLO(str(yolo_model))
        self.plate = PlateDetector()
        self.previous_gray: np.ndarray | None = None
        self.boxes: list[list[float]] = []
        self.motion: list[tuple[float, float]] = []
        self.scan_boxes: list[list[float]] = []
        self.scan_motion: list[tuple[float, float]] = []
        self.scan_index = 0

    def boxes_for_frame(self, frame: np.ndarray, frame_index: int, gray: np.ndarray | None = None) -> list[list[float]]:
        if gray is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame_index % self.detection_interval == 0:
            tracked = self.boxes
            tracked_motion = self.motion
            previous_scan = self.scan_boxes
            elapsed = frame_index - self.scan_index
            self.boxes = []
            self.motion = []
            if self.full_frame_detection:
                self.boxes = self.plate.detect(frame)
            else:
                result = self.vehicle.predict(
                    frame, classes=[2, 3, 5, 7], conf=0.25, imgsz=640, device="cpu", verbose=False
                )[0]
                height, width = frame.shape[:2]
                for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
                    pad_x, pad_y = (x2 - x1) * 0.1, (y2 - y1) * 0.1
                    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
                    right, bottom = min(width, math.ceil(x2 + pad_x)), min(height, math.ceil(y2 + pad_y))
                    if right - left < 8 or bottom - top < 8:
                        continue
                    self.boxes.extend(
                        [[a + left, b + top, c + left, d + top]
                         for a, b, c, d in self.plate.detect(frame[top:bottom, left:right])]
                    )
                self.boxes = _nms(self.boxes, [1.0] * len(self.boxes))
            self.scan_motion = []
            for box in self.boxes:
                match = next((index for index, old in enumerate(tracked)
                              if _overlaps(box, old)), None)
                self.motion.append(
                    tracked_motion[match] if match is not None and match < len(tracked_motion) else (0.0, 0.0)
                )
                if match is not None and match < len(previous_scan) and elapsed > 0:
                    anchor = previous_scan[match]
                    self.scan_motion.append(((box[0] - anchor[0]) / elapsed, (box[1] - anchor[1]) / elapsed))
                else:
                    self.scan_motion.append((0.0, 0.0))
            self.scan_boxes = [box[:] for box in self.boxes]
            self.scan_index = frame_index
        elif self.previous_gray is not None:
            moved, flow_reliable = _move_boxes(self.previous_gray, gray, self.boxes)
            previous_motion = self.motion
            scan_motion = self.scan_motion
            motion = []
            for index, (old, box) in enumerate(zip(self.boxes, moved)):
                dx, dy = box[0] - old[0], box[1] - old[1]
                old_dx, old_dy = previous_motion[index] if index < len(previous_motion) else (0.0, 0.0)
                scan_dx, scan_dy = scan_motion[index] if index < len(scan_motion) else (0.0, 0.0)
                expected_dx = scan_dx if abs(scan_dx) > 2 else old_dx
                expected_dy = scan_dy if abs(scan_dy) > 2 else old_dy
                if not flow_reliable[index]:
                    if abs(expected_dx) > 2 and abs(dx - expected_dx) > max(3, abs(expected_dx) * 0.5):
                        dx = expected_dx
                    if abs(expected_dy) > 2 and abs(dy - expected_dy) > max(3, abs(expected_dy) * 0.5):
                        dy = expected_dy
                if dx != box[0] - old[0] or dy != box[1] - old[1]:
                    box[:] = [max(0.0, old[0] + dx), max(0.0, old[1] + dy),
                              min(float(frame.shape[1]), old[2] + dx), min(float(frame.shape[0]), old[3] + dy)]
                motion.append((dx, dy))
            self.boxes = moved
            self.motion = motion
        self.previous_gray = gray
        return self.boxes
