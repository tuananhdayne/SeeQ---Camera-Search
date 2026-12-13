"""Detect faces with SCRFD and pixelate the surrounding head regions."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip"
MODEL_SHA256 = "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9"
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "data/models/scrfd_2.5g.onnx"


class SCRFDDetector:
    """Run only the SCRFD face detector, without face recognition."""

    def __init__(self, model: Path, input_size: int = 960, threshold: float = 0.3, threads: int = 2):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.outputs = [output.name for output in self.session.get_outputs()]
        layouts = {6: (3, 2), 9: (3, 2), 10: (5, 1), 15: (5, 1)}
        if len(self.outputs) not in layouts:
            raise ValueError("Expected a SCRFD detector with 6, 9, 10 or 15 outputs")
        self.levels, self.anchors = layouts[len(self.outputs)]
        self.strides = (8, 16, 32, 64, 128)[: self.levels]
        shape = self.input.shape
        self.dynamic = not all(isinstance(x, int) for x in shape[2:4])
        self.size = (input_size, input_size) if self.dynamic else (shape[3], shape[2])
        self.threshold = threshold
        self.centers: dict[tuple[int, int, int], np.ndarray] = {}

    def detect(self, image: np.ndarray) -> np.ndarray:
        """Return face boxes in xyxy coordinates for the entire input image."""
        height, width = image.shape[:2]
        model_width, model_height = self.size
        scale = min(model_width / width, model_height / height)
        scaled_width, scaled_height = max(1, int(width * scale)), max(1, int(height * scale))
        if self.dynamic:
            model_width = math.ceil(scaled_width / 32) * 32
            model_height = math.ceil(scaled_height / 32) * 32
        padded = np.zeros((model_height, model_width, 3), dtype=np.uint8)
        padded[:scaled_height, :scaled_width] = cv2.resize(image, (scaled_width, scaled_height))
        blob = cv2.dnn.blobFromImage(padded, 1 / 128.0, (model_width, model_height), (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(self.outputs, {self.input.name: blob})
        boxes, confidences = [], []
        for level, stride in enumerate(self.strides):
            scores = outputs[level].reshape(-1)
            distances = outputs[level + self.levels].reshape(-1, 4) * stride
            key = (model_width, model_height, stride)
            if key not in self.centers:
                rows, columns = np.mgrid[: model_height // stride, : model_width // stride]
                centers = np.stack((columns, rows), axis=-1).reshape(-1, 2) * stride
                self.centers[key] = np.repeat(centers, self.anchors, axis=0)
            centers = self.centers[key]
            if len(scores) != len(centers) or len(distances) != len(centers):
                raise ValueError("SCRFD output shape does not match its feature strides")
            chosen = np.flatnonzero(np.isfinite(scores) & (scores >= self.threshold))
            points, offsets = centers[chosen], distances[chosen]
            decoded = np.concatenate((points - offsets[:, :2], points + offsets[:, 2:]), axis=1)
            decoded[:, (0, 2)] *= width / scaled_width
            decoded[:, (1, 3)] *= height / scaled_height
            decoded[:, (0, 2)] = np.clip(decoded[:, (0, 2)], 0, width)
            decoded[:, (1, 3)] = np.clip(decoded[:, (1, 3)], 0, height)
            valid = np.isfinite(decoded).all(axis=1) & (decoded[:, 2] > decoded[:, 0]) & (decoded[:, 3] > decoded[:, 1])
            boxes.extend(decoded[valid])
            confidences.extend(scores[chosen][valid])
        if not boxes:
            return np.empty((0, 4), dtype=np.float32)
        boxes = np.asarray(boxes, dtype=np.float32)
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), [float(x) for x in confidences], self.threshold, 0.4)
        return boxes[np.asarray(keep, dtype=int).reshape(-1)]


def expand_face_boxes_to_heads(boxes, width: int, height: int) -> list[list[float]]:
    """Expand SCRFD face boxes to cover hair, ears, and the full head."""
    heads = []
    for left, top, right, bottom in boxes:
        if not all(math.isfinite(float(value)) for value in (left, top, right, bottom)):
            continue
        left, top = max(0.0, float(left)), max(0.0, float(top))
        right, bottom = min(float(width), float(right)), min(float(height), float(bottom))
        if right <= left or bottom <= top:
            continue
        face_width, face_height = right - left, bottom - top
        heads.append([
            max(0.0, left - face_width * 0.3),
            max(0.0, top - face_height * 0.45),
            min(float(width), right + face_width * 0.3),
            min(float(height), bottom + face_height * 0.08),
        ])
    return heads


def pixelate_heads_from_faces(frame, boxes, block_size: int = 18, margin: float = 0.1) -> int:
    """Pixelate expanded head regions around detected faces in place."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2")
    if not math.isfinite(margin) or not 0 <= margin <= 0.5:
        raise ValueError("margin must be finite and between 0 and 0.5")
    height, width = frame.shape[:2]
    heads = expand_face_boxes_to_heads(boxes, width, height)
    return pixelate_boxes(frame, heads, block_size, margin)


def pixelate_faces(frame: np.ndarray, detector: SCRFDDetector, block_size: int = 18, margin: float = 0.1) -> int:
    """Detect faces, then pixelate their full head regions in place."""
    return pixelate_heads_from_faces(frame, detector.detect(frame), block_size, margin)


def pixelate_boxes(frame, boxes, block_size=18, margin=0.1):
    """Apply pixelation only to supplied boxes, in source coordinates."""
    height, width = frame.shape[:2]
    count = 0
    for left, top, right, bottom in boxes:
        if not all(math.isfinite(float(value)) for value in (left, top, right, bottom)):
            continue
        if right <= left or bottom <= top:
            continue
        extra_x, extra_y = (right - left) * margin, (bottom - top) * margin
        x1, y1 = max(0, math.floor(left - extra_x)), max(0, math.floor(top - extra_y))
        x2, y2 = min(width, math.ceil(right + extra_x)), min(height, math.ceil(bottom + extra_y))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = frame[y1:y2, x1:x2]
        small = cv2.resize(
            crop,
            (max(1, (x2 - x1) // block_size), max(1, (y2 - y1) // block_size)),
            interpolation=cv2.INTER_AREA,
        )
        crop[:] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        count += 1
    return count
