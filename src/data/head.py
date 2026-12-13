"""Whole-head detector. Weights: AmineSam/irail-crowd-counting-yolov8n (CC BY-SA 4.0)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HEAD_MODEL = Path(__file__).resolve().parents[2] / "data/models/irail-yolov8n-head.onnx"
HEAD_SHA256 = "1651e695f0c66eead92c8399e68d794cba1eeec441cca5b38139d81c3c8832fd"


def check_head_model(path: Path = HEAD_MODEL) -> Path:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != HEAD_SHA256:
            raise ValueError("Head detector checksum does not match the pinned model")
    return path


class HeadDetector:
    def __init__(self, model: Path = HEAD_MODEL, size: int = 640, threshold: float = 0.2, threads: int = 1):
        check_head_model(Path(model))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = size
        self.threshold = threshold

    def detect(self, frame: np.ndarray) -> list[list[float]]:
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        scaled_width, scaled_height = round(width * scale), round(height * scale)
        model_width = math.ceil(scaled_width / 32) * 32
        model_height = math.ceil(scaled_height / 32) * 32
        left, top = (model_width - scaled_width) // 2, (model_height - scaled_height) // 2
        canvas = np.full((model_height, model_width, 3), 114, dtype=np.uint8)
        canvas[top:top + scaled_height, left:left + scaled_width] = cv2.resize(frame, (scaled_width, scaled_height))
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255
        prediction = self.session.run(None, {self.input_name: blob})[0][0].T
        scores = prediction[:, 4]
        chosen = np.flatnonzero(scores >= self.threshold)
        if not len(chosen):
            return []
        selected = prediction[chosen]
        xywh = np.column_stack((selected[:, 0] - selected[:, 2] / 2,
                                selected[:, 1] - selected[:, 3] / 2, selected[:, 2], selected[:, 3]))
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores[chosen].tolist(), self.threshold, 0.75)
        boxes = []
        for index in np.asarray(keep, dtype=int).reshape(-1):
            x1, y1, box_width, box_height = xywh[index]
            box = [max(0.0, float((x1 - left) / scale)), max(0.0, float((y1 - top) / scale)),
                   min(float(width), float((x1 + box_width - left) / scale)),
                   min(float(height), float((y1 + box_height - top) / scale))]
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
        return boxes
