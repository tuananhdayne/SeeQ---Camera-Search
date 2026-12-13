"""Compare serial and pipelined YOLOv8n → YOLOX plate blurring on one video segment.

Plate weight: https://huggingface.co/faisalthaheem/open-lpr-models/tree/detector-2026.10.1
Only a benchmark; it does not replace the upload privacy worker.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from src.data.privacy import SCRFDDetector, pixelate_boxes
from src.tracking.YOLOv8_ByteTrack_v2 import LOCAL_MODEL

PLATE_SHA256 = "e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9"


class PlateDetector:
    def __init__(self, path: Path):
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
        assert raw.shape == (8400, 6), raw.shape
        scores = raw[:, 4] * raw[:, 5]
        selected = raw[scores >= 0.3]
        selected_scores = scores[scores >= 0.3]
        boxes, box_scores = [], []
        for (cx, cy, box_width, box_height, *_), score in zip(selected, selected_scores, strict=True):
            x1 = max(0.0, (float(cx - box_width / 2) - pad_x) / scale)
            y1 = max(0.0, (float(cy - box_height / 2) - pad_y) / scale)
            x2 = min(float(width), (float(cx + box_width / 2) - pad_x) / scale)
            y2 = min(float(height), (float(cy + box_height / 2) - pad_y) / scale)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                box_scores.append(float(score))
        return non_max_suppression(boxes, box_scores)


def non_max_suppression(boxes: list[list[float]], scores, threshold: float = 0.45) -> list[list[float]]:
    if not boxes:
        return []
    xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes]
    kept = cv2.dnn.NMSBoxes(xywh, [float(score) for score in scores], 0.3, threshold)
    return [boxes[int(index)] for index in np.asarray(kept).reshape(-1)]


def move_boxes(previous: np.ndarray, current: np.ndarray, boxes: list[list[float]]) -> list[list[float]]:
    height, width = current.shape
    moved = []
    for x1, y1, x2, y2 in boxes:
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        points = cv2.goodFeaturesToTrack(
            previous[top:bottom, left:right], maxCorners=20, qualityLevel=0.01, minDistance=2
        ) if right - left >= 3 and bottom - top >= 3 else None
        dx = dy = 0.0
        if points is not None:
            points += np.array([left, top], dtype=np.float32)
            next_points, valid, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
            if next_points is not None and valid is not None and valid.any():
                delta = next_points[valid[:, 0] == 1] - points[valid[:, 0] == 1]
                dx, dy = np.median(delta.reshape(-1, 2), axis=0).tolist()
        moved.append([max(0.0, x1 + dx), max(0.0, y1 + dy), min(float(width), x2 + dx), min(float(height), y2 + dy)])
    return moved


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float):
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("ffmpeg is required")
        self.process = subprocess.Popen(
            [executable, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264",
             "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        self.process.stdin.close()
        error = self.process.stderr.read().decode(errors="replace")
        if self.process.wait() != 0:
            raise RuntimeError(error)

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


class PrivacyStage:
    def __init__(self, detector: PlateDetector, writer: VideoWriter, face: SCRFDDetector | None = None):
        self.detector, self.writer, self.face = detector, writer, face
        self.previous_gray = None
        self.boxes: list[list[float]] = []
        self.digest = hashlib.sha256()
        self.frames = self.rois = self.hits = self.blur_regions = 0
        self.face_regions = self.face_seconds = 0
        self.plate_seconds = self.flow_seconds = self.blur_seconds = self.write_seconds = 0.0

    def process(self, index: int, frame: np.ndarray, vehicle_boxes: np.ndarray) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = []
        if self.face is not None:
            started = time.perf_counter()
            faces = self.face.detect(frame)
            self.face_seconds += time.perf_counter() - started
        # shortcut: this benchmark has no orphan-vehicle scan; add one before serving user video.
        if index % 5 == 0:
            start = time.perf_counter()
            self.boxes = []
            height, width = frame.shape[:2]
            for x1, y1, x2, y2 in vehicle_boxes:
                pad_x, pad_y = (x2 - x1) * 0.1, (y2 - y1) * 0.1
                left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
                right, bottom = min(width, math.ceil(x2 + pad_x)), min(height, math.ceil(y2 + pad_y))
                if right - left < 8 or bottom - top < 8:
                    continue
                self.rois += 1
                self.boxes.extend(
                    [[a + left, b + top, c + left, d + top]
                     for a, b, c, d in self.detector.detect(frame[top:bottom, left:right])]
                )
            self.boxes = non_max_suppression(self.boxes, [1.0] * len(self.boxes))
            self.hits += len(self.boxes)
            self.plate_seconds += time.perf_counter() - start
        elif self.previous_gray is not None:
            start = time.perf_counter()
            self.boxes = move_boxes(self.previous_gray, gray, self.boxes)
            self.flow_seconds += time.perf_counter() - start
        self.previous_gray = gray
        start = time.perf_counter()
        self.blur_regions += pixelate_boxes(frame, self.boxes, 18, 0.2)
        self.face_regions += pixelate_boxes(frame, faces, 18, 0.1)
        self.blur_seconds += time.perf_counter() - start
        self.digest.update(frame.tobytes())
        start = time.perf_counter()
        self.writer.write(frame)
        self.write_seconds += time.perf_counter() - start
        self.frames += 1


def benchmark(video: Path, model_path: Path, seconds: float, repeats: int, output_prefix: Path) -> list[dict]:
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, sample = capture.read()
    capture.release()
    if not ok or fps <= 0:
        raise RuntimeError(f"Cannot read {video}")
    limit = math.ceil(seconds * fps)
    yolo = YOLO(str(LOCAL_MODEL))
    plate = PlateDetector(model_path)
    for _ in range(3):
        yolo.predict(sample, classes=[2, 3, 5, 7], conf=0.25, imgsz=640, device="cpu", verbose=False)
        plate.detect(sample)
    results = []
    for repeat in range(repeats):
        order = ("loop", "parallel") if repeat % 2 == 0 else ("parallel", "loop")
        for mode in order:
            output = output_prefix.with_name(f"{output_prefix.name}_{mode}.mp4")
            writer = VideoWriter(output, width, height, fps)
            stage = PrivacyStage(plate, writer)
            capture = cv2.VideoCapture(str(video))
            pending = deque()
            yolo_seconds = 0.0
            started = time.perf_counter()
            try:
                with ThreadPoolExecutor(max_workers=1) if mode == "parallel" else nullcontext() as pool:
                    for index in range(limit):
                        ok, frame = capture.read()
                        if not ok:
                            break
                        t = time.perf_counter()
                        detections = yolo.predict(frame, classes=[2, 3, 5, 7], conf=0.25,
                                                  imgsz=640, device="cpu", verbose=False)[0]
                        yolo_seconds += time.perf_counter() - t
                        boxes = detections.boxes.xyxy.cpu().numpy()
                        if pool is None:
                            stage.process(index, frame, boxes)
                        else:
                            pending.append(pool.submit(stage.process, index, frame, boxes))
                            if len(pending) > 3:
                                pending.popleft().result()
                    for task in pending:
                        task.result()
                writer.close()
            except BaseException:
                writer.abort()
                raise
            finally:
                capture.release()
            row = {
                "repeat": repeat + 1, "mode": mode, "frames": stage.frames, "keyframes": math.ceil(stage.frames / 5),
                "vehicle_rois": stage.rois, "plate_hits": stage.hits, "blurred_regions": stage.blur_regions,
                "yolo_s": round(yolo_seconds, 3), "yolox_s": round(stage.plate_seconds, 3),
                "flow_s": round(stage.flow_seconds, 3), "blur_s": round(stage.blur_seconds, 3),
                "encode_write_s": round(stage.write_seconds, 3), "total_s": round(time.perf_counter() - started, 3),
                "pixel_sha256": stage.digest.hexdigest(), "output": str(output),
            }
            assert stage.frames == limit, row
            results.append(row)
            print(json.dumps(row), flush=True)
        assert results[-1]["pixel_sha256"] == results[-2]["pixel_sha256"], "Modes produced different blurred frames"
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--plate-model", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output-prefix", type=Path, default=Path("videoplayback_plate_3s"))
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeats < 1 or not args.plate_model.is_file():
        parser.error("seconds/repeats must be positive and --plate-model must exist")
    with args.plate_model.open("rb") as model_file:
        if hashlib.file_digest(model_file, "sha256").hexdigest() != PLATE_SHA256:
            parser.error("--plate-model does not match the pinned OpenLPR detector")
    benchmark(args.video, args.plate_model, args.seconds, args.repeats, args.output_prefix)
