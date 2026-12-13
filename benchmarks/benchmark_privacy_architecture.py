"""Compare two independent workers with one frame loop for tracking and privacy."""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from benchmarks.benchmark_plate_loop import PLATE_SHA256, PlateDetector, PrivacyStage, VideoWriter
from src.data.privacy import DEFAULT_MODEL, SCRFDDetector
from src.tracking.download_osnet_ain import DEFAULT_WEIGHTS
from src.tracking.osnet_reid import OSNetAINEncoder
from src.tracking.workspace import TrackingOptions
from src.tracking.YOLOv8_ByteTrack_v2 import LOCAL_MODEL
from src.tracking.YOLOv8_ByteTrack_v3 import TrackerBank


def vehicle_boxes(result) -> np.ndarray:
    boxes = result.boxes
    classes = boxes.cls.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    return boxes.xyxy.cpu().numpy()[np.isin(classes, [2, 3, 5, 7]) & (scores >= 0.25)]


class TrackingYOLO:
    def __init__(self, model: YOLO):
        self.model = model
        self.vehicles = np.empty((0, 4), dtype=np.float32)

    def predict(self, *args, **kwargs):
        result = self.model.predict(*args, **kwargs)
        self.vehicles = vehicle_boxes(result[0])
        return result


def video_frames(path: Path, limit: int):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    try:
        for index in range(limit):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended at frame {index}, expected {limit}")
            yield index, frame
    finally:
        capture.release()


def benchmark(video: Path, plate_path: Path, seconds: float, repeats: int, output_prefix: Path) -> list[dict]:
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
    options = TrackingOptions(model=LOCAL_MODEL, reid_model=DEFAULT_WEIGHTS, device="cpu", threads=2)
    encoder = OSNetAINEncoder(DEFAULT_WEIGHTS, "cpu", options.reid_batch_size,
                              min_conf=options.reid_min_confidence)
    tracker_yolo, privacy_yolo = YOLO(str(LOCAL_MODEL)), YOLO(str(LOCAL_MODEL))
    face = SCRFDDetector(DEFAULT_MODEL, input_size=640, threads=1)
    plate = PlateDetector(plate_path)
    for model in (tracker_yolo, privacy_yolo):
        model.predict(sample, classes=options.classes, conf=options.conf,
                      imgsz=options.imgsz, device="cpu", verbose=False)
    face.detect(sample)
    plate.detect(sample)

    def make_stage(mode: str):
        output = output_prefix.with_name(f"{output_prefix.name}_{mode}.mp4")
        writer = VideoWriter(output, width, height, fps)
        return PrivacyStage(plate, writer, face), writer, output

    def track_only():
        bank = TrackerBank(tracker_yolo, encoder, options)
        observations = 0
        digest = hashlib.sha256()
        started = time.perf_counter()
        for index, frame in video_frames(video, limit):
            for item in bank.update(frame):
                observations += 1
                digest.update(json.dumps([index, item["class_id"], item["local_id"],
                                          np.asarray(item["bbox"]).round(4).tolist(),
                                          round(item["confidence"], 4)]).encode())
        return observations, digest.hexdigest(), time.perf_counter() - started

    def blur_only():
        stage, writer, output = make_stage("two_workers")
        started = time.perf_counter()
        try:
            for index, frame in video_frames(video, limit):
                vehicles = np.empty((0, 4), dtype=np.float32)
                if index % 5 == 0:
                    result = privacy_yolo.predict(frame, classes=options.classes, conf=options.conf,
                                                  imgsz=options.imgsz, device="cpu", verbose=False)[0]
                    vehicles = vehicle_boxes(result)
                stage.process(index, frame, vehicles)
            writer.close()
        except BaseException:
            writer.abort()
            raise
        return stage, output, time.perf_counter() - started

    def shared():
        tapped = TrackingYOLO(tracker_yolo)
        bank = TrackerBank(tapped, encoder, options)
        stage, writer, output = make_stage("shared_loop")
        observations = 0
        digest = hashlib.sha256()
        started = time.perf_counter()
        try:
            for index, frame in video_frames(video, limit):
                for item in bank.update(frame):
                    observations += 1
                    digest.update(json.dumps([index, item["class_id"], item["local_id"],
                                              np.asarray(item["bbox"]).round(4).tolist(),
                                              round(item["confidence"], 4)]).encode())
                stage.process(index, frame, tapped.vehicles)
            writer.close()
        except BaseException:
            writer.abort()
            raise
        return observations, digest.hexdigest(), stage, output, time.perf_counter() - started

    rows = []
    for repeat in range(repeats):
        order = ("two_workers", "shared_loop") if repeat % 2 == 0 else ("shared_loop", "two_workers")
        for mode in order:
            started = time.perf_counter()
            if mode == "two_workers":
                with ThreadPoolExecutor(max_workers=2) as pool:
                    tracking = pool.submit(track_only)
                    privacy = pool.submit(blur_only)
                    observations, track_digest, track_s = tracking.result()
                    stage, output, privacy_s = privacy.result()
            else:
                observations, track_digest, stage, output, _ = shared()
                track_s = privacy_s = None
            row = {
                "repeat": repeat + 1, "mode": mode, "frames": stage.frames,
                "track_observations": observations, "vehicle_rois": stage.rois,
                "plate_hits": stage.hits, "face_hits": stage.face_regions,
                "blurred_plate_regions": stage.blur_regions,
                "track_worker_s": round(track_s, 3) if track_s is not None else None,
                "privacy_worker_s": round(privacy_s, 3) if privacy_s is not None else None,
                "plate_s": round(stage.plate_seconds, 3), "face_s": round(stage.face_seconds, 3),
                "total_s": round(time.perf_counter() - started, 3),
                "pixel_sha256": stage.digest.hexdigest(), "output": str(output),
                "tracking_sha256": track_digest,
            }
            assert stage.frames == limit, row
            print(json.dumps(row), flush=True)
            rows.append(row)
        assert rows[-1]["pixel_sha256"] == rows[-2]["pixel_sha256"], "Privacy outputs differ"
        assert rows[-1]["track_observations"] == rows[-2]["track_observations"], "Tracking outputs differ"
        assert rows[-1]["tracking_sha256"] == rows[-2]["tracking_sha256"], "Tracking records differ"
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--plate-model", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output-prefix", type=Path, default=Path("videoplayback_privacy_3s"))
    args = parser.parse_args()
    if args.seconds <= 0 or args.repeats < 1 or not args.plate_model.is_file():
        parser.error("seconds/repeats must be positive and --plate-model must exist")
    with args.plate_model.open("rb") as model_file:
        if hashlib.file_digest(model_file, "sha256").hexdigest() != PLATE_SHA256:
            parser.error("--plate-model does not match the pinned OpenLPR detector")
    benchmark(args.video, args.plate_model, args.seconds, args.repeats, args.output_prefix)
