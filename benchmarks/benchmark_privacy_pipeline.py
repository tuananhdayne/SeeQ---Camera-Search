"""Compare shared-frame and independent-worker face privacy on the same video frames."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from src.data.privacy import DEFAULT_MODEL, SCRFDDetector, pixelate_boxes
from src.tracking.YOLOv8_ByteTrack_v2 import LOCAL_MODEL


def frames(source: Path, limit: int):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    try:
        for _ in range(limit):
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def benchmark(source: Path, limit: int, repeats: int):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    yolo = YOLO(str(LOCAL_MODEL))
    face = SCRFDDetector(DEFAULT_MODEL, input_size=640, threads=1)
    sample = next(frames(source, 1))
    yolo.predict(sample, classes=[0, 1, 2, 3, 5, 7], conf=0.1, imgsz=640, device="cpu", verbose=False)
    face.detect(sample)

    def detect():
        started = time.perf_counter()
        count = boxes = 0
        for frame in frames(source, limit):
            result = yolo.predict(frame, classes=[0, 1, 2, 3, 5, 7], conf=0.1,
                                  imgsz=640, device="cpu", verbose=False)[0]
            boxes += len(result.boxes)
            count += 1
        return count, boxes, time.perf_counter() - started

    def blur():
        started = time.perf_counter()
        count = regions = 0
        for frame in frames(source, limit):
            regions += pixelate_boxes(frame, face.detect(frame), 18, 0.1)
            count += 1
        return count, regions, time.perf_counter() - started

    def combined():
        count = boxes = regions = 0
        yolo_seconds = privacy_seconds = 0.0
        for frame in frames(source, limit):
            started = time.perf_counter()
            result = yolo.predict(frame, classes=[0, 1, 2, 3, 5, 7], conf=0.1,
                                  imgsz=640, device="cpu", verbose=False)[0]
            yolo_seconds += time.perf_counter() - started
            boxes += len(result.boxes)
            started = time.perf_counter()
            regions += pixelate_boxes(frame, face.detect(frame), 18, 0.1)
            privacy_seconds += time.perf_counter() - started
            count += 1
        return (count, boxes, yolo_seconds), (count, regions, privacy_seconds)

    rows = []
    for repeat in range(repeats):
        for mode in (("parallel", "combined") if repeat % 2 == 0 else ("combined", "parallel")):
            print(f"repeat {repeat + 1}/{repeats}: {mode} starting ({limit} frames)", flush=True)
            start = time.perf_counter()
            if mode == "parallel":
                with ThreadPoolExecutor(max_workers=2) as pool:
                    tracking = pool.submit(detect)
                    privacy = pool.submit(blur)
                    tracking_result, privacy_result = tracking.result(), privacy.result()
                    counts = tracking_result[:2], privacy_result[:2]
                    worker_times = tracking_result[2], privacy_result[2]
            else:
                tracking_result, privacy_result = combined()
                counts = tracking_result[:2], privacy_result[:2]
                worker_times = tracking_result[2], privacy_result[2]
            elapsed = time.perf_counter() - start
            assert counts[0][0] == counts[1][0] == limit, counts
            rows.append({"repeat": repeat + 1, "mode": mode, "seconds": round(elapsed, 3),
                         "yolo_seconds": round(worker_times[0], 3),
                         "privacy_seconds": round(worker_times[1], 3),
                         "frames": limit, "yolo_boxes": counts[0][1], "face_regions": counts[1][1]})
            print(f"{mode} done in {elapsed:.3f}s", flush=True)
    assert len({(row["yolo_boxes"], row["face_regions"]) for row in rows}) == 1, rows
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--frames", type=int, default=60)
    length.add_argument("--seconds", type=float)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1 or args.seconds is not None and args.seconds <= 0 or args.repeats < 1:
        parser.error("frames, seconds and repeats must be positive")
    limit = args.frames
    if args.seconds is not None:
        capture = cv2.VideoCapture(str(args.video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if fps <= 0:
            parser.error("video must have a valid frame rate")
        limit = int(args.seconds * fps + 0.999)
    print(json.dumps(benchmark(args.video, limit, args.repeats), indent=2))
