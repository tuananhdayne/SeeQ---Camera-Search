"""Independent head-and-plate blurring worker."""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

from src.config import get_settings
from src.data.head import HEAD_MODEL, HeadDetector
from src.data.plate import PLATE_MODEL, PlateBlur, _move_boxes, _nms, _overlaps
from src.data.privacy import DEFAULT_MODEL as SCRFD_MODEL
from src.data.privacy import SCRFDDetector, pixelate_boxes, pixelate_heads_from_faces
from src.data.privacy_paths import blurred_video_path, source_key
from src.data.privacy_paths import ready_video as ready_video


def person_regions(boxes, width, height, padding=0.1):
    """Pad and merge overlapping person ROIs with a spatial bucket index."""
    cell_size = 128
    regions = []
    active = []
    buckets = {}

    def cells(box):
        left, top, right, bottom = box
        return (
            (x, y)
            for x in range(left // cell_size, (right - 1) // cell_size + 1)
            for y in range(top // cell_size, (bottom - 1) // cell_size + 1)
        )

    for box in boxes:
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            continue
        left, top, right, bottom = box
        if right <= left or bottom <= top:
            continue
        dx, dy = (right - left) * padding, (bottom - top) * padding
        region = [
            max(0, math.floor(left - dx)),
            max(0, math.floor(top - dy)),
            min(width, math.ceil(right + dx)),
            min(height, math.ceil(bottom + dy)),
        ]
        if region[2] <= region[0] or region[3] <= region[1]:
            continue
        # Only inspect regions sharing a spatial bucket. Re-query after merges
        # because the expanded bounding rectangle can reach another bucket.
        while True:
            candidates = {index for cell in cells(region) for index in buckets.get(cell, ()) if active[index]}
            merged = False
            for index in candidates:
                other = regions[index]
                if region[0] < other[2] and other[0] < region[2] and region[1] < other[3] and other[1] < region[3]:
                    region = [
                        min(region[0], other[0]),
                        min(region[1], other[1]),
                        max(region[2], other[2]),
                        max(region[3], other[3]),
                    ]
                    active[index] = False
                    merged = True
                    break
            if not merged:
                break
        index = len(regions)
        regions.append(region)
        active.append(True)
        for cell in cells(region):
            buckets.setdefault(cell, []).append(index)
    return [region for region, is_active in zip(regions, active) if is_active]


def face_boxes_for_frame(frame, person_boxes, detector, full_scan):
    if full_scan:
        return detector.detect(frame).tolist()
    height, width = frame.shape[:2]
    faces = []
    for x1, y1, x2, y2 in person_regions(person_boxes, width, height):
        for left, top, right, bottom in detector.detect(frame[y1:y2, x1:x2]):
            faces.append([float(left) + x1, float(top) + y1, float(right) + x1, float(bottom) + y1])
    return faces


def _retain_missed_heads(detected, tracked, missed_scans):
    """Keep a face through one missed detector scan so flow can continue following it."""
    heads = list(detected)
    ages = [0] * len(heads)
    for box, age in zip(tracked, missed_scans):
        if age < 1 and not any(_overlaps(box, found) for found in detected):
            heads.append(box)
            ages.append(age + 1)
    return heads, ages


MAX_OPTICAL_FLOW_FEATURES = 12


def _follow_heads(previous_gray, gray, boxes):
    height, width = gray.shape
    groups = []
    for x1, y1, x2, y2 in boxes:
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        # Bound corner extraction per ROI; unreliable flow falls back to the
        # previous box below so privacy coverage is preserved.
        points = cv2.goodFeaturesToTrack(previous_gray[top:bottom, left:right], MAX_OPTICAL_FLOW_FEATURES, 0.01, 2) \
            if right - left >= 3 and bottom - top >= 3 else None
        if points is not None:
            points += np.array([left, top], dtype=np.float32)
        groups.append(points)
    available = [points for points in groups if points is not None]
    if not available:
        return boxes
    points = np.concatenate(available)
    next_points, valid, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
    if next_points is None or valid is None:
        return boxes
    moved, cursor = [], 0
    for box, group in zip(boxes, groups):
        if group is None:
            moved.append(box)
            continue
        end = cursor + len(group)
        tracks = valid[cursor:end, 0] == 1
        delta = (next_points[cursor:end][tracks] - group[tracks]).reshape(-1, 2)
        cursor = end
        required = max(3, math.ceil(len(group) * 0.25))
        if len(delta) < required:
            moved.append(box)
            continue
        median = np.median(delta, axis=0)
        if np.median(np.linalg.norm(delta - median, axis=1)) > 2.0:
            moved.append(box)
            continue
        dx, dy = median.tolist()
        moved.append([max(0.0, box[0] + dx), max(0.0, box[1] + dy),
                      min(float(width), box[2] + dx), min(float(height), box[3] + dy)])
    return moved


def _new_plates(detected, tracked):
    return [box for box in detected if not any(_overlaps(box, old) for old in tracked)]


def _backfill_plates(pending, detected):
    """Follow newly detected plates backward to their first visible frame."""
    if not detected:
        return
    gray = cv2.cvtColor(pending[-1]["frame"], cv2.COLOR_BGR2GRAY)
    boxes = detected
    original_widths = [box[2] - box[0] for box in boxes]
    for item in reversed(pending[:-1]):
        previous_gray = cv2.cvtColor(item["frame"], cv2.COLOR_BGR2GRAY)
        moved, _ = _move_boxes(gray, previous_gray, boxes)
        visible = [(box, width) for box, width in zip(moved, original_widths)
                   if box[2] - box[0] >= width * 0.5 and box[3] > box[1]]
        if not visible:
            break
        boxes, original_widths = map(list, zip(*visible))
        item["plates"] = _nms(item["plates"] + boxes, [1.0] * (len(item["plates"]) + len(boxes)))
        gray = previous_gray


_video_detector = None
_video_options = None
_video_supplemental_detector = None
_video_supplemental_options = None
_video_plate = None
_video_plate_model = None


def blur_video(source, boxes_path, data_root, options, progress=None):
    """Read each frame once; ROI inference plus periodic and missing-bbox full scans."""
    source, data_root = Path(source), Path(data_root)
    output = blurred_video_path(source, data_root)
    by_frame = {}
    if boxes_path is not None:
        with Path(boxes_path).open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                by_frame.setdefault(item["frame_id"], []).append(item["bbox"])
    global _video_detector, _video_options, _video_supplemental_detector, _video_supplemental_options
    global _video_plate, _video_plate_model
    head_model = options.get("head_model")
    supplement_head_model = options.get("supplement_head_model") if not head_model else None
    supplement_scan_every = options.get("supplement_scan_every", 15)
    if supplement_head_model and supplement_scan_every < 1:
        raise ValueError("supplement_scan_every must be at least 1")
    detector_options = (head_model or options["model"], options["input_size"],
                        options.get("head_score", 0.2) if head_model else options["score"], options["threads"])
    if _video_detector is None or _video_options != detector_options:
        if head_model:
            _video_detector = HeadDetector(Path(head_model), options["input_size"],
                                           options.get("head_score", 0.2), options["threads"])
        else:
            _video_detector = SCRFDDetector(
                Path(options["model"]), options["input_size"], options["score"], options["threads"]
            )
        _video_options = detector_options
    detector = _video_detector
    if supplement_head_model:
        supplement_options = (supplement_head_model, options.get("supplement_head_size", 640),
                              options.get("head_score", 0.2), options["threads"])
        if _video_supplemental_detector is None or _video_supplemental_options != supplement_options:
            _video_supplemental_detector = HeadDetector(Path(supplement_head_model), supplement_options[1],
                                                        supplement_options[2], supplement_options[3])
            _video_supplemental_options = supplement_options
    supplement_detector = _video_supplemental_detector if supplement_head_model else None
    plate_model = Path(options.get("plate_yolo_model", Path(__file__).resolve().parents[1] / "tracking/yolov8n.pt"))
    plate_interval = options.get("plate_detection_interval", 5)
    full_frame_plates = options.get("plate_full_frame", False)
    plate_key = (plate_model, plate_interval, full_frame_plates)
    if _video_plate is None or _video_plate_model != plate_key:
        _video_plate = PlateBlur(plate_model, plate_interval, full_frame_plates)
        _video_plate_model = plate_key
    plate = _video_plate
    plate.previous_gray = None
    plate.boxes = []
    plate.motion = []
    plate.scan_boxes = []
    plate.scan_motion = []
    plate.scan_index = 0
    capture = cv2.VideoCapture(str(source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"Cannot read video: {source}")
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("ffmpeg is required for browser-compatible privacy videos")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staged = Path(temporary) / "blurred.mp4"
            with (Path(temporary) / "encoder.log").open("w+b") as error_log:
                command = [
                    executable,
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                    "-threads",
                    "1",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a?",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-threads",
                    str(get_settings().ffmpeg_threads),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                    str(staged),
                ]
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=error_log)
                count = regions = plate_regions = 0
                head_boxes, head_previous_gray, head_missed_scans = [], None, []
                supplement_boxes, supplement_missed_scans = [], []
                pending = []

                def blur_heads(item):
                    if head_model:
                        return pixelate_boxes(item["frame"], item["heads"], options["block_size"],
                                              options.get("head_margin", 0.2))
                    count = pixelate_heads_from_faces(item["frame"], item["heads"],
                                                      options["block_size"], options["margin"])
                    if supplement_detector:
                        count += pixelate_boxes(item["frame"], item["supplement_heads"], options["block_size"],
                                                options.get("head_margin", 0.2))
                    return count

                def write_pending():
                    nonlocal regions, plate_regions
                    for item in pending:
                        regions += blur_heads(item)
                        plate_regions += pixelate_boxes(item["frame"], item["plates"], options["block_size"], 0.2)
                        process.stdin.write(item["frame"].tobytes())
                    pending.clear()

                try:
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        count += 1
                        people = by_frame.get(count, [])
                        scan = count == 1 or (count - 1) % options["full_scan_every"] == 0
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        if head_model and scan:
                            heads = detector.detect(frame)
                        elif not head_model and (scan or people):
                            detected = face_boxes_for_frame(frame, people, detector, scan)
                            heads, head_missed_scans = _retain_missed_heads(detected, head_boxes, head_missed_scans)
                        elif head_boxes:
                            if head_model:
                                heads, _ = _move_boxes(head_previous_gray, gray, head_boxes)
                            else:
                                heads = _follow_heads(head_previous_gray, gray, head_boxes)
                        else:
                            heads = []
                        if supplement_detector:
                            supplement_scan = count == 1 or (count - 1) % supplement_scan_every == 0
                            if supplement_scan:
                                supplement_boxes, supplement_missed_scans = _retain_missed_heads(
                                    supplement_detector.detect(frame), supplement_boxes, supplement_missed_scans
                                )
                            elif supplement_boxes:
                                supplement_boxes = _follow_heads(head_previous_gray, gray, supplement_boxes)
                        head_boxes, head_previous_gray = heads, gray
                        previous_plates = plate.boxes
                        plates = plate.boxes_for_frame(frame, count - 1, gray)
                        pending.append({"frame": frame, "heads": heads, "supplement_heads": supplement_boxes,
                                        "plates": plates})
                        if full_frame_plates and plate_interval > 1:
                            if (count - 1) % plate_interval == 0:
                                _backfill_plates(pending, _new_plates(plates, previous_plates))
                            # shortcut: 60-frame lookback; increase it if a plate stays readable longer before detection.
                            if len(pending) > 61:
                                item = pending.pop(0)
                                regions += blur_heads(item)
                                plate_regions += pixelate_boxes(item["frame"], item["plates"], options["block_size"], 0.2)
                                process.stdin.write(item["frame"].tobytes())
                        else:
                            write_pending()
                        if progress is not None:
                            progress(95 * count / total_frames if total_frames > 0 else None, {"processed_frames": count,
                                     "source_frames": total_frames, "fps": fps,
                                     "head_regions": regions, "plate_regions": plate_regions})
                    if full_frame_plates and len(pending) > 1:
                        last = pending[-1]
                        detected = plate.plate.detect(last["frame"])
                        new = _new_plates(detected, last["plates"])
                        last["plates"] = _nms(last["plates"] + detected, [1.0] * (len(last["plates"]) + len(detected)))
                        _backfill_plates(pending, new)
                    write_pending()
                except BaseException:
                    if process.poll() is None:
                        with contextlib.suppress(ProcessLookupError):
                            process.kill()
                    raise
                finally:
                    if process.stdin is not None and not process.stdin.closed:
                        with contextlib.suppress(OSError):
                            process.stdin.close()
                    return_code = process.wait()
                if return_code != 0:
                    error_log.seek(0)
                    raise RuntimeError(error_log.read().decode(errors="replace"))
            if count == 0 or any(frame_id > count for frame_id in by_frame):
                raise RuntimeError("Empty video or tracking boxes exceed video length")
            if total_frames > 0 and count < total_frames:
                raise RuntimeError(f"Video decoding stopped at frame {count}/{total_frames}")
            check = cv2.VideoCapture(str(staged))
            try:
                if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
                    raise RuntimeError("Encoded video frame count mismatch")
            finally:
                check.release()
            os.replace(staged, output)
        return {"path": str(output), "frames": count, "head_regions": regions,
                "plate_regions": plate_regions}
    finally:
        capture.release()


_image_detectors = threading.local()
_image_locks = tuple(threading.Lock() for _ in range(64))
_image_plate_lock = threading.Lock()
_image_plate = None


def cached_blurred_image(source: Path, data_root: Path) -> Path | None:
    """Return an already published image without waiting for the privacy executor."""
    output = data_root / "privacy/blurred/images" / f"{source_key(source)}-scrfd-v1.jpg"
    return output if output.is_file() else None


def blurred_image(source: Path, data_root: Path) -> Path:
    """Pixelate head and plate regions in a search image, then cache it."""
    output = data_root / "privacy/blurred/images" / f"{source_key(source)}-scrfd-v1.jpg"
    if output.is_file():
        return output
    lock = _image_locks[int(output.stem[:2], 16) % len(_image_locks)]
    with lock:
        if output.is_file():
            return output
        if not HEAD_MODEL.is_file() or not SCRFD_MODEL.is_file() or not PLATE_MODEL.is_file():
            raise OSError("Head, face or plate model is missing; prepare the privacy pipeline first")
        detector = getattr(_image_detectors, "detector", None)
        if detector is None:
            detector = HeadDetector(HEAD_MODEL, size=640, threshold=0.2, threads=1)
            _image_detectors.detector = detector
        face_detector = getattr(_image_detectors, "face_detector", None)
        if face_detector is None:
            face_detector = SCRFDDetector(SCRFD_MODEL, input_size=960, threshold=0.3, threads=1)
            _image_detectors.face_detector = face_detector
        image = cv2.imread(str(source))
        if image is None:
            raise OSError("Cannot read evidence image")
        heads = detector.detect(image)
        faces = face_detector.detect(image)
        global _image_plate
        with _image_plate_lock:
            if _image_plate is None:
                _image_plate = PlateBlur(get_settings().tracking_yolo_model, full_frame_detection=True)
            plates = _image_plate.boxes_for_frame(image, 0)
        pixelate_boxes(image, plates, 18, 0.2)
        pixelate_boxes(image, heads, 18, 0.2)
        pixelate_heads_from_faces(image, faces, 18, 0.1)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(suffix=".jpg", dir=output.parent)
        os.close(fd)
        try:
            if not cv2.imwrite(temporary, image):
                raise OSError("Cannot write blurred evidence")
            os.replace(temporary, output)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return output


def blur_image_for_storage(source: Path, data_root: Path) -> Path:
    """Store a blurred evidence crop and prime its query-time cache entry."""
    source, data_root = Path(source), Path(data_root)
    blurred = blurred_image(source, data_root)
    fd, temporary = tempfile.mkstemp(suffix=source.suffix, dir=source.parent)
    os.close(fd)
    try:
        shutil.copyfile(blurred, temporary)
        os.replace(temporary, source)
    finally:
        Path(temporary).unlink(missing_ok=True)

    cached = data_root / "privacy/blurred/images" / f"{source_key(source)}-scrfd-v1.jpg"
    if not cached.is_file():
        lock = _image_locks[int(cached.stem[:2], 16) % len(_image_locks)]
        with lock:
            if not cached.is_file():
                cached.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(suffix=".jpg", dir=cached.parent)
                os.close(fd)
                try:
                    shutil.copyfile(blurred, temporary)
                    os.replace(temporary, cached)
                finally:
                    Path(temporary).unlink(missing_ok=True)
    return source
