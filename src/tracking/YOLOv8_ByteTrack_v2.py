"""Standalone person/vehicle tracking baseline using YOLOv8 and unmodified ByteTrack."""

# ruff: noqa: N999 (keep the requested script filename)

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL = Path(__file__).with_name("yolov8n.pt")
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEFAULT_CLASSES = list(CLASS_NAMES)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_video", nargs="?", type=Path, help="Select a video listed in the input metadata")
    parser.add_argument("--demo", action="store_true", help="Read processed/demo and write tracking_v2/demo")
    parser.add_argument("--input-root", type=Path, help="Root used to resolve video paths in metadata")
    parser.add_argument("--metadata", type=Path, help="Override input videos.jsonl")
    parser.add_argument("--output-root", type=Path, help="Override the isolated tracking_v2 output directory")
    parser.add_argument("--model", type=Path, default=LOCAL_MODEL)
    parser.add_argument("--classes", nargs="+", type=int, default=DEFAULT_CLASSES, choices=DEFAULT_CLASSES)
    parser.add_argument("--target-id", type=int, help="Export only this local ByteTrack ID")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-every", type=int, default=30)
    parser.add_argument("--max-frames", type=int, help="Optional frame limit per video for smoke tests")
    args = parser.parse_args(argv)
    args.classes = list(dict.fromkeys(args.classes))
    if args.target_id is not None and args.target_id < 1:
        parser.error("--target-id must be positive")
    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")
    if args.imgsz < 32 or args.crop_every < 1:
        parser.error("--imgsz must be at least 32 and --crop-every must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    return args


def validate_output_root(output_root: Path, input_root: Path) -> None:
    """Keep v2 artifacts away from existing tracking and input data, even with overrides."""
    output_root = output_root.resolve()
    protected = [REPO_ROOT / "data" / name for name in ("tracking", "processed", "raw")]
    protected.append(input_root.resolve())
    for root in protected:
        root = root.resolve()
        if output_root == root or output_root.is_relative_to(root) or root.is_relative_to(output_root):
            raise ValueError(f"v2 output must be separate from {root}: {output_root}")


def load_videos(metadata_path: Path, input_root: Path, selected: Path | None = None) -> list[tuple[dict, Path]]:
    if not metadata_path.is_file():
        raise ValueError(f"Video metadata not found: {metadata_path}")
    input_root = input_root.resolve()
    selected = selected.resolve() if selected is not None else None
    videos = []
    seen_ids = set()
    for line_number, line in enumerate(metadata_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
            for key in ("video_id", "camera_id"):
                value = record[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{key} must be a nonempty string")
                if "/" in value or "\\" in value or value in {".", ".."}:
                    raise ValueError(f"{key} cannot contain path separators")
            video_id = record["video_id"]
            if video_id in seen_ids:
                raise ValueError(f"duplicate video_id: {video_id}")
            relative = Path(record["path"])
            source = (input_root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not source.is_relative_to(input_root):
                raise ValueError("path must stay inside the input root")
        except (KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid metadata at {metadata_path}:{line_number}: {exc}") from exc
        seen_ids.add(video_id)
        # A selected video does not require unrelated manifest videos to be present locally.
        if selected is not None and source != selected:
            continue
        if not source.is_file():
            raise ValueError(f"Video not found for {video_id}: {source}")
        videos.append((record, source))
    if not videos:
        raise ValueError(f"No matching videos in {metadata_path}")
    return videos


def object_fields(class_id: int) -> dict:
    return {
        "object_type": "person" if class_id == 0 else "vehicle",
        "object_class": CLASS_NAMES[class_id],
        "detector_class_id": class_id,
    }


def draw_object(frame, track_id: str, box: list[int], class_id: int, confidence: float) -> None:
    x1, y1, x2, y2 = box
    color = (0, 255, 255) if class_id == 0 else (0, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
    label = f"{CLASS_NAMES[class_id]} {track_id} {confidence:.2f}"
    cv2.putText(frame, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def process_video(record: dict, source: Path, output_root: Path, args, tracks_file, boxes_file) -> tuple[int, int]:
    """Use one fresh, standard ByteTrack per video; bbox labels are per-observation."""
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"Cannot read video or invalid FPS/dimensions: {source}")
        for key, actual in (("fps", fps), ("width", width), ("height", height)):
            if key in record:
                declared = float(record[key])
                if not math.isfinite(declared) or abs(declared - actual) > (0.02 if key == "fps" else 0):
                    raise ValueError(f"{key} in metadata disagrees with {source}: {record[key]} != {actual}")

        model = YOLO(str(args.model))
        for class_id in args.classes:
            if model.names.get(class_id) != CLASS_NAMES[class_id]:
                raise ValueError(f"Model class {class_id} must be {CLASS_NAMES[class_id]!r}")
        video_id, camera_id = record["video_id"], record["camera_id"]
        annotated_path = output_root / "videos" / f"{video_id}.mp4"
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create annotated video: {annotated_path}")

        tracks: dict[str, dict] = {}
        exported_ids: dict[int, int] = {}
        class_scores = defaultdict(Counter)
        class_counts = defaultdict(Counter)
        last_crop_frame: dict[str, int] = {}
        frame_index = box_count = 0
        while args.max_frames is None or frame_index < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            source_frame = frame.copy()
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=args.classes,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )[0]
            annotated_frame = source_frame.copy()
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for local_id, xyxy, confidence, class_id in zip(
                    boxes.id.int().cpu().tolist(),
                    boxes.xyxy.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.cls.int().cpu().tolist(),
                    strict=True,
                ):
                    if class_id not in args.classes or (args.target_id is not None and local_id != args.target_id):
                        continue
                    if not all(math.isfinite(value) for value in [*xyxy, confidence]):
                        continue
                    x1, y1, x2, y2 = [
                        max(0, min(limit, round(value)))
                        for value, limit in zip(xyxy, (width, height, width, height), strict=True)
                    ]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    export_id = exported_ids.setdefault(local_id, len(exported_ids) + 1)
                    track_id = f"{camera_id}_{video_id}_v2_track_{export_id:06d}"
                    timestamp = round((frame_index - 1) / fps, 3)
                    crop_dir = Path("tracks") / track_id
                    track = tracks.setdefault(
                        track_id,
                        {
                            "tracking_version": "2.0",
                            "track_id": track_id,
                            "bytetrack_id": local_id,
                            "camera_id": camera_id,
                            "video_id": video_id,
                            "start_frame": frame_index,
                            "end_frame": frame_index,
                            "start_time": timestamp,
                            "end_time": timestamp,
                            "crop_dir": crop_dir.as_posix(),
                            "detection_count": 0,
                        },
                    )
                    track.update(end_frame=frame_index, end_time=timestamp)
                    track["detection_count"] += 1
                    class_scores[track_id][class_id] += confidence
                    class_counts[track_id][class_id] += 1
                    box_record = {
                        "tracking_version": "2.0",
                        "track_id": track_id,
                        "bytetrack_id": local_id,
                        "camera_id": camera_id,
                        "video_id": video_id,
                        **object_fields(class_id),
                        "frame_id": frame_index,
                        "timestamp": timestamp,
                        "bbox": [x1, y1, x2, y2],
                        "confidence": round(confidence, 4),
                    }
                    if frame_index - last_crop_frame.get(track_id, -args.crop_every) >= args.crop_every:
                        relative = crop_dir / f"frame_{frame_index:06d}.jpg"
                        destination = output_root / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(destination), source_frame[y1:y2, x1:x2]):
                            raise RuntimeError(f"Cannot write crop: {destination}")
                        box_record["crop_path"] = relative.as_posix()
                        track.setdefault("representative_crop", relative.as_posix())
                        last_crop_frame[track_id] = frame_index
                    boxes_file.write(json.dumps(box_record, ensure_ascii=False) + "\n")
                    box_count += 1
                    draw_object(annotated_frame, track_id, box_record["bbox"], class_id, confidence)
            writer.write(annotated_frame)
            if frame_index % 100 == 0:
                print(f"{video_id}: processed {frame_index} frames, {len(tracks)} tracks", flush=True)

        if frame_index == 0:
            raise RuntimeError(f"No frames decoded: {source}")
        for track_id, track in tracks.items():
            # Summary labels use confidence-weighted votes; they do not modify ByteTrack association.
            dominant = max(class_scores[track_id], key=lambda key: (class_scores[track_id][key], -key))
            track.update(object_fields(dominant))
            track["class_observations"] = {
                CLASS_NAMES[key]: count for key, count in sorted(class_counts[track_id].items())
            }
            track["class_changed"] = len(class_counts[track_id]) > 1
            track["mixed_object_types"] = 0 in class_counts[track_id] and len(class_counts[track_id]) > 1
            tracks_file.write(json.dumps(track, ensure_ascii=False) + "\n")
        counts = Counter(track["object_class"] for track in tracks.values())
        print(f"{video_id}: {frame_index} frames, {len(tracks)} tracks, {box_count} boxes; {dict(counts)}", flush=True)
        return len(tracks), box_count
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    suffix = "demo" if args.demo else ""
    input_root = (args.input_root or REPO_ROOT / "data" / "processed" / suffix).resolve()
    output_root = (args.output_root or REPO_ROOT / "data" / "tracking_v2" / suffix).resolve()
    metadata_path = (args.metadata or input_root / "metadata" / "videos.jsonl").resolve()
    try:
        validate_output_root(output_root, input_root)
        if not args.model.is_file():
            raise ValueError(f"Model not found: {args.model}; supply --model with local COCO weights")
        videos = load_videos(metadata_path, input_root, args.input_video)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    metadata_output = output_root / "metadata"
    metadata_output.mkdir(parents=True, exist_ok=True)
    # Snapshot only the selected input videos so the v2 selector can follow exactly this run.
    with (metadata_output / "videos.jsonl").open("w", encoding="utf-8") as target:
        for record, _ in videos:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "tracking_version": "2.0",
        "input_root": str(input_root),
        "input_metadata": str(metadata_path),
        "model": str(args.model.resolve()),
        "tracker": "bytetrack.yaml",
        "classes": args.classes,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "crop_every": args.crop_every,
        "max_frames": args.max_frames,
    }
    (metadata_output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (
        (metadata_output / "tracks.jsonl").open("w", encoding="utf-8") as tracks_file,
        (metadata_output / "boxes.jsonl").open("w", encoding="utf-8") as boxes_file,
    ):
        for record, source in videos:
            process_video(record, source, output_root, args, tracks_file, boxes_file)
    print(f"Tracking v2 output: {output_root}")


if __name__ == "__main__":
    main()
