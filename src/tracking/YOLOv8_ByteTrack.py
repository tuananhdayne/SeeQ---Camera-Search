"""Track people from processed video metadata with YOLOv8 and ByteTrack."""

# ruff: noqa: N999 (keep the existing script filename)

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL = Path(__file__).with_name("yolov8n.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_video", nargs="?", type=Path, help="Process only this video from videos.jsonl")
    parser.add_argument("--demo", action="store_true", help="Use the data/processed/demo and data/tracking/demo flow")
    parser.add_argument("--metadata", type=Path, help="Override the input videos.jsonl path")
    parser.add_argument("--output-root", type=Path, help="Override the tracking output directory")
    parser.add_argument("--target-id", type=int, help="Only export this local ByteTrack ID")
    parser.add_argument("--model", type=Path, default=LOCAL_MODEL if LOCAL_MODEL.is_file() else Path("yolov8n.pt"))
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-every", type=int, default=30, help="Save a crop at least once per N frames per track")
    args = parser.parse_args()
    if args.target_id is not None and args.target_id < 1:
        parser.error("--target-id must be a positive integer")
    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")
    if args.imgsz < 32 or args.crop_every < 1:
        parser.error("--imgsz must be at least 32 and --crop-every must be positive")
    return args


def load_videos(metadata_path: Path, input_root: Path, selected: Path | None) -> list[tuple[dict, Path]]:
    if not metadata_path.is_file():
        raise ValueError(f"Video metadata not found: {metadata_path}")
    videos = []
    seen_ids = set()
    for line_number, line in enumerate(metadata_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            video_id = record["video_id"]
            camera_id = record["camera_id"]
            relative_path = Path(record["path"])
            if not all(isinstance(value, str) and value for value in (video_id, camera_id)):
                raise ValueError("video_id and camera_id must be nonempty strings")
            if any("/" in value or "\\" in value or value in {".", ".."} for value in (video_id, camera_id)):
                raise ValueError("video_id and camera_id cannot contain path separators")
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError("path must be relative to the processed directory")
            if video_id in seen_ids:
                raise ValueError(f"duplicate video_id: {video_id}")
        except (KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid metadata at {metadata_path}:{line_number}: {exc}") from exc
        seen_ids.add(video_id)
        source = (input_root / relative_path).resolve()
        if not source.is_file():
            raise ValueError(f"Video not found for {video_id}: {source}")
        if selected is None or source == selected:
            videos.append((record, source))
    if not videos:
        raise ValueError(f"No matching videos in {metadata_path}")
    return videos


def draw_person(frame, track_id: str, box: list[int], confidence: float) -> None:
    x1, y1, x2, y2 = box
    color = (0, 255, 255)  # Yellow in BGR format
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
    label = f"person {track_id} {confidence:.2f}"
    cv2.putText(frame, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def process_video(record: dict, source: Path, output_root: Path, args, tracks_file, boxes_file) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input video: {source}")
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid FPS or dimensions: {source}")
        for key, actual in (("fps", fps), ("width", width), ("height", height)):
            if key in record and abs(float(record[key]) - actual) > (0.02 if key == "fps" else 0):
                raise ValueError(f"{key} in metadata disagrees with {source}: {record[key]} != {actual}")

        video_id = record["video_id"]
        camera_id = record["camera_id"]
        annotated_path = output_root / "videos" / f"{video_id}.mp4"
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create annotated video: {annotated_path}")

        model = YOLO(str(args.model))  # A fresh tracker keeps local IDs separate between videos.
        tracks: dict[str, dict] = {}
        exported_ids: dict[int, int] = {}
        last_crop_frame: dict[str, int] = {}
        frame_index = 0
        box_count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            source_frame = frame.copy()
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )[0]
            annotated_frame = source_frame.copy()
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for local_id, xyxy, confidence in zip(
                    boxes.id.int().cpu().tolist(), boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()
                ):
                    if args.target_id is not None and local_id != args.target_id:
                        continue
                    x1, y1, x2, y2 = (
                        max(0, min(width, round(xyxy[0]))),
                        max(0, min(height, round(xyxy[1]))),
                        max(0, min(width, round(xyxy[2]))),
                        max(0, min(height, round(xyxy[3]))),
                    )
                    if x2 <= x1 or y2 <= y1:
                        continue
                    export_id = exported_ids.setdefault(local_id, len(exported_ids) + 1)
                    track_id = f"{camera_id}_{video_id}_track_{export_id:06d}"
                    timestamp = round((frame_index - 1) / fps, 3)
                    crop_dir = Path("tracks") / track_id
                    track = tracks.setdefault(
                        track_id,
                        {
                            "track_id": track_id,
                            "bytetrack_id": local_id,
                            "camera_id": camera_id,
                            "video_id": video_id,
                            "object_type": "person",
                            "start_frame": frame_index,
                            "end_frame": frame_index,
                            "start_time": timestamp,
                            "end_time": timestamp,
                            "crop_dir": crop_dir.as_posix(),
                        },
                    )
                    track["end_frame"] = frame_index
                    track["end_time"] = timestamp
                    box_record = {
                        "track_id": track_id,
                        "bytetrack_id": local_id,
                        "camera_id": camera_id,
                        "video_id": video_id,
                        "frame_id": frame_index,
                        "timestamp": timestamp,
                        "bbox": [x1, y1, x2, y2],
                        "confidence": round(confidence, 4),
                    }
                    if frame_index - last_crop_frame.get(track_id, -args.crop_every) >= args.crop_every:
                        crop_relative = crop_dir / f"frame_{frame_index:06d}.jpg"
                        crop_path = output_root / crop_relative
                        crop_path.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(crop_path), source_frame[y1:y2, x1:x2]):
                            raise RuntimeError(f"Cannot write crop: {crop_path}")
                        box_record["crop_path"] = crop_relative.as_posix()
                        track.setdefault("representative_crop", crop_relative.as_posix())
                        last_crop_frame[track_id] = frame_index
                    boxes_file.write(json.dumps(box_record, ensure_ascii=False) + "\n")
                    box_count += 1
                    draw_person(annotated_frame, track_id, box_record["bbox"], confidence)
            writer.write(annotated_frame)

        for track in tracks.values():
            tracks_file.write(json.dumps(track, ensure_ascii=False) + "\n")
        print(f"{video_id}: {frame_index} frames, {len(tracks)} tracks, {box_count} boxes")
        return len(tracks), box_count
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    args = parse_args()
    processed_root = REPO_ROOT / "data" / "processed" / ("demo" if args.demo else "")
    output_root = (args.output_root or REPO_ROOT / "data" / "tracking" / ("demo" if args.demo else "")).resolve()
    metadata_path = (args.metadata or processed_root / "metadata" / "videos.jsonl").resolve()
    try:
        videos = load_videos(metadata_path, processed_root, args.input_video.resolve() if args.input_video else None)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    metadata_output = output_root / "metadata"
    metadata_output.mkdir(parents=True, exist_ok=True)
    with (metadata_output / "tracks.jsonl").open("w", encoding="utf-8") as tracks_file:
        with (metadata_output / "boxes.jsonl").open("w", encoding="utf-8") as boxes_file:
            for record, source in videos:
                process_video(record, source, output_root, args, tracks_file, boxes_file)
    print(f"Tracking output: {output_root}")


if __name__ == "__main__":
    main()
