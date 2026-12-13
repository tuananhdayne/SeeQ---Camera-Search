"""Select representative person/vehicle crops from isolated tracking v2 outputs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2

if __package__:
    from .select_frames import (
        choose_candidates,
        open_video_capture,
        read_jsonl,
        safe_output_path,
        score_crop,
        track_artifact_name,
    )
    from .YOLOv8_ByteTrack_v2 import REPO_ROOT, load_videos, validate_output_root
else:
    from select_frames import (
        choose_candidates,
        open_video_capture,
        read_jsonl,
        safe_output_path,
        score_crop,
        track_artifact_name,
    )
    from YOLOv8_ByteTrack_v2 import REPO_ROOT, load_videos, validate_output_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--tracking-root", type=Path, help="Default: data/tracking_v2[/demo]")
    parser.add_argument("--input-root", type=Path, help="Override the video root recorded in metadata/run.json")
    parser.add_argument("--max-frames", type=int, default=3, help="Maximum selected crops per track")
    parser.add_argument("--min-width", type=int, default=48)
    parser.add_argument("--person-min-height", type=int, default=96)
    parser.add_argument("--vehicle-min-height", type=int, default=48)
    parser.add_argument("--min-area-ratio", type=float, default=0.005)
    parser.add_argument("--min-candidates", type=int, default=5)
    parser.add_argument("--min-gap", type=int, default=12)
    args = parser.parse_args(argv)
    if min(args.max_frames, args.min_width, args.person_min_height, args.vehicle_min_height, args.min_candidates) < 1:
        parser.error("Frame counts and minimum dimensions must be positive")
    if not 0 <= args.min_area_ratio < 1 or args.min_gap < 0:
        parser.error("--min-area-ratio must be in [0, 1) and --min-gap must be nonnegative")
    return args


def select_for_video(source: Path, boxes: list[dict], tracks: dict[str, dict], output_root: Path, args, progress=None) -> list[dict]:
    """Score actual source crops, using separate height thresholds for people and vehicles."""
    by_frame = defaultdict(list)
    for box in boxes:
        by_frame[box["frame_id"]].append(box)
    candidates = defaultdict(list)
    if not boxes:
        return []
    with open_video_capture(source) as capture:
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions: {source}")
        frame_id = 0
        while frame_id < max(by_frame):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"boxes.jsonl references a frame beyond the end of {source}")
            frame_id += 1
            if progress is not None:
                progress(70 * frame_id / max(by_frame), {"scanned_frames": frame_id, "total_frames": max(by_frame)})
            for box in by_frame.get(frame_id, []):
                track = tracks[box["track_id"]]
                # Preserve uncertain tracks in tracking metadata, but do not pass mixed person/vehicle crops downstream.
                if track["mixed_object_types"]:
                    continue
                x1, y1, x2, y2 = box["bbox"]
                x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
                y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
                box_width, box_height = x2 - x1, y2 - y1
                area_ratio = box_width * box_height / (width * height)
                min_height = args.person_min_height if track["object_type"] == "person" else args.vehicle_min_height
                if box_width < args.min_width or box_height < min_height or area_ratio < args.min_area_ratio:
                    continue
                score, sharpness, brightness = score_crop(frame[y1:y2, x1:x2], area_ratio, float(box["confidence"]))
                candidates[box["track_id"]].append(
                    {
                        "tracking_version": "2.0",
                        "track_id": box["track_id"],
                        "camera_id": box["camera_id"],
                        "video_id": box["video_id"],
                        "object_type": track["object_type"],
                        "object_class": track["object_class"],
                        "detector_class_id": track["detector_class_id"],
                        "observed_object_class": box["object_class"],
                        "observed_class_id": box["detector_class_id"],
                        "frame_id": frame_id,
                        "timestamp": box["timestamp"],
                        "bbox": [x1, y1, x2, y2],
                        "confidence": box["confidence"],
                        "quality_score": score,
                        "sharpness": sharpness,
                        "brightness": brightness,
                        "area_ratio": area_ratio,
                    }
                )

    chosen = []
    for track_id in sorted(tracks):
        qualifying = candidates[track_id]
        track = tracks[track_id]
        ratio = track.get("analysis_fps", 1) / track.get("source_fps", 1)
        minimum_candidates = max(2, math.ceil(args.min_candidates * ratio)) if ratio < 1 else args.min_candidates
        if len(qualifying) < minimum_candidates:
            continue
        folder = track_artifact_name(track_id) if tracks[track_id].get("tracking_version") == "3.0" else track_id
        frames_root = Path("frames")
        if tracks[track_id].get("tracking_version") == "3.0":
            group = "persons" if tracks[track_id]["object_type"] == "person" else "vehicles"
            frames_root /= group
        for rank, item in enumerate(choose_candidates(qualifying, args.max_frames, args.min_gap, prefer_coverage=ratio < 1), 1):
            chosen.append(
                {
                    **item,
                    "rank": rank,
                    "quality_score": round(item["quality_score"], 4),
                    "sharpness": round(item["sharpness"], 2),
                    "brightness": round(item["brightness"], 2),
                    "area_ratio": round(item["area_ratio"], 6),
                    "frame_path": (frames_root / folder / f"frame_{item['frame_id']:06d}.jpg").as_posix(),
                }
            )
    if chosen:
        selected_by_frame = defaultdict(list)
        for item in chosen:
            selected_by_frame[item["frame_id"]].append(item)
        with open_video_capture(source) as capture:
            saved_crops = 0
            for frame_id in range(1, max(selected_by_frame) + 1):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read selected frame from {source}")
                for item in selected_by_frame.get(frame_id, []):
                    x1, y1, x2, y2 = item["bbox"]
                    destination = safe_output_path(output_root, item["frame_path"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(destination), frame[y1:y2, x1:x2]):
                        raise RuntimeError(f"Cannot write selected crop: {destination}")
                    saved_crops += 1
                if progress is not None:
                    progress(70 + 30 * frame_id / max(selected_by_frame), {"selected_crops": len(chosen), "saved_crops": saved_crops})
    return chosen


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    suffix = "demo" if args.demo else ""
    output_root = (args.tracking_root or REPO_ROOT / "data" / "tracking_v2" / suffix).resolve()
    metadata_root = output_root / "metadata"
    run = json.loads((metadata_root / "run.json").read_text(encoding="utf-8"))
    if run.get("tracking_version") != "2.0":
        raise ValueError("Expected tracking v2 run metadata")
    input_root = (args.input_root or Path(run["input_root"])).resolve()
    validate_output_root(output_root, input_root)
    videos = load_videos(metadata_root / "videos.jsonl", input_root)
    tracks = read_jsonl(metadata_root / "tracks.jsonl")
    boxes = read_jsonl(metadata_root / "boxes.jsonl")
    tracks_by_id = {}
    tracks_by_video = defaultdict(dict)
    for track in tracks:
        track_id = track["track_id"]
        if (
            not isinstance(track_id, str)
            or not track_id
            or "/" in track_id
            or "\\" in track_id
            or track_id in tracks_by_id
        ):
            raise ValueError(f"Invalid or duplicate track_id: {track_id}")
        if track.get("tracking_version") != "2.0" or track.get("object_type") not in {"person", "vehicle"}:
            raise ValueError(f"Expected person/vehicle tracking v2 record: {track_id}")
        tracks_by_id[track_id] = track
        tracks_by_video[track["video_id"]][track_id] = track
    boxes_by_video = defaultdict(list)
    for box in boxes:
        track = tracks_by_id.get(box["track_id"])
        if track is None or (track["video_id"], track["camera_id"]) != (box["video_id"], box["camera_id"]):
            raise ValueError(f"Box refers to an unknown or mismatched track: {box['track_id']}")
        if not isinstance(box["frame_id"], int) or box["frame_id"] < 1:
            raise ValueError("frame_id must be a positive integer")
        boxes_by_video[box["video_id"]].append(box)
    if set(tracks_by_video) - {video["video_id"] for video, _ in videos}:
        raise ValueError("Some tracks have no matching video in the v2 input snapshot")
    selected = []
    for video, source in videos:
        chosen = select_for_video(
            source, boxes_by_video[video["video_id"]], tracks_by_video[video["video_id"]], output_root, args
        )
        selected.extend(chosen)
        mixed = sum(track["mixed_object_types"] for track in tracks_by_video[video["video_id"]].values())
        print(
            f"{video['video_id']}: {len({item['track_id'] for item in chosen})} selected tracks, {mixed} mixed tracks excluded"
        )
    frames_metadata = metadata_root / "frames.jsonl"
    previous = read_jsonl(frames_metadata) if frames_metadata.exists() else []
    new_paths = {item["frame_path"] for item in selected}
    temporary = frames_metadata.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for item in selected:
            target.write(json.dumps(item, ensure_ascii=False) + "\n")
    temporary.replace(frames_metadata)
    for item in previous:
        if item["frame_path"] not in new_paths:
            safe_output_path(output_root, item["frame_path"]).unlink(missing_ok=True)
    print(f"Saved {len(selected)} representative crops to {frames_metadata}")


if __name__ == "__main__":
    main()
