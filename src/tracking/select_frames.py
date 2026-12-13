"""Select clear, sufficiently large person crops for the attributes stage."""

import argparse
import hashlib
import json
import math
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]


def track_artifact_name(track_id: str) -> str:
    """Bound on-disk folder length while metadata keeps the complete source ID."""
    return "track_" + hashlib.sha256(track_id.encode("utf-8")).hexdigest()[:20]


def prepare_v3_artifact_directories(output_root: Path) -> None:
    """Create both object groups, including groups with no detections in this run."""
    for artifact in ("frames", "tracks"):
        for group in ("persons", "vehicles"):
            (output_root / artifact / group).mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use data/processed/demo and data/tracking/demo")
    parser.add_argument("--max-frames", type=int, default=3, help="Maximum selected frames per track")
    parser.add_argument("--min-width", type=int, default=48, help="Minimum bbox width in pixels")
    parser.add_argument("--min-height", type=int, default=96, help="Minimum bbox height in pixels")
    parser.add_argument("--min-area-ratio", type=float, default=0.005, help="Minimum bbox area / video frame area")
    parser.add_argument("--min-candidates", type=int, default=5, help="Minimum qualifying frames to keep a track")
    parser.add_argument("--min-gap", type=int, default=12, help="Minimum distance between selected frame IDs")
    args = parser.parse_args()
    if args.max_frames < 1 or args.min_width < 1 or args.min_height < 1:
        parser.error("--max-frames, --min-width and --min-height must be positive")
    if not 0 <= args.min_area_ratio < 1 or args.min_candidates < 1 or args.min_gap < 0:
        parser.error("--min-area-ratio must be in [0, 1); --min-candidates positive; --min-gap nonnegative")
    return args


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Required metadata not found: {path}")
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}")
        records.append(record)
    return records


def safe_output_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    frames_root = (root / "frames").resolve()
    if not path.is_relative_to(frames_root):
        raise ValueError(f"Frame path outside {frames_root}: {relative}")
    return path


def score_crop(crop, area_ratio: float, confidence: float) -> tuple[float, float, float]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    sharpness_score = min(math.log1p(sharpness) / math.log1p(500), 1.0)
    area_score = min(area_ratio / 0.04, 1.0)
    exposure_score = max(0.0, 1.0 - abs(brightness - 127.5) / 127.5)
    score = 0.35 * confidence + 0.25 * area_score + 0.25 * sharpness_score + 0.15 * exposure_score
    return score, sharpness, brightness


def choose_candidates(candidates: list[dict], max_frames: int, min_gap: int, *, prefer_coverage=False) -> list[dict]:
    if prefer_coverage:
        ranked = choose_candidates(candidates, max_frames, min_gap)
        if len(ranked) >= min(2, max_frames):
            return ranked
        # With sparse sampling a middle frame can block two valid endpoint
        # frames. Maximize count first, then total quality, under the same gap.
        timeline = sorted(candidates, key=lambda item: item["frame_id"])
        ids = [item["frame_id"] for item in timeline]
        previous = [bisect_right(ids, fid - min_gap, hi=index) for index, fid in enumerate(ids)]
        states = [[None] * (max_frames + 1) for _ in range(len(timeline) + 1)]
        states[0][0] = (0.0, ())
        for index, item in enumerate(timeline, 1):
            states[index][0] = (0.0, ())
            for count in range(1, max_frames + 1):
                best = states[index - 1][count]
                base = states[previous[index - 1]][count - 1]
                if base is not None:
                    selected = (base[0] + item["quality_score"], (*base[1], index - 1))
                    if best is None or selected[0] > best[0]:
                        best = selected
                states[index][count] = best
        for count in range(max_frames, 0, -1):
            best = states[-1][count]
            if best is not None:
                return sorted((timeline[index] for index in best[1]), key=lambda item: -item["quality_score"])
        return []
    ordered = sorted(candidates, key=lambda item: (-item["quality_score"], item["frame_id"]))
    selected = []
    for candidate in ordered:
        if all(abs(candidate["frame_id"] - item["frame_id"]) >= min_gap for item in selected):
            selected.append(candidate)
            if len(selected) == max_frames:
                break
    return selected


@contextmanager
def open_video_capture(source: Path):
    """Context manager ensuring cv2.VideoCapture is properly released even on error."""
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {source}")
        yield capture
    finally:
        capture.release()


def select_for_video(
    video: dict,
    source: Path,
    boxes: list[dict],
    track_ids: set[str],
    output_root: Path,
    args: argparse.Namespace,
) -> list[dict]:
    by_frame = defaultdict(list)
    for box in boxes:
        by_frame[box["frame_id"]].append(box)
    candidates = defaultdict(list)
    with open_video_capture(source) as capture:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions: {source}")
        frame_id = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_id += 1
            for box in by_frame.get(frame_id, []):
                x1, y1, x2, y2 = box["bbox"]
                x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
                y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
                box_width, box_height = x2 - x1, y2 - y1
                area_ratio = box_width * box_height / (width * height)
                if box_width < args.min_width or box_height < args.min_height:
                    continue
                if area_ratio < args.min_area_ratio:
                    continue
                score, sharpness, brightness = score_crop(frame[y1:y2, x1:x2], area_ratio, float(box["confidence"]))
                candidates[box["track_id"]].append(
                    {
                        "track_id": box["track_id"],
                        "camera_id": box["camera_id"],
                        "video_id": box["video_id"],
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
        if any(item_frame > frame_id for item_frame in by_frame):
            raise ValueError(f"boxes.jsonl references a frame beyond the end of {source}")

    chosen = []
    for track_id in sorted(track_ids):
        qualifying = candidates[track_id]
        if len(qualifying) < args.min_candidates:
            continue
        for rank, item in enumerate(choose_candidates(qualifying, args.max_frames, args.min_gap), 1):
            relative_path = (Path("frames") / track_id / f"frame_{item['frame_id']:06d}.jpg").as_posix()
            chosen.append(
                {
                    **item,
                    "rank": rank,
                    "quality_score": round(item["quality_score"], 4),
                    "sharpness": round(item["sharpness"], 2),
                    "brightness": round(item["brightness"], 2),
                    "area_ratio": round(item["area_ratio"], 6),
                    "frame_path": relative_path,
                }
            )

    if chosen:
        selected_by_frame = defaultdict(list)
        for item in chosen:
            selected_by_frame[item["frame_id"]].append(item)
        with open_video_capture(source) as capture:
            frame_id = 0
            while frame_id < max(selected_by_frame):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read selected frame from {source}")
                frame_id += 1
                for item in selected_by_frame.get(frame_id, []):
                    x1, y1, x2, y2 = item["bbox"]
                    destination = safe_output_path(output_root, item["frame_path"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(destination), frame[y1:y2, x1:x2]):
                        raise RuntimeError(f"Cannot write selected frame: {destination}")
    print(f"{video['video_id']}: {len(track_ids)} tracks -> {len({item['track_id'] for item in chosen})} selected")
    return chosen


def main() -> None:
    args = parse_args()
    processed_root = REPO_ROOT / "data" / "processed" / ("demo" if args.demo else "")
    output_root = REPO_ROOT / "data" / "tracking" / ("demo" if args.demo else "")
    videos = read_jsonl(processed_root / "metadata" / "videos.jsonl")
    tracks = read_jsonl(output_root / "metadata" / "tracks.jsonl")
    boxes = read_jsonl(output_root / "metadata" / "boxes.jsonl")
    tracks_by_video = defaultdict(set)
    for track in tracks:
        track_id = track["track_id"]
        if not isinstance(track_id, str) or not track_id or "/" in track_id or "\\" in track_id:
            raise ValueError(f"Invalid track_id: {track_id}")
        tracks_by_video[track["video_id"]].add(track_id)
    boxes_by_video = defaultdict(list)
    for box in boxes:
        if box["track_id"] not in tracks_by_video[box["video_id"]]:
            raise ValueError(f"Box refers to unknown track: {box['track_id']}")
        boxes_by_video[box["video_id"]].append(box)

    selected = []
    seen_video_ids = set()
    for video in videos:
        video_id = video["video_id"]
        if video_id in seen_video_ids:
            raise ValueError(f"Duplicate video_id: {video_id}")
        seen_video_ids.add(video_id)
        relative_source = Path(video["path"])
        source = (processed_root / relative_source).resolve()
        if not source.is_relative_to(processed_root.resolve()) or not source.is_file():
            raise ValueError(f"Invalid or missing video path: {source}")
        selected.extend(
            select_for_video(video, source, boxes_by_video[video_id], tracks_by_video[video_id], output_root, args)
        )
    if set(tracks_by_video) - seen_video_ids:
        raise ValueError("Some tracks have no matching entry in videos.jsonl")

    frames_metadata = output_root / "metadata" / "frames.jsonl"
    previous = read_jsonl(frames_metadata) if frames_metadata.exists() else []
    new_paths = {item["frame_path"] for item in selected}
    temporary = frames_metadata.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for item in selected:
            target.write(json.dumps(item, ensure_ascii=False) + "\n")
    temporary.replace(frames_metadata)
    for item in previous:
        old_path = item["frame_path"]
        if old_path not in new_paths:
            safe_output_path(output_root, old_path).unlink(missing_ok=True)
    print(f"Saved {len(selected)} representative frames to {frames_metadata}")


if __name__ == "__main__":
    main()
