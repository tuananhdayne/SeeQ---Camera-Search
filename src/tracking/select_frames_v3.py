"""Select representative v3 crops and preserve local/global identity metadata."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

if __package__:
    from .select_frames import prepare_v3_artifact_directories, read_jsonl, safe_output_path
    from .select_frames_v2 import select_for_video
    from .YOLOv8_ByteTrack_v2 import REPO_ROOT, load_videos
    from .YOLOv8_ByteTrack_v3 import validate_output_root, write_jsonl
else:
    from select_frames import prepare_v3_artifact_directories, read_jsonl, safe_output_path
    from select_frames_v2 import select_for_video
    from YOLOv8_ByteTrack_v2 import REPO_ROOT, load_videos
    from YOLOv8_ByteTrack_v3 import validate_output_root, write_jsonl


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--tracking-root", type=Path)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--max-frames", type=int, default=3)
    parser.add_argument("--min-width", type=int, default=48)
    parser.add_argument("--person-min-height", type=int, default=96)
    parser.add_argument("--vehicle-min-height", type=int, default=48)
    parser.add_argument("--min-area-ratio", type=float, default=0.005)
    parser.add_argument("--min-candidates", type=int, default=5)
    parser.add_argument("--min-gap", type=int, default=12)
    args = parser.parse_args(argv)
    if min(args.max_frames, args.min_width, args.person_min_height, args.vehicle_min_height, args.min_candidates) < 1:
        parser.error("Sizes and counts must be positive")
    if not 0 <= args.min_area_ratio < 1 or args.min_gap < 0:
        parser.error("Invalid area ratio or frame gap")
    return args


def select_run(root, args, input_root=None, progress=None):
    """Select crops from a completed v3 run without parsing CLI arguments."""
    root = Path(root).resolve()
    metadata = root / "metadata"
    run = json.loads((metadata / "run.json").read_text(encoding="utf-8"))
    if run.get("tracking_version") != "3.0" or run.get("status") != "complete":
        raise ValueError("Selector requires a completed tracking v3 run")
    input_root = (input_root or Path(run["input_root"])).resolve()
    validate_output_root(root, input_root)
    prepare_v3_artifact_directories(root)
    videos = load_videos(metadata / "videos.jsonl", input_root)
    tracks = read_jsonl(metadata / "tracks.jsonl")
    by_id, by_video, boxes_by_video = {}, defaultdict(dict), defaultdict(list)
    for track in tracks:
        track_id = track["track_id"]
        if not isinstance(track_id, str) or not track_id or "/" in track_id or "\\" in track_id or track_id in by_id:
            raise ValueError(f"Invalid or duplicate track: {track_id}")
        if track.get("tracking_version") != "3.0" or track.get("object_type") not in {"person", "vehicle"}:
            raise ValueError(f"Expected v3 track: {track_id}")
        by_id[track_id] = track
        by_video[track["video_id"]][track_id] = track
    for box in read_jsonl(metadata / "boxes.jsonl"):
        track = by_id.get(box["track_id"])
        if track is None or (track["camera_id"], track["video_id"]) != (box["camera_id"], box["video_id"]):
            raise ValueError(f"Unknown or mismatched track: {box['track_id']}")
        if not isinstance(box["frame_id"], int) or box["frame_id"] < 1:
            raise ValueError("frame_id must be positive")
        boxes_by_video[box["video_id"]].append(box)
    if set(by_video) - {record["video_id"] for record, _ in videos}:
        raise ValueError("Some tracks have no matching video")
    selected = []
    for record, source in videos:
        chosen = select_for_video(source, boxes_by_video[record["video_id"]], by_video[record["video_id"]], root, args, progress=progress)
        for item in chosen:
            track = by_id[item["track_id"]]
            item.update(tracking_version="3.0", run_id=track["run_id"], global_id=track["global_id"])
        selected.extend(chosen)
    frames_path = metadata / "frames.jsonl"
    try:
        previous = read_jsonl(frames_path) if frames_path.exists() else []
    except json.JSONDecodeError:
        previous = []  # A stopped selector can rebuild evidence from completed boxes/tracks.
    temporary = frames_path.with_suffix(".jsonl.tmp")
    write_jsonl(temporary, selected)
    temporary.replace(frames_path)
    current_paths = {item["frame_path"] for item in selected}
    for item in previous:
        if item["frame_path"] not in current_paths:
            safe_output_path(root, item["frame_path"]).unlink(missing_ok=True)
    print(f"Saved {len(selected)} v3 representative crops to {frames_path}")
    return selected


def main(argv=None):
    args = parse_args(argv)
    root = args.tracking_root or REPO_ROOT / "data/tracking_v3" / ("demo" if args.demo else "")
    select_run(root, args, args.input_root)


if __name__ == "__main__":
    main()
