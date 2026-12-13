"""Stage raw videos and metadata for tracking without changing video content."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = REPO_ROOT / "data" / "raw"
DEFAULT_PROCESSED_ROOT = REPO_ROOT / "data" / "processed"
VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".wmv"}
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help="Optional JSONL metadata at data/raw/metadata/videos.jsonl by default",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace staged videos and output metadata")
    parser.add_argument("--video-id", action="append", help="Process only this video_id; repeat to select several")
    args = parser.parse_args()
    return args


def read_source_manifest(path: Path) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}

    records: dict[str, dict[str, object]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}")

        video_id = validate_id(record.get("video_id"), field="video_id")
        if video_id in records:
            raise ValueError(f"Duplicate video_id at {path}:{line_number}: {video_id}")
        for field in ("camera_id", "start_time", "end_time"):
            value = record.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field} must be a nonempty string or null at {path}:{line_number}")
        if not isinstance(record.get("camera_id"), str):
            raise ValueError(f"camera_id is required at {path}:{line_number}")
        validate_id(record["camera_id"], field="camera_id")
        anonymized = record.get("anonymized")
        if anonymized is not None and not isinstance(anonymized, bool):
            raise ValueError(f"anonymized must be true, false, or null at {path}:{line_number}")
        records[video_id] = record
    return records


def discover_videos(raw_root: Path) -> list[tuple[str, Path]]:
    if not raw_root.is_dir():
        raise ValueError(f"Raw video directory not found: {raw_root}")
    files = [path for path in raw_root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES]
    return sorted((path.relative_to(raw_root).as_posix(), path) for path in files)


def infer_ids(source: Path) -> tuple[str, str]:
    stem = source.stem
    if stem.lower().startswith("camera_"):
        suffix = stem[len("camera_") :]
        first_part = suffix.split("_", maxsplit=1)[0]
        if first_part.isdigit():
            return stem, f"camera_{first_part}"
        stem = suffix
    video_id = stem
    camera_id = stem.split("_", maxsplit=1)[0]
    return video_id, camera_id


def validate_id(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"{field} must contain only letters, digits, '.', '_' or '-': {value!r}")
    return value


def probe_video(source: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"Invalid FPS or dimensions in video: {source}")
        ok, _ = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode the first frame: {source}")
        return {
            "fps": round(fps, 6),
            "width": width,
            "height": height,
        }
    finally:
        capture.release()


def build_records(
    processed_root: Path,
    files: list[tuple[str, Path]],
    source_metadata: dict[str, dict[str, object]],
) -> list[tuple[Path, Path, dict[str, object]]]:
    records = []
    seen_video_ids: set[str] = set()
    seen_destinations: set[str] = set()
    processed_root = processed_root.resolve()

    for _, source in files:
        inferred_video_id, inferred_camera_id = infer_ids(source)
        metadata = source_metadata.get(inferred_video_id, {})
        video_id = validate_id(metadata.get("video_id", inferred_video_id), field="video_id")
        camera_id = validate_id(metadata.get("camera_id", inferred_camera_id), field="camera_id")
        if video_id in seen_video_ids:
            raise ValueError(f"Duplicate video_id: {video_id}")
        seen_video_ids.add(video_id)

        destination_name = f"{video_id}{source.suffix.lower()}"
        if destination_name.casefold() in seen_destinations:
            raise ValueError(f"Output filename collision: {destination_name}")
        seen_destinations.add(destination_name.casefold())
        destination = processed_root / "videos" / destination_name
        output_relative = destination.relative_to(processed_root).as_posix()

        technical_metadata = probe_video(source)
        start_time = metadata.get("start_time")
        if start_time is not None:
            try:
                datetime.fromisoformat(start_time)
            except ValueError as exc:
                raise ValueError(f"start_time must be ISO 8601 for {video_id}: {start_time!r}") from exc
        record: dict[str, object] = {
            "video_id": video_id,
            "camera_id": camera_id,
            "start_time": start_time,
            "end_time": None,
            **technical_metadata,
            "path": output_relative,
            "anonymized": metadata.get("anonymized", False),
        }
        records.append((source, destination, record))

    return records


def calculate_end_time(start_time: str | None, frame_count: int, fps: float) -> str | None:
    if start_time is None:
        return None
    return (datetime.fromisoformat(start_time) + timedelta(seconds=frame_count / fps)).isoformat()


def write_jsonl_atomically(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            for record in records:
                temporary.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def copy_video_atomically(source: Path, destination: Path) -> int:
    """Copy the source unchanged, using indexed frame counts when available."""
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        count = None
        ffprobe = shutil.which("ffprobe")
        if ffprobe is not None:
            try:
                result = subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_frames",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(source),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if result.returncode == 0:
                    value = int(result.stdout.strip())
                    if value > 0:
                        count = value
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        if count is None:
            reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if math.isfinite(reported) and reported > 0 and abs(reported - round(reported)) < 0.001:
                count = round(reported)
        if count is None:
            count = 0
            while capture.read()[0]:
                count += 1
    finally:
        capture.release()
    if count == 0:
        raise ValueError(f"No frames decoded in {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return count


def main() -> None:
    args = parse_args()
    raw_root = args.raw_root.resolve()
    processed_root = args.processed_root.resolve()
    if raw_root == processed_root or raw_root in processed_root.parents:
        raise SystemExit("processed root must not be the raw directory or a child of it")

    source_manifest = (args.source_manifest or raw_root / "metadata" / "videos.jsonl").resolve()
    try:
        files = discover_videos(raw_root)
        if not files:
            raise ValueError(f"No supported videos found in {raw_root}")
        source_metadata = read_source_manifest(source_manifest)
        discovered = {infer_ids(source)[0] for _, source in files}
        if args.video_id:
            selected = set(args.video_id)
            available = set(source_metadata) if source_metadata else discovered
            if selected - available:
                raise ValueError(f"Unknown video_id(s): {', '.join(sorted(selected - available))}")
            source_metadata = {key: value for key, value in source_metadata.items() if key in selected}
            files = [(relative, source) for relative, source in files if infer_ids(source)[0] in selected]
        unknown_sources = set(source_metadata) - discovered
        if unknown_sources:
            raise ValueError(f"Manifest references missing video_id(s): {', '.join(sorted(unknown_sources))}")
        if source_metadata:
            files = [
                (relative_path, source) for relative_path, source in files if infer_ids(source)[0] in source_metadata
            ]

        records = build_records(processed_root, files, source_metadata)
        manifest_path = processed_root / "metadata" / "videos.jsonl"
        output_metadata = read_source_manifest(manifest_path)
        existing_outputs = [destination for _, destination, _ in records if destination.exists()]
        if manifest_path.exists():
            existing_outputs.append(manifest_path)
        if existing_outputs and not args.overwrite:
            first = existing_outputs[0]
            raise ValueError(f"Output already exists: {first}; pass --overwrite to replace staged outputs")

        for source, destination, record in records:
            frame_count = copy_video_atomically(source, destination)
            record["end_time"] = calculate_end_time(record["start_time"], frame_count, record["fps"])
            output_metadata[record["video_id"]] = record
            write_jsonl_atomically(manifest_path, list(output_metadata.values()))
            print(f"Completed {record['video_id']}: {frame_count} frames staged", flush=True)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Staged {len(records)} video(s) in {processed_root}")
    print(f"Metadata: {manifest_path}")
    for _, destination, record in records:
        print(f"{record['video_id']}: {record['width']}x{record['height']} at {record['fps']} fps -> {destination}")


if __name__ == "__main__":
    main()
