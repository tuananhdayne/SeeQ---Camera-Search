"""Prepare a small explicitly mocked search dataset for the local demo."""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

from src.services.search.json_repository import DatasetPaths

FIXTURE_ROOT = Path(__file__).parents[3] / "data" / "index" / "search_ui" / "fixtures"
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_VIDEO_ROOT = Path("data/videos")
DEFAULT_OUTPUT = Path("data/index/search_ui/demo")


def _probe_video(path: Path) -> dict | None:
    ffprobe = shutil.which("ffprobe")
    if not path.is_file() or not ffprobe:
        return None
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            check=True, capture_output=True, text=True,
        )
        payload = json.loads(result.stdout)
        stream = next(stream for stream in payload["streams"] if stream.get("codec_type") == "video")
        return {"width": int(stream["width"]), "height": int(stream["height"]), "duration": float(payload["format"]["duration"])}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, StopIteration, json.JSONDecodeError):
        return None


def _extract_frame(video_path: Path, time_ms: int, destination: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-ss", f"{time_ms / 1000:.3f}", "-i", str(video_path), "-frames:v", "1", str(destination)],
            check=True, capture_output=True,
        )
        return destination.is_file() and destination.stat().st_size > 0
    except (OSError, subprocess.SubprocessError):
        destination.unlink(missing_ok=True)
        return False


def _synthetic_png(destination: Path) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(b"\x00" + b"\x88\x88\x88" * 32 for _ in range(32))
    destination.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def prepare_mock_dataset(output_dir: Path, data_root: Path, video_root: Path | None = None) -> DatasetPaths:
    """Copy fixture A-F, then attach verified video frames when local tools/media exist."""
    output_dir, data_root = Path(output_dir).resolve(), Path(data_root).resolve()
    video_root = Path(video_root or DEFAULT_VIDEO_ROOT).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_video = video_root / "video1.mp4"
    probe = _probe_video(source_video)
    try:
        video_relative = source_video.relative_to(data_root).as_posix()
    except ValueError:
        # Keep the dataset valid and explicit when a caller points outside data_root.
        video_relative = (output_dir / "missing-video.mp4").relative_to(data_root).as_posix()
        probe = None

    width = int(probe["width"]) if probe else 640
    height = int(probe["height"]) if probe else 480
    duration_ms = round(float(probe["duration"]) * 1000) if probe else 6000
    videos = [json.loads(row) for row in (FIXTURE_ROOT / "videos.jsonl").read_text(encoding="utf-8").splitlines() if row.strip()]
    records = [json.loads(row) for row in (FIXTURE_ROOT / "records.jsonl").read_text(encoding="utf-8").splitlines() if row.strip()]
    manifest = json.loads((FIXTURE_ROOT / "manifest.json").read_text(encoding="utf-8"))

    for video in videos:
        video.update(video_path=video_relative, width=width, height=height, duration_ms=duration_ms, recorded_at=None)
    key_to_name = {}
    for record in records:
        key = tuple(record[name] for name in ("camera_id", "video_id", "run_id", "track_id"))
        for evidence in record["evidence"]:
            x1, y1, x2, y2 = evidence["bbox_xyxy"]
            evidence["bbox_xyxy"] = [x1 * width / 640, y1 * height / 480, x2 * width / 640, y2 * height / 480]
            filename = "_".join((*key, evidence["sample_id"])) + ".png"
            image_path = output_dir / "media" / filename
            image_relative = image_path.relative_to(data_root).as_posix()
            evidence["image_path"] = image_relative
            extracted = bool(probe and _extract_frame(source_video, evidence["time_ms"], image_path))
            if not extracted:
                _synthetic_png(image_path)
            key_to_name[(key, evidence["sample_id"])] = (image_path, extracted)

    videos_path, records_path, manifest_path = output_dir / "videos.jsonl", output_dir / "records.jsonl", output_dir / "manifest.json"
    videos_bytes = ("".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in videos)).encode("utf-8")
    records_bytes = ("".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in records)).encode("utf-8")
    videos_path.write_bytes(videos_bytes)
    records_path.write_bytes(records_bytes)
    manifest["sample_media"] = [
        {
            "key": dict(zip(("camera_id", "video_id", "run_id", "track_id"), key)),
            "sample_id": sample_id,
            "image_kind": "frame" if extracted else "unknown",
            "frame_width": width if extracted else None,
            "frame_height": height if extracted else None,
        }
        for (key, sample_id), (image_path, extracted) in sorted(key_to_name.items())
    ]
    manifest["source_hashes"] = {
        "videos.jsonl": hashlib.sha256(videos_bytes).hexdigest(),
        "records.jsonl": hashlib.sha256(records_bytes).hexdigest(),
    }
    manifest["video_source"] = {
        "path": video_relative,
        "sha256": hashlib.sha256(source_video.read_bytes()).hexdigest() if source_video.is_file() and probe else None,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    return DatasetPaths(videos=videos_path, records=records_path, manifest=manifest_path)


def prepare_attributes_dataset(
    output_dir: Path,
    data_root: Path,
    attributes_file: Path,
    video_path: Path | None = None,
) -> DatasetPaths:
    """Build a search dataset directly from VLM attributes and tracking crops."""
    output_dir, data_root = Path(output_dir).resolve(), Path(data_root).resolve()
    attributes_file = Path(attributes_file).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_path is None:
        video_path = data_root / "processed" / "demo" / "videos" / "video1.mp4"
    else:
        video_path = Path(video_path).resolve()

    probe = _probe_video(video_path)
    try:
        video_relative = video_path.relative_to(data_root).as_posix()
    except ValueError:
        video_relative = (output_dir / "missing-video.mp4").relative_to(data_root).as_posix()
        probe = None

    width = int(probe["width"]) if probe else 1280
    height = int(probe["height"]) if probe else 720
    duration_ms = round(float(probe["duration"]) * 1000) if probe else 16000

    raw_records = [
        json.loads(row)
        for row in attributes_file.read_text(encoding="utf-8").splitlines()
        if row.strip()
    ]

    cameras_videos: set[tuple[str, str]] = set()
    active_runs: list[dict] = []
    key_to_name: dict[tuple[tuple, str], tuple[Path, bool]] = {}

    for record in raw_records:
        cam_id = record["camera_id"]
        vid_id = record["video_id"]
        run_id = record["run_id"]
        track_id = record["track_id"]
        key = (cam_id, vid_id, run_id, track_id)
        cameras_videos.add((cam_id, vid_id))
        run_dict = {"camera_id": cam_id, "video_id": vid_id, "run_id": run_id}
        if run_dict not in active_runs:
            active_runs.append(run_dict)

        for evidence in record["evidence"]:
            raw_path = evidence["image_path"]
            candidate = data_root / "tracking" / "demo" / raw_path
            if candidate.is_file():
                evidence["image_path"] = candidate.relative_to(data_root).as_posix()
                extracted = True
            else:
                candidate2 = data_root / raw_path
                if candidate2.is_file():
                    evidence["image_path"] = candidate2.relative_to(data_root).as_posix()
                    extracted = True
                else:
                    extracted = False
            key_to_name[(key, evidence["sample_id"])] = (candidate, extracted)

    videos = [
        {
            "camera_id": cam_id,
            "video_id": vid_id,
            "video_path": video_relative,
            "width": width,
            "height": height,
            "duration_ms": duration_ms,
            "recorded_at": None,
        }
        for cam_id, vid_id in sorted(cameras_videos)
    ]

    videos_path = output_dir / "videos.jsonl"
    records_path = output_dir / "records.jsonl"
    manifest_path = output_dir / "manifest.json"

    videos_bytes = ("".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in videos)).encode("utf-8")
    records_bytes = ("".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in raw_records)).encode("utf-8")
    videos_path.write_bytes(videos_bytes)
    records_path.write_bytes(records_bytes)

    manifest = {
        "active_runs": active_runs,
        "dataset_mode": "mock",
        "schema_version": "1.0",
        "sample_media": [
            {
                "key": dict(zip(("camera_id", "video_id", "run_id", "track_id"), key)),
                "sample_id": sample_id,
                "image_kind": "frame" if extracted else "unknown",
                "frame_width": width if extracted else None,
                "frame_height": height if extracted else None,
            }
            for (key, sample_id), (image_path, extracted) in sorted(key_to_name.items())
        ],
        "source_hashes": {
            "videos.jsonl": hashlib.sha256(videos_bytes).hexdigest(),
            "records.jsonl": hashlib.sha256(records_bytes).hexdigest(),
        },
        "video_source": {
            "path": video_relative,
            "sha256": hashlib.sha256(video_path.read_bytes()).hexdigest() if video_path.is_file() and probe else None,
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    return DatasetPaths(videos=videos_path, records=records_path, manifest=manifest_path)


def sync_workspace_library(data_root: Path, paths: DatasetPaths, reset: bool = False) -> None:
    """Synchronize the workspace library so that active dataset cameras/videos exist in the workspace."""
    from uuid import uuid4

    from src.models.workspace import WorkspaceAsset, WorkspaceCamera
    from src.services.search.json_repository import load_snapshot
    from src.services.search.workspace_repository import WorkspaceRepository

    repo = WorkspaceRepository(data_root)
    snapshot = load_snapshot(paths, data_root)
    if reset or not repo.library_path.exists():
        seeded = repo._seed(snapshot)
        repo._write_atomic(seeded)
        return

    library = repo.load(snapshot)
    existing_keys = {
        (asset.source_camera_id, asset.source_video_id)
        for asset in library.assets
        if asset.source_camera_id and asset.source_video_id
    }
    cameras_by_id = {cam.camera_id: cam for cam in library.cameras}
    changed = False

    for (cam_id, vid_id), metadata in sorted(snapshot.videos.items()):
        if (cam_id, vid_id) not in existing_keys:
            asset_id = f"asset-{uuid4().hex}"
            asset = WorkspaceAsset(
                asset_id=asset_id,
                title=vid_id,
                original_path=metadata.video_path,
                playback_path=metadata.video_path,
                width=metadata.width,
                height=metadata.height,
                duration_ms=metadata.duration_ms,
                source_camera_id=cam_id,
                source_video_id=vid_id,
                processing_status="indexed_mock",
            )
            library.assets.append(asset)
            if cam_id not in cameras_by_id:
                new_cam = WorkspaceCamera(camera_id=cam_id, name=cam_id, asset_ids=[asset_id])
                library.cameras.append(new_cam)
                cameras_by_id[cam_id] = new_cam
            else:
                if asset_id not in cameras_by_id[cam_id].asset_ids:
                    cameras_by_id[cam_id].asset_ids.append(asset_id)
            changed = True

    if changed:
        library.version += 1
        repo._write_atomic(library)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare search UI demo data")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--from-attributes", type=Path, default=None, help="path to VLM attributes jsonl to ingest")
    parser.add_argument("--source-video", type=Path, default=None, help="path to video file for attributes dataset")
    parser.add_argument("--reset-workspace", action="store_true", help="Reset workspace library to match dataset")
    parser.add_argument("--no-sync-workspace", action="store_true", help="Skip syncing workspace library")
    args = parser.parse_args()
    if args.from_attributes:
        attr_file = args.from_attributes
        paths = prepare_attributes_dataset(args.output, args.data_root, attr_file, video_path=args.source_video)
        print(f"Prepared attributes search dataset: {paths.manifest}")
        if not args.no_sync_workspace:
            # Default to resetting workspace for from-attributes to cleanly replace mock cameras
            sync_workspace_library(args.data_root, paths, reset=True)
            print("Synchronized workspace library with attributes dataset.")
    else:
        paths = prepare_mock_dataset(args.output, args.data_root, args.video_root)
        print(f"Prepared mock dataset: {paths.manifest}")
        if args.reset_workspace:
            sync_workspace_library(args.data_root, paths, reset=True)
            print("Reset workspace library to mock dataset.")
        elif not args.no_sync_workspace:
            sync_workspace_library(args.data_root, paths, reset=False)


if __name__ == "__main__":
    main()

