import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def privacy_media_passthrough(monkeypatch):
    """Keep route tests independent from local SCRFD models and generated videos."""
    from src.data import privacy_paths, privacy_worker

    monkeypatch.setattr(privacy_worker, "ready_video", lambda source, _data_root: source)
    monkeypatch.setattr(privacy_paths, "ready_video", lambda source, _data_root: source)
    monkeypatch.setattr(privacy_worker, "blurred_image", lambda source, _data_root: source)

FIXTURE_ROOT = Path(__file__).parents[2] / "data" / "index" / "search_ui" / "fixtures"


@pytest.fixture
def fixture_payloads():
    videos = [json.loads(line) for line in (FIXTURE_ROOT / "videos.jsonl").read_text(encoding="utf-8").splitlines()]
    records = [json.loads(line) for line in (FIXTURE_ROOT / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((FIXTURE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    return videos, records, manifest


@pytest.fixture
def synthetic_data_root():
    parent = Path.cwd() / "data" / "index" / "search_ui"
    with TemporaryDirectory(prefix="l03-test-", dir=parent) as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def search_api_dataset(fixture_payloads, synthetic_data_root):
    """Build an isolated normalized demo with byte-only synthetic media."""
    import copy

    from src.services.search.json_repository import DatasetPaths, load_snapshot

    videos, records, manifest = copy.deepcopy(fixture_payloads)
    data_root = synthetic_data_root / "data"
    demo_root = data_root / "index" / "search_ui" / "demo"
    demo_root.mkdir(parents=True)
    video_path = "synthetic/video-bytes.mp4"
    (data_root / video_path).parent.mkdir(parents=True)
    (data_root / video_path).write_bytes(bytes(range(256)) * 8)
    for video in videos:
        video["video_path"] = video_path
    for record in records:
        key = "_".join(record[name] for name in ("camera_id", "video_id", "run_id", "track_id"))
        for evidence in record["evidence"]:
            evidence["image_path"] = f"synthetic/samples/{key}_{evidence['sample_id']}.bin"
            image_path = data_root / evidence["image_path"]
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(f"{key}-{evidence['sample_id']}-fixture-bytes".encode())
    videos_path = demo_root / "videos.jsonl"
    records_path = demo_root / "records.jsonl"
    manifest_path = demo_root / "manifest.json"
    videos_path.write_text("".join(json.dumps(row) + "\n" for row in videos), encoding="utf-8")
    records_path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    manifest["source_hashes"] = {
        "videos.jsonl": hashlib.sha256(videos_path.read_bytes()).hexdigest(),
        "records.jsonl": hashlib.sha256(records_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    snapshot = load_snapshot(DatasetPaths(videos_path, records_path, manifest_path), data_root)
    return snapshot, data_root
