import hashlib
import json
from pathlib import Path

from src.services.search.json_repository import load_snapshot
from src.services.search.prepare_demo import prepare_mock_dataset


def _write_png(path: Path) -> None:
    # Minimal valid 1x1 PNG; extraction itself is stubbed at the ffmpeg boundary.
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + chunk(b"IEND", b"")
    )


def test_prepare_mock_dataset_extracts_full_key_evidence_and_loads(synthetic_data_root, monkeypatch):
    from src.services.search import prepare_demo

    source = synthetic_data_root / "data"
    video = source / "videos" / "video1.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"original-video")
    original_hash = hashlib.sha256(video.read_bytes()).hexdigest()

    def fake_probe(path):
        return {"width": 1280, "height": 720, "duration": 24.363788}

    def fake_extract(video_path, time_ms, destination):
        _write_png(destination)
        return True

    monkeypatch.setattr(prepare_demo, "_probe_video", fake_probe)
    monkeypatch.setattr(prepare_demo, "_extract_frame", fake_extract)
    output = source / "index" / "search_ui" / "demo"

    paths = prepare_mock_dataset(output, source, video_root=source / "videos")
    snapshot = load_snapshot(paths, source)
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))

    assert snapshot.dataset_mode == "mock"
    assert len(snapshot.records) == 6
    assert len(snapshot.sample_media) == 7
    assert snapshot.records[next(k for k in snapshot.records if k.track_id == "t1" and k.video_id == "v1" and k.camera_id == "c1")].attributes.backpack.present is False
    assert {item.image_kind for item in snapshot.sample_media.values()} == {"frame"}
    assert all(video.width == 1280 and video.height == 720 and video.duration_ms == 24364 for video in snapshot.videos.values())
    assert len({sample.image_path for record in snapshot.records.values() for sample in record.evidence}) == 7
    assert manifest["source_hashes"].keys() == {"videos.jsonl", "records.jsonl"}
    assert hashlib.sha256(video.read_bytes()).hexdigest() == original_hash
    assert all(source.joinpath(sample.image_path).is_file() for record in snapshot.records.values() for sample in record.evidence)


def test_prepare_demo_missing_video_keeps_mock_dataset_with_diagnostics(synthetic_data_root, monkeypatch):
    from src.services.search import prepare_demo

    monkeypatch.setattr(prepare_demo, "_probe_video", lambda path: None)
    source = synthetic_data_root / "data"
    output = source / "index" / "search_ui" / "demo"
    paths = prepare_mock_dataset(output, source, video_root=source / "absent")
    snapshot = load_snapshot(paths, source)

    assert snapshot.dataset_mode == "mock"
    assert len(snapshot.records) == 6
    assert any(item.code == "media_missing" for item in snapshot.diagnostics)
    assert all(item.image_kind == "unknown" for item in snapshot.sample_media.values())
