import hashlib
import json
import os
import struct
import zlib
from copy import deepcopy
from pathlib import Path

import pytest

from src.models.search import RecordKey
from src.services.search.json_repository import DatasetPaths, load_snapshot, publish_snapshot


def _png_pixel():
    def chunk(kind, data):
        payload = kind + data
        return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_inputs(root: Path, fixture_payloads):
    videos, records, manifest = deepcopy(fixture_payloads)
    root.mkdir(parents=True, exist_ok=True)
    videos_path = root / "videos.jsonl"
    records_path = root / "records.jsonl"
    manifest_path = root / "manifest.json"
    videos_path.write_text("".join(json.dumps(row) + "\n" for row in videos), encoding="utf-8")
    records_path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    manifest["source_hashes"] = {"videos.jsonl": _hash(videos_path), "records.jsonl": _hash(records_path)}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for row in records:
        for evidence in row["evidence"]:
            image_path = root / "data" / evidence["image_path"]
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(_png_pixel())
    return DatasetPaths(videos=videos_path, records=records_path, manifest=manifest_path)


def _refresh_hashes(paths: DatasetPaths):
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    manifest["source_hashes"] = {
        "videos.jsonl": _hash(paths.videos),
        "records.jsonl": _hash(paths.records),
    }
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")


def _diagnostic_codes(snapshot):
    return {item.code for item in snapshot.diagnostics}


def test_load_joins_by_camera_video_and_preserves_full_record_keys(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)

    snapshot = load_snapshot(paths, synthetic_data_root / "inputs" / "data")

    assert set(snapshot.videos) == {("c1", "v1"), ("c1", "v2"), ("c2", "v1")}
    assert len(snapshot.records) == 6
    assert RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1") in snapshot.records
    assert RecordKey(camera_id="c2", video_id="v1", run_id="r1", track_id="t1") in snapshot.records
    assert RecordKey(camera_id="c1", video_id="v1", run_id="r2", track_id="t1") in snapshot.records
    assert snapshot.active_runs == {
        ("c1", "v1"): "r1",
        ("c1", "v2"): "r1",
        ("c2", "v1"): "r1",
    }
    assert RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1") in snapshot.semantic_eligible
    assert snapshot.dataset_mode == "mock"


def test_load_rejects_duplicate_identical_full_key(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    lines = paths.records.read_text(encoding="utf-8").splitlines()
    paths.records.write_text("\n".join([*lines, lines[0]]) + "\n", encoding="utf-8")
    _refresh_hashes(paths)

    with pytest.raises(ValueError, match="duplicate record key"):
        load_snapshot(paths, paths.records.parent / "data")


def test_invalid_record_is_quarantined_with_diagnostic(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    rows = [json.loads(line) for line in paths.records.read_text(encoding="utf-8").splitlines()]
    rows[0]["attributes"]["upper_clothing"]["evidence_ids"] = ["missing"]
    paths.records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _refresh_hashes(paths)

    snapshot = load_snapshot(paths, paths.records.parent / "data")

    assert len(snapshot.records) == 5
    assert "invalid_record" in _diagnostic_codes(snapshot)


def test_nonempty_source_with_only_invalid_records_fails_loudly(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    rows = [json.loads(line) for line in paths.records.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["attributes"]["upper_clothing"]["evidence_ids"] = ["missing"]
    paths.records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _refresh_hashes(paths)

    with pytest.raises(ValueError, match="no valid records"):
        load_snapshot(paths, paths.records.parent / "data")


def test_valid_empty_records_source_produces_empty_snapshot(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    paths.records.write_text("", encoding="utf-8")
    _refresh_hashes(paths)

    snapshot = load_snapshot(paths, paths.records.parent / "data")

    assert snapshot.records == {}
    assert snapshot.semantic_eligible == set()
    assert snapshot.diagnostics == []


def test_broken_json_fails_whole_load(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    paths.records.write_text(paths.records.read_text(encoding="utf-8") + "{truncated\n", encoding="utf-8")
    _refresh_hashes(paths)

    with pytest.raises(ValueError, match="records JSONL"):
        load_snapshot(paths, paths.records.parent / "data")


def test_record_without_video_metadata_is_quarantined(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    videos = [
        json.loads(line)
        for line in paths.videos.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["camera_id"] != "c2"
    ]
    paths.videos.write_text("".join(json.dumps(row) + "\n" for row in videos), encoding="utf-8")
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    manifest["active_runs"] = [row for row in manifest["active_runs"] if row["camera_id"] != "c2"]
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    _refresh_hashes(paths)

    snapshot = load_snapshot(paths, paths.records.parent / "data")

    assert len(snapshot.records) == 5
    assert "missing_video_metadata" in _diagnostic_codes(snapshot)


@pytest.mark.parametrize("failure", ["unsupported_manifest_version", "missing_input"])
def test_required_input_and_version_errors_fail_loudly(failure, fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    if failure == "unsupported_manifest_version":
        manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
        manifest["schema_version"] = "2.0"
        paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
        expected = "schema_version"
    else:
        paths.records.unlink()
        expected = "records"

    with pytest.raises((ValueError, FileNotFoundError), match=expected):
        load_snapshot(paths, paths.records.parent / "data")


def test_snapshot_id_is_deterministic_and_tracks_input_hashes(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    data_root = paths.records.parent / "data"

    first = load_snapshot(paths, data_root)
    same = load_snapshot(paths, data_root)
    rows = [json.loads(line) for line in paths.records.read_text(encoding="utf-8").splitlines()]
    rows[0]["track_id"] = "changed"
    paths.records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _refresh_hashes(paths)
    changed = load_snapshot(paths, data_root)

    assert first.snapshot_id == same.snapshot_id
    assert first.snapshot_id != changed.snapshot_id


def test_manifest_source_hash_mismatch_fails_load(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    output_dir = synthetic_data_root / "published"
    published = publish_snapshot(load_snapshot(paths, paths.records.parent / "data"), output_dir)
    published_before = published.read_bytes()
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    manifest["source_hashes"]["records.jsonl"] = "0" * 64
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="source_hashes"):
        load_snapshot(paths, paths.records.parent / "data")
    assert published.read_bytes() == published_before


def test_fixture_manifest_hashes_match_normalized_jsonl_files():
    fixture_root = Path(__file__).parents[2] / "data" / "index" / "search_ui" / "fixtures"
    manifest = json.loads((fixture_root / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["source_hashes"] == {
        "videos.jsonl": _hash(fixture_root / "videos.jsonl"),
        "records.jsonl": _hash(fixture_root / "records.jsonl"),
    }


def test_sample_media_uses_full_record_keys_and_rejects_duplicate_or_foreign_rows(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    manifest["sample_media"] = [
        {
            "key": {"camera_id": "c1", "video_id": "v1", "run_id": "r1", "track_id": "t1"},
            "sample_id": "s1",
            "image_kind": "frame",
            "frame_width": 640,
            "frame_height": 480,
        },
        {
            "key": {"camera_id": "c2", "video_id": "v1", "run_id": "r1", "track_id": "t1"},
            "sample_id": "s1",
            "image_kind": "crop",
        },
    ]
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    snapshot = load_snapshot(paths, paths.records.parent / "data")

    assert len(snapshot.sample_media) == 2
    assert (RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1"), "s1") in snapshot.sample_media
    assert (RecordKey(camera_id="c2", video_id="v1", run_id="r1", track_id="t1"), "s1") in snapshot.sample_media

    manifest["sample_media"].append(deepcopy(manifest["sample_media"][0]))
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate keys"):
        load_snapshot(paths, paths.records.parent / "data")

    manifest["sample_media"] = [
        {**manifest["sample_media"][0], "key": {"camera_id": "unknown", "video_id": "v1", "run_id": "r1", "track_id": "t1"}}
    ]
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown record key"):
        load_snapshot(paths, paths.records.parent / "data")

    manifest["sample_media"] = [{**manifest["sample_media"][0], "key": {"camera_id": "c1", "video_id": "v1", "run_id": "r1", "track_id": "t1"}, "sample_id": "foreign"}]
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown evidence"):
        load_snapshot(paths, paths.records.parent / "data")


def test_sample_media_for_quarantined_record_is_ignored_with_diagnostic(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    rows = [json.loads(line) for line in paths.records.read_text(encoding="utf-8").splitlines()]
    rows[0]["attributes"]["upper_clothing"]["evidence_ids"] = ["missing"]
    paths.records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    manifest["sample_media"] = [
        {
            "key": {"camera_id": "c1", "video_id": "v1", "run_id": "r1", "track_id": "t1"},
            "sample_id": "s1",
            "image_kind": "frame",
        }
    ]
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    _refresh_hashes(paths)

    snapshot = load_snapshot(paths, paths.records.parent / "data")

    assert "sample_media_quarantined" in _diagnostic_codes(snapshot)
    assert snapshot.sample_media == {}


def test_sample_media_metadata_dimensions_are_validated(fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    manifest["sample_media"] = [
        {
            "key": {"camera_id": "c1", "video_id": "v1", "run_id": "r1", "track_id": "t1"},
            "sample_id": "s1",
            "image_kind": "frame",
            "frame_width": -1,
        }
    ]
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="sample_media contains an invalid row"):
        load_snapshot(paths, paths.records.parent / "data")


@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown_video", "malformed_row", "bad_mode"])
def test_manifest_active_run_and_mode_validation(change, fixture_payloads, synthetic_data_root):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    if change == "missing":
        manifest.pop("active_runs")
        expected = "active_runs"
    elif change == "duplicate":
        manifest["active_runs"].append(deepcopy(manifest["active_runs"][0]))
        expected = "duplicate video keys"
    elif change == "unknown_video":
        manifest["active_runs"][0]["video_id"] = "unknown"
        expected = "unknown video metadata"
    elif change == "malformed_row":
        manifest["active_runs"][0]["run_id"] = 7
        expected = "invalid row"
    else:
        manifest["dataset_mode"] = []
        expected = "dataset_mode"
    paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        load_snapshot(paths, paths.records.parent / "data")


def test_publish_writes_reloadable_atomic_json_without_touching_inputs(fixture_payloads, synthetic_data_root, monkeypatch):
    paths = _write_inputs(synthetic_data_root / "inputs", fixture_payloads)
    snapshot = load_snapshot(paths, paths.records.parent / "data")
    raw_before = {path: path.read_bytes() for path in (paths.videos, paths.records, paths.manifest)}
    output_dir = synthetic_data_root / "published"
    published = publish_snapshot(snapshot, output_dir)
    published_before = published.read_bytes()

    document = json.loads(published.read_text(encoding="utf-8"))
    assert published.parent == output_dir
    assert document["snapshot_id"] == snapshot.snapshot_id
    assert document["dataset_mode"] == "mock"
    assert len(document["videos"]) == 3
    assert len(document["records"]) == 6
    assert document["active_runs"] == [
        {"camera_id": camera_id, "video_id": video_id, "run_id": run_id}
        for (camera_id, video_id), run_id in sorted(snapshot.active_runs.items())
    ]
    assert len(document["semantic_eligible"]) == len(snapshot.semantic_eligible)

    real_replace = os.replace

    def fail_replace(source, destination):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        publish_snapshot(snapshot, output_dir)
    monkeypatch.setattr(os, "replace", real_replace)

    assert published.read_bytes() == published_before
    assert {path: path.read_bytes() for path in raw_before} == raw_before
    assert list(output_dir.glob(".snapshot-*.tmp")) == []
