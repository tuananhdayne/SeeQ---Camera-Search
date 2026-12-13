"""Include indexed uploads in workspace searches without rewriting the demo snapshot."""

import hashlib
import json
import os
import stat
from pathlib import Path
from threading import Lock
from typing import Any

from src.models.search import Diagnostic, RecordKey, SampleMediaMetadata, SearchRecord, VideoMetadata
from src.models.workspace import WorkspaceLibrary
from src.services.search.contracts import validate_record
from src.services.search.json_repository import DatasetSnapshot

_MAX_ATTRIBUTES_BYTES = 64 * 1024 * 1024
_ATTRIBUTES_CACHE_LOCK = Lock()
_ATTRIBUTES_CACHE: dict[tuple[object, ...], tuple[tuple[Any, ...], str, bool]] = {}
_SNAPSHOT_CACHE_LOCK = Lock()
_SNAPSHOT_CACHE_KEY: tuple[object, ...] | None = None
_SNAPSHOT_CACHE_VALUE: DatasetSnapshot | None = None


def _read_cached_attributes(
    path: Path, snapshot_id: str, active_asset_ids: tuple[str, ...]
) -> tuple[tuple[Any, ...], str, bool]:
    """Read and parse one stable attributes file once per process at a time."""
    identity_seed = json.dumps([snapshot_id, active_asset_ids], separators=(",", ":")).encode()
    empty_identity = hashlib.sha256(identity_seed + b"[]").hexdigest()
    if path.parent.is_symlink() or path.is_symlink():
        return (), empty_identity, True
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return (), empty_identity, True
    with os.fdopen(descriptor, "rb") as handle:
        file_stat = os.fstat(handle.fileno())
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > _MAX_ATTRIBUTES_BYTES:
            return (), empty_identity, True
        signature = (file_stat.st_dev, file_stat.st_ino, file_stat.st_size, file_stat.st_mtime_ns, file_stat.st_ctime_ns)
        key = (str(path), signature, snapshot_id, active_asset_ids)
        with _ATTRIBUTES_CACHE_LOCK:
            if key in _ATTRIBUTES_CACHE:
                return _ATTRIBUTES_CACHE[key]

            try:
                raw = handle.read(_MAX_ATTRIBUTES_BYTES + 1)
            except OSError:
                return (), empty_identity, True
            read_error = False
            try:
                if len(raw) > _MAX_ATTRIBUTES_BYTES:
                    raise ValueError("workspace attributes are too large")
                rows = json.loads(raw)
                if not isinstance(rows, list):
                    raise ValueError("workspace attributes must be a list")
            except (UnicodeError, ValueError, json.JSONDecodeError):
                rows = []
                raw = b"[]"
                read_error = True

            active_ids = set(active_asset_ids)
            selected_rows = tuple(
                row for row in rows
                if not isinstance(row, dict)
                or not isinstance(row.get("asset_id") or row.get("video_id"), str)
                or (row.get("asset_id") or row.get("video_id")) in active_ids
            )
            value = (selected_rows, hashlib.sha256(identity_seed + raw).hexdigest(), read_error)
            if len(_ATTRIBUTES_CACHE) > 128:
                _ATTRIBUTES_CACHE.clear()
            _ATTRIBUTES_CACHE[key] = value
            return value


def with_uploaded_records(
    snapshot: DatasetSnapshot | None, library: WorkspaceLibrary, data_root: Path
) -> DatasetSnapshot | None:
    """Read the atomically published upload attributes and validate each track."""
    global _SNAPSHOT_CACHE_KEY, _SNAPSHOT_CACHE_VALUE
    uploads = [
        asset for asset in library.assets
        if asset.processing_status in {"indexed_mock", "partial"}
        and asset.source_camera_id is not None
        and asset.source_video_id is not None
    ]
    if not uploads:
        return snapshot

    cameras_dir = data_root / "attributes" / "cameras"
    camera_files = sorted(cameras_dir.glob("*.json")) if cameras_dir.is_dir() else []
    master = data_root / "attributes" / "workspace_attributes.auto.json"
    target_files = ([master] if master.is_file() else []) + camera_files
    if not target_files:
        target_files = [master]

    assets = {asset.asset_id: asset for asset in uploads}
    sources = {(asset.source_camera_id, asset.source_video_id): asset for asset in uploads}
    active_ids = tuple(sorted(set(assets) | {asset.source_video_id for asset in uploads}))
    all_rows = []
    identities = []
    read_error = False
    readable_files = 0
    seen = set()

    for target_path in target_files:
        rows, ident, err = _read_cached_attributes(
            target_path,
            snapshot.snapshot_id if snapshot else "",
            active_ids,
        )
        read_error = read_error or err
        readable_files += not err
        for row in rows:
            if isinstance(row, dict):
                key = tuple(str(value) for value in (row.get("camera_id"), row.get("video_id"), row.get("run_id") or "run_001", row.get("track_id")))
                if key in seen:
                    continue
                seen.add(key)
            all_rows.append(row)
        identities.append(ident)

    identity = hashlib.sha256("".join(identities).encode()).hexdigest()
    rows = tuple(all_rows)
    cache_key = (
        str(data_root.resolve()), identity, read_error,
        tuple(sorted(asset.model_dump_json() for asset in uploads)),
    )
    with _SNAPSHOT_CACHE_LOCK:
        if cache_key == _SNAPSHOT_CACHE_KEY and _SNAPSHOT_CACHE_VALUE is not None:
            return _SNAPSHOT_CACHE_VALUE

    videos = dict(snapshot.videos) if snapshot else {}
    records = dict(snapshot.records) if snapshot else {}
    active_runs = dict(snapshot.active_runs) if snapshot else {}
    sample_media = dict(snapshot.sample_media) if snapshot else {}
    semantic_eligible = set(snapshot.semantic_eligible) if snapshot else set()
    diagnostics = list(snapshot.diagnostics) if snapshot else []
    if read_error:
        diagnostics.append(Diagnostic(
            code="workspace_upload_records_unavailable", record_key=None, field=None,
            message="Uploaded track metadata could not be read.",
        ))
    for asset in (uploads if readable_files else []):
        try:
            metadata = VideoMetadata(
                camera_id=asset.source_camera_id,
                video_id=asset.source_video_id,
                video_path=asset.playback_path,
                width=asset.width,
                height=asset.height,
                duration_ms=asset.duration_ms,
                recorded_at=None,
            )
        except ValueError:
            continue
        source = (metadata.camera_id, metadata.video_id)
        videos[source] = metadata
        active_runs.setdefault(source, "run_001")

    published_runs = dict(snapshot.active_runs) if snapshot else {}
    skipped = added = 0
    for row in rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        if not all(isinstance(row.get(name), str) for name in ("camera_id", "video_id")):
            skipped += 1
            continue
        asset_id = row.get("asset_id")
        asset = assets.get(asset_id) if isinstance(asset_id, str) else None
        if asset is None:
            asset = sources.get((row.get("camera_id"), row.get("video_id")))
        if asset is None:
            continue
        if row.get("camera_id") != asset.source_camera_id or row.get("video_id") != asset.source_video_id:
            skipped += 1
            continue
        track_id = row.get("track_id")
        if not isinstance(track_id, str) or not track_id:
            skipped += 1
            continue
        evidence = row.get("evidence")
        if not isinstance(evidence, list) or not evidence or any(
            not isinstance(item, dict) or not isinstance(item.get("sample_id"), str) or not item.get("sample_id")
            for item in evidence
        ):
            skipped += 1
            continue
        description = row.get("description")
        desc_text = (str(description.get("text") or "") if isinstance(description, dict) else str(description or "")).lower()
        if row.get("object_type", "person") == "person" and any(
            k in desc_text for k in ("không có người", "không thấy người", "không phát hiện người", "no person")
        ):
            skipped += 1
            continue
        row_run_id = row.get("run_id") or "run_001"
        source = (asset.source_camera_id, asset.source_video_id)
        candidate = {
            "schema_version": "1.0",
            "camera_id": asset.source_camera_id,
            "video_id": asset.source_video_id,
            "run_id": row_run_id,
            "track_id": track_id,
            "start_ms": row.get("start_ms"),
            "end_ms": row.get("end_ms"),
            "presence_intervals": row.get("presence_intervals"),
            "object_type": row.get("object_type", "person"),
            "object_class": row.get("object_class", "person"),
            "detector_class_id": row.get("detector_class_id"),
            "vehicle_attributes": row.get("vehicle_attributes", {}),
            "attributes": row.get("attributes"),
            "description": (
                {"text": description, "language": "vi", "evidence_ids": [item["sample_id"] for item in evidence]}
                if isinstance(description, str) and description.strip()
                else description if isinstance(description, dict) else None
            ),
            "evidence": evidence,
        }
        metadata = videos.get((asset.source_camera_id, asset.source_video_id))
        if metadata is None:
            skipped += 1
            continue
        validated = validate_record(candidate, metadata, data_root)
        if validated.record is None:
            skipped += 1
            continue
        record: SearchRecord = validated.record
        if source in published_runs and published_runs[source] != record.run_id:
            skipped += 1
            continue
        published_runs[source] = record.run_id
        active_runs[source] = record.run_id
        key = RecordKey(camera_id=record.camera_id, video_id=record.video_id, run_id=record.run_id, track_id=record.track_id)
        records[key] = record
        added += 1
        if validated.semantic_eligible:
            semantic_eligible.add(key)
        for item in record.evidence:
            sample_media[(key, item.sample_id)] = SampleMediaMetadata(
                image_kind="crop", frame_width=None, frame_height=None
            )

    if skipped:
        diagnostics.append(Diagnostic(
            code="workspace_upload_records_skipped", record_key=None, field=None,
            message=f"{skipped} uploaded track records could not be validated.",
        ))
    merged_snapshot = DatasetSnapshot(
        snapshot_id=identity,
        records=records,
        videos=videos,
        active_runs=active_runs,
        semantic_eligible=semantic_eligible,
        sample_media=sample_media,
        diagnostics=diagnostics,
        dataset_mode="real" if added else (snapshot.dataset_mode if snapshot else "real"),
    )
    with _SNAPSHOT_CACHE_LOCK:
        _SNAPSHOT_CACHE_KEY = cache_key
        _SNAPSHOT_CACHE_VALUE = merged_snapshot
    return merged_snapshot
