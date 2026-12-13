"""Adapt authoritative Qdrant payloads to the existing playlist/evidence search contracts.

The snapshot here is an in-memory view of Qdrant, not the historical demo JSON.
Structured filtering keeps per-condition evidence and exact playlist time mapping.
"""

import hashlib
import json
from pathlib import Path
from typing import get_args

from src.models.search import Color, Diagnostic, RecordKey, SampleMediaMetadata, VideoMetadata
from src.models.workspace import WorkspaceLibrary
from src.services.search.contracts import validate_record
from src.services.search.json_repository import DatasetSnapshot

FIELDS = ("hat", "upper_clothing", "lower_clothing", "handbag", "backpack", "shoes")
COLOR_ALIASES = {"grey": "gray", "navy": "blue", "dark_blue": "blue", "light_blue": "blue"}


def normalized_record(payload: dict) -> dict:
    """Bridge legacy aggregate attributes and current VLM evidence to schema v1."""
    evidence = [
        {name: sample[name] for name in ("sample_id", "time_ms", "image_path", "bbox_xyxy")}
        for sample in payload.get("evidence", [])
    ]
    sample_ids = [sample["sample_id"] for sample in evidence]
    attributes = {}
    raw_attributes = payload.get("attributes", {})
    if "attributes" in raw_attributes:
        raw_attributes = raw_attributes["attributes"]
    for field in FIELDS:
        raw = raw_attributes.get(field, {})
        if isinstance(raw, bool):
            raw = {"present": raw}
        elif isinstance(raw, str):
            raw = {"present": True, "colors": [raw]}
        elif isinstance(raw, list):
            raw = {"present": True, "colors": raw}
        if not isinstance(raw, dict):
            raw = {}
        colors = []
        for color in raw.get("colors") or []:
            color = str(color).lower().strip().replace(" ", "_")
            color = COLOR_ALIASES.get(color, color)
            if color in get_args(Color) and color not in colors:
                colors.append(color)
        present = raw.get("present", True if colors else None)
        attributes[field] = {
            "present": present,
            "colors": (colors or None) if present is True else None,
            "evidence_ids": raw.get("evidence_ids", sample_ids if present is not None else []),
        }
    description = payload.get("description")
    if isinstance(description, str):
        description = (
            {"text": description, "language": "vi", "evidence_ids": sample_ids} if description.strip() else None
        )
    return {
        "schema_version": "1.0",
        "camera_id": payload["camera_id"],
        "video_id": payload["video_id"],
        "run_id": payload.get("run_id") or "run_001",
        "track_id": payload["track_id"],
        "object_type": payload.get("object_type", "person"),
        "object_class": payload.get("object_class", "person"),
        "detector_class_id": payload.get("detector_class_id"),
        "vehicle_attributes": payload.get("vehicle_attributes", {}),
        "start_ms": payload["start_ms"],
        "end_ms": payload["end_ms"],
        "attributes": attributes,
        "description": description,
        "evidence": evidence,
    }


def workspace_snapshot(library: WorkspaceLibrary, data_root: Path, service):
    """Read only indexed sources owned by this workspace, quarantining invalid data."""
    videos = {}
    for asset in library.assets:
        if asset.processing_status not in {"indexed_mock", "partial"} or asset.source_camera_id is None:
            continue
        source = (asset.source_camera_id, asset.source_video_id)
        videos[source] = VideoMetadata(
            camera_id=source[0],
            video_id=source[1],
            video_path=asset.playback_path,
            width=asset.width,
            height=asset.height,
            duration_ms=asset.duration_ms,
            recorded_at=None,
        )
    payloads = service.read_source_tracks(set(videos))
    populated = {(payload.get("camera_id"), payload.get("video_id")) for payload in payloads}
    confirmed = {
        (asset.source_camera_id, asset.source_video_id)
        for asset in library.assets
        if asset.processing_status in {"indexed_mock", "partial"} and asset.index_backend == "qdrant"
    }
    # Old "indexed_mock" assets may only exist in demo JSON. Do not count them
    # as scanned sources unless Qdrant has data or ingestion confirmed an empty run.
    missing = set(videos) - populated - confirmed
    videos = {key: metadata for key, metadata in videos.items() if key not in missing}
    snapshot = DatasetSnapshot(
        snapshot_id="",
        records={},
        videos=videos,
        active_runs={},
        semantic_eligible=set(),
        sample_media={},
        diagnostics=[],
        dataset_mode="real",
    )
    identities, runs = {}, {}
    for payload in payloads:
        source = (payload.get("camera_id"), payload.get("video_id"))
        if source not in videos:
            continue
        try:
            raw = normalized_record(payload)
            result = validate_record(raw, videos[source], data_root)
        except (KeyError, TypeError, ValueError, AttributeError):
            snapshot.diagnostics.append(
                Diagnostic(
                    code="invalid_record",
                    record_key=None,
                    field=None,
                    message="A Qdrant payload could not be normalized.",
                )
            )
            continue
        snapshot.diagnostics.extend(result.diagnostics)
        if result.record is None:
            continue
        record = result.record
        key = RecordKey(
            camera_id=record.camera_id, video_id=record.video_id, run_id=record.run_id, track_id=record.track_id
        )
        snapshot.records[key] = record
        runs.setdefault(source, set()).add(record.run_id)
        if result.semantic_eligible:
            snapshot.semantic_eligible.add(key)
        if payload.get("global_id"):
            identities[key] = payload["global_id"]
        for sample in record.evidence:
            snapshot.sample_media[(key, sample.sample_id)] = SampleMediaMetadata(image_kind="crop")
    for source, source_runs in runs.items():
        if len(source_runs) != 1:
            raise ValueError("Multiple tracking runs indexed for one source; re-ingest this source")
        snapshot.active_runs[source] = next(iter(source_runs))
    canonical = json.dumps(
        {"version": library.version, "payloads": sorted(payloads, key=lambda item: item.get("track_id", ""))},
        sort_keys=True,
    )
    snapshot.snapshot_id = "qdrant-" + hashlib.sha256(canonical.encode()).hexdigest()
    return snapshot, identities
