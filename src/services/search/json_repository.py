import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models.search import Diagnostic, RecordKey, SampleMediaMetadata, SearchRecord, VideoMetadata
from src.services.search.contracts import validate_record

VideoKey = tuple[str, str]
SampleMediaKey = tuple[RecordKey, str]


@dataclass(frozen=True)
class DatasetPaths:
    videos: Path
    records: Path
    manifest: Path


@dataclass
class DatasetSnapshot:
    snapshot_id: str
    records: dict[RecordKey, SearchRecord]
    videos: dict[VideoKey, VideoMetadata]
    active_runs: dict[VideoKey, str]
    semantic_eligible: set[RecordKey]
    sample_media: dict[SampleMediaKey, SampleMediaMetadata]
    diagnostics: list[Diagnostic]
    dataset_mode: str


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{label} input is missing") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} input could not be read as JSON") from exc


def _read_jsonl(path: Path, label: str, *, allow_empty: bool = False) -> tuple[list[Any], bytes]:
    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8")
    except FileNotFoundError as exc:
        raise ValueError(f"{label} input is missing") from exc
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"{label} input could not be read as UTF-8") from exc

    rows: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} JSONL contains invalid JSON at line {line_number}") from exc
    if not rows and not allow_empty:
        raise ValueError(f"{label} JSONL contains no rows")
    return rows, raw_bytes


def _key_from_raw(raw: Any) -> RecordKey | None:
    if not isinstance(raw, dict):
        return None
    try:
        return RecordKey.model_validate(
            {name: raw[name] for name in ("camera_id", "video_id", "run_id", "track_id")}
        )
    except (KeyError, ValidationError, TypeError, ValueError):
        return None


def _diagnostic(code: str, message: str, key: RecordKey | None = None, field: str | None = None) -> Diagnostic:
    return Diagnostic(code=code, record_key=key, field=field, message=message)


def _record_sort_key(key: RecordKey) -> tuple[str, str, str, str]:
    return key.camera_id, key.video_id, key.run_id, key.track_id


def _snapshot_identity(source_hashes: dict[str, str], manifest: dict[str, Any]) -> str:
    identity = {
        "source_hashes": source_hashes,
        "dataset_mode": manifest["dataset_mode"],
        "active_runs": sorted(
            (row["camera_id"], row["video_id"], row["run_id"])
            for row in manifest["active_runs"]
        ),
        "sample_media": manifest.get("sample_media", []),
    }
    canonical = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_snapshot(paths: DatasetPaths, data_root: Path) -> DatasetSnapshot:
    """Load normalized JSON inputs, validating them completely before returning a snapshot."""
    manifest = _read_json(paths.manifest, "manifest")
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        raise ValueError("manifest schema_version must be '1.0'")
    dataset_mode = manifest.get("dataset_mode")
    if not isinstance(dataset_mode, str) or dataset_mode not in {"mock", "historical", "real"}:
        raise ValueError("manifest dataset_mode is unsupported")

    video_rows, video_bytes = _read_jsonl(paths.videos, "videos")
    record_rows, record_bytes = _read_jsonl(paths.records, "records", allow_empty=True)
    computed_hashes = {
        "videos.jsonl": hashlib.sha256(video_bytes).hexdigest(),
        "records.jsonl": hashlib.sha256(record_bytes).hexdigest(),
    }
    declared_hashes = manifest.get("source_hashes")
    if declared_hashes is not None:
        if not isinstance(declared_hashes, dict) or declared_hashes != computed_hashes:
            raise ValueError("manifest source_hashes do not match normalized JSONL inputs")

    videos: dict[VideoKey, VideoMetadata] = {}
    try:
        for row in video_rows:
            metadata = VideoMetadata.model_validate(row)
            key = (metadata.camera_id, metadata.video_id)
            if key in videos:
                raise ValueError("duplicate video metadata key")
            videos[key] = metadata
    except (ValidationError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc) == "duplicate video metadata key":
            raise
        raise ValueError("videos JSONL contains invalid video metadata") from exc

    active_rows = manifest.get("active_runs")
    if not isinstance(active_rows, list):
        raise ValueError("manifest active_runs must be a list")
    active_runs: dict[VideoKey, str] = {}
    for row in active_rows:
        if not isinstance(row, dict):
            raise ValueError("manifest active_runs contains an invalid row")
        try:
            camera_id = row["camera_id"]
            video_id = row["video_id"]
            run_id = row["run_id"]
            if not all(isinstance(value, str) and value.strip() for value in (camera_id, video_id, run_id)):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("manifest active_runs contains an invalid row") from exc
        video_key = (camera_id, video_id)
        if video_key not in videos:
            raise ValueError("manifest active_runs references unknown video metadata")
        if video_key in active_runs:
            raise ValueError("manifest active_runs contains duplicate video keys")
        active_runs[video_key] = run_id

    diagnostics: list[Diagnostic] = []
    records: dict[RecordKey, SearchRecord] = {}
    semantic_eligible: set[RecordKey] = set()
    seen_keys: set[RecordKey] = set()
    for raw in record_rows:
        key = _key_from_raw(raw)
        if key is not None:
            if key in seen_keys:
                raise ValueError("records JSONL contains a duplicate record key")
            seen_keys.add(key)
            video_key = (key.camera_id, key.video_id)
            metadata = videos.get(video_key)
            if metadata is None:
                diagnostics.append(
                    _diagnostic(
                        "missing_video_metadata",
                        "Record references video metadata that is not present in this snapshot.",
                        key,
                        "video_id",
                    )
                )
                continue
        else:
            metadata = None

        if metadata is None:
            diagnostics.append(_diagnostic("invalid_record", "Record does not satisfy the v1 schema."))
            continue
        result = validate_record(raw, metadata, data_root)
        diagnostics.extend(result.diagnostics)
        if result.record is None:
            continue
        validated_key = RecordKey(
            camera_id=result.record.camera_id,
            video_id=result.record.video_id,
            run_id=result.record.run_id,
            track_id=result.record.track_id,
        )
        records[validated_key] = result.record
        if result.semantic_eligible:
            semantic_eligible.add(validated_key)

    if record_rows and not records:
        raise ValueError("records JSONL produced no valid records")

    sample_media: dict[SampleMediaKey, SampleMediaMetadata] = {}
    media_rows = manifest.get("sample_media", [])
    if not isinstance(media_rows, list):
        raise ValueError("manifest sample_media must be a list")
    for row in media_rows:
        if not isinstance(row, dict):
            raise ValueError("manifest sample_media contains an invalid row")
        try:
            key = RecordKey.model_validate(row["key"])
            sample_id = row["sample_id"]
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError
            metadata = SampleMediaMetadata.model_validate(
                {
                    "image_kind": row.get("image_kind", "unknown"),
                    "frame_width": row.get("frame_width"),
                    "frame_height": row.get("frame_height"),
                }
            )
        except (KeyError, ValidationError, TypeError, ValueError) as exc:
            raise ValueError("manifest sample_media contains an invalid row") from exc
        if key not in seen_keys:
            raise ValueError("manifest sample_media references an unknown record key")
        if key not in records:
            diagnostics.append(
                _diagnostic(
                    "sample_media_quarantined",
                    "Sample media for a quarantined record was ignored.",
                    key,
                    "sample_media",
                )
            )
            continue
        sample_ids = {evidence.sample_id for evidence in records[key].evidence}
        if sample_id not in sample_ids:
            raise ValueError("manifest sample_media references unknown evidence")
        media_key = (key, sample_id)
        if media_key in sample_media:
            raise ValueError("manifest sample_media contains duplicate keys")
        sample_media[media_key] = metadata

    return DatasetSnapshot(
        snapshot_id=_snapshot_identity(computed_hashes, manifest),
        records=records,
        videos=videos,
        active_runs=active_runs,
        semantic_eligible=semantic_eligible,
        sample_media=sample_media,
        diagnostics=diagnostics,
        dataset_mode=dataset_mode,
    )


def _snapshot_document(snapshot: DatasetSnapshot) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "snapshot_id": snapshot.snapshot_id,
        "source_hash_identity": snapshot.snapshot_id,
        "dataset_mode": snapshot.dataset_mode,
        "videos": [
            video.model_dump(mode="json")
            for _, video in sorted(snapshot.videos.items())
        ],
        "records": [
            snapshot.records[key].model_dump(mode="json")
            for key in sorted(snapshot.records, key=_record_sort_key)
        ],
        "active_runs": [
            {"camera_id": camera_id, "video_id": video_id, "run_id": run_id}
            for (camera_id, video_id), run_id in sorted(snapshot.active_runs.items())
        ],
        "semantic_eligible": [
            {
                "camera_id": key.camera_id,
                "video_id": key.video_id,
                "run_id": key.run_id,
                "track_id": key.track_id,
            }
            for key in sorted(snapshot.semantic_eligible, key=_record_sort_key)
        ],
        "sample_media": [
            {
                "key": {
                    "camera_id": key.camera_id,
                    "video_id": key.video_id,
                    "run_id": key.run_id,
                    "track_id": key.track_id,
                },
                "sample_id": sample_id,
                **metadata.model_dump(mode="json"),
            }
            for (key, sample_id), metadata in sorted(
                snapshot.sample_media.items(),
                key=lambda item: (*_record_sort_key(item[0][0]), item[0][1]),
            )
        ],
        "diagnostics": [diagnostic.model_dump(mode="json") for diagnostic in snapshot.diagnostics],
    }


def publish_snapshot(snapshot: DatasetSnapshot, output_dir: Path) -> Path:
    """Atomically replace output_dir/snapshot.json with one normalized snapshot artifact."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "snapshot.json"
    document = _snapshot_document(snapshot)
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=".snapshot-",
            suffix=".tmp",
            dir=output_dir,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(payload)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination
