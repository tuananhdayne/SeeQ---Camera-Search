"""Migrate existing owned workspace sources into the shared Qdrant search index.

Only exact indexed camera/video pairs in library.json are replaced. Historical
JSON is a migration input, never a fallback for production search requests.
"""

import json

from src.services.search.contracts import validate_record
from src.services.search.qdrant_workspace import normalized_record


def synchronize(repository, service, snapshot=None) -> dict:
    library = repository.load(snapshot)
    source_assets = {}
    for asset in library.assets:
        if asset.processing_status in {"indexed_mock", "partial"} and asset.source_camera_id:
            source_assets.setdefault((asset.source_camera_id, asset.source_video_id), []).append(asset)
    attributes = []
    for filename in (
        "workspace_attributes.auto.json",
        "demo_attributes.auto.json",
        "garage_attributes.auto.json",
        "street_attributes.auto.json",
    ):
        path = repository.data_root / "attributes" / filename
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("tracks", [])
        if not isinstance(rows, list):
            raise ValueError(f"Invalid attributes: {filename}")
        attributes.extend(rows)

    # Workspace ingestion may publish one file per camera. Include those files
    # when rebuilding the index, but deduplicate by the full source/run key so
    # identical track numbers from different cameras are preserved.
    cameras_dir = repository.data_root / "attributes" / "cameras"
    if cameras_dir.is_dir():
        for path in sorted(cameras_dir.glob("*.json")):
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(rows, dict):
                    rows = rows.get("tracks", [])
                if isinstance(rows, list):
                    attributes.extend(rows)
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
                continue

    seen_keys: set[tuple[str, str, str, str]] = set()
    deduped_attributes = []
    for row in attributes:
        if not isinstance(row, dict):
            continue
        key = (
            str(row.get("camera_id") or ""),
            str(row.get("video_id") or ""),
            str(row.get("run_id") or ""),
            str(row.get("track_id") or ""),
        )
        if key[-1] and key in seen_keys:
            continue
        if key[-1]:
            seen_keys.add(key)
        deduped_attributes.append(row)
    attributes = deduped_attributes
    indexed, skipped, quarantined = 0, [], []
    for source, assets in source_assets.items():
        raw = [row for row in attributes if (row.get("camera_id"), row.get("video_id")) == source]
        if not raw and snapshot is not None:
            raw = [
                record.model_dump(mode="json")
                for key, record in snapshot.records.items()
                if (key.camera_id, key.video_id) == source and snapshot.active_runs.get(source) == key.run_id
            ]
        if not raw:
            skipped.append(source)
            continue
        from src.models.search import VideoMetadata

        asset = assets[0]
        metadata = VideoMetadata(
            camera_id=source[0],
            video_id=source[1],
            video_path=asset.playback_path,
            width=asset.width,
            height=asset.height,
            duration_ms=asset.duration_ms,
            recorded_at=None,
        )
        records = []
        for row in raw:
            normalized = normalized_record(row)
            validation = validate_record(normalized, metadata, repository.data_root)
            if validation.record is None:
                quarantined.append({"source": source, "track_id": row.get("track_id")})
                continue
            records.append({**row, **validation.record.model_dump(mode="json")})
        if not records:
            skipped.append(source)
            continue
        if len({row["run_id"] for row in records}) != 1:
            raise ValueError(f"Multiple runs for {source}; re-ingest this video")
        indexed += service.replace_video_tracks(source[0], source[1], records)
        # Reload before updating to preserve unrelated workspace changes.
        for original in assets:
            current = next((a for a in repository.load().assets if a.asset_id == original.asset_id), None)
            if current is not None and (current.source_camera_id, current.source_video_id) == source:
                repository.patch_asset(current.asset_id, index_backend="qdrant")
    return {"indexed_tracks": indexed, "skipped_sources": skipped, "quarantined_tracks": quarantined}


def main():
    from src.config import get_settings
    from src.services.qdrant_service import get_qdrant_service
    from src.services.search.json_repository import DatasetPaths, load_snapshot
    from src.services.search.workspace_repository import WorkspaceRepository

    root = get_settings().search_data_root.resolve()
    demo = root / "index" / "search_ui" / "demo"
    try:
        snapshot = load_snapshot(
            DatasetPaths(demo / "videos.jsonl", demo / "records.jsonl", demo / "manifest.json"), root
        )
    except (OSError, ValueError):
        snapshot = None
    service = get_qdrant_service()
    try:
        print(json.dumps(synchronize(WorkspaceRepository(root), service, snapshot), ensure_ascii=False))
    finally:
        service.client.close()


if __name__ == "__main__":
    main()
