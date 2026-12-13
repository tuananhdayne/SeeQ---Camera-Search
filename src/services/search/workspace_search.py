"""Resolve logical camera playlists into exact source-scoped search contexts."""

import time
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

from src.models.search import (
    RecordKey,
    SampleMedia,
    SampleMediaMetadata,
    StructuredQuery,
    TimeRange,
)
from src.models.workspace import WorkspaceAsset, WorkspaceLibrary
from src.services.search.json_repository import DatasetSnapshot
from src.services.search.media import UnavailableMedia, UnknownMediaReference, resolve_sample_media
from src.services.search.structured import StructuredMatch, filter_records


@dataclass(frozen=True)
class PlaylistContext:
    camera_id: str
    camera_name: str
    asset_id: str
    position: int
    asset: WorkspaceAsset
    offset_ms: int | None
    local_time_range: TimeRange | None


def _range_overlaps(start_ms: int, end_ms_exclusive: int, requested: TimeRange) -> bool:
    # Query endpoints are inclusive integer milliseconds; clip segments are
    # half-open, so the last millisecond owned by a clip is end_ms_exclusive-1.
    return requested.end_ms >= start_ms and requested.start_ms < end_ms_exclusive


def resolve_playlist_contexts(library: WorkspaceLibrary, query: StructuredQuery):
    """Resolve selected cameras to timed, non-crossing playlist segments.

    Returns contexts whose time windows can be mapped exactly, along with a
    mutable coverage summary. Untimed queries retain contexts after an unknown
    duration with a null offset so local indexed evidence can still be searched.
    """
    if query.video_ids is not None:
        raise ValueError("video_ids_must_be_null")

    cameras_by_id = {camera.camera_id: camera for camera in library.cameras}
    if query.camera_ids is None:
        selected = list(library.cameras)
    else:
        unknown = set(query.camera_ids) - set(cameras_by_id)
        if unknown:
            raise ValueError("invalid_scope")
        selected = [cameras_by_id[camera_id] for camera_id in query.camera_ids]

    assets_by_id = {asset.asset_id: asset for asset in library.assets}
    coverage = {
        "selected_cameras": len(selected),
        "playlist_entries": 0,
        "indexed_entries": 0,
        "unindexed_entries": 0,
        "relevant_unindexed_entries": 0,
        "scanned_entries": 0,
        "timeline_incomplete": False,
        "partial": False,
    }
    contexts: list[PlaylistContext] = []

    for camera in selected:
        offset_ms: int | None = 0
        for position, asset_id in enumerate(camera.asset_ids):
            asset = assets_by_id[asset_id]
            coverage["playlist_entries"] += 1
            indexed = (
                asset.processing_status in {"indexed_mock", "partial"}
                and asset.source_camera_id is not None
                and asset.source_video_id is not None
            )
            if indexed:
                coverage["indexed_entries"] += 1
            else:
                coverage["unindexed_entries"] += 1

            duration_known = asset.duration_ms > 0
            if not duration_known:
                coverage["timeline_incomplete"] = True

            requested = query.time_range
            local_range: TimeRange | None = None
            relevant = requested is None
            exact_timed_context = False
            if requested is not None:
                if offset_ms is None:
                    # This segment's global location cannot be inferred after a
                    # prior unknown duration; do not search it or invent a time.
                    relevant = False
                    coverage["timeline_incomplete"] = True
                elif duration_known:
                    segment_end = offset_ms + asset.duration_ms
                    relevant = _range_overlaps(offset_ms, segment_end, requested)
                    if relevant:
                        local_start = max(requested.start_ms, offset_ms) - offset_ms
                        local_end = min(requested.end_ms, segment_end - 1) - offset_ms
                        local_range = TimeRange(start_ms=local_start, end_ms=local_end)
                        exact_timed_context = True
                else:
                    relevant = offset_ms is not None and requested.end_ms >= offset_ms
                    if relevant:
                        coverage["timeline_incomplete"] = True

            if relevant and asset.processing_status == "partial":
                coverage["partial"] = True
            if relevant and indexed and (requested is None or exact_timed_context):
                contexts.append(
                    PlaylistContext(
                        camera_id=camera.camera_id,
                        camera_name=camera.name,
                        asset_id=asset.asset_id,
                        position=position,
                        asset=asset,
                        offset_ms=offset_ms,
                        local_time_range=local_range,
                    )
                )
            elif relevant and not indexed:
                coverage["relevant_unindexed_entries"] += 1

            if not duration_known or offset_ms is None:
                offset_ms = None
            else:
                offset_ms += asset.duration_ms

    coverage["partial"] = coverage["partial"] or coverage["relevant_unindexed_entries"] > 0 or coverage["timeline_incomplete"]
    return contexts, coverage


def _key_for(match: StructuredMatch) -> RecordKey:
    return RecordKey(
        camera_id=match.record.camera_id,
        video_id=match.record.video_id,
        run_id=match.record.run_id,
        track_id=match.record.track_id,
    )


def _sample_url(key: RecordKey, sample_id: str) -> str:
    encoded = [quote(value, safe="") for value in (key.camera_id, key.video_id, key.run_id, key.track_id, sample_id)]
    if str(key.video_id).startswith("asset-"):
        return (
            f"/api/v1/workspace/records/{encoded[0]}/{encoded[1]}/{encoded[2]}"
            f"/{encoded[3]}/samples/{encoded[4]}/media"
        )
    return (
        f"/api/v1/search/cameras/{encoded[0]}/videos/{encoded[1]}"
        f"/runs/{encoded[2]}/tracks/{encoded[3]}/samples/{encoded[4]}/media"
    )


def _sample_media(match: StructuredMatch, snapshot: DatasetSnapshot, source_root: Path | None) -> list[dict]:
    key = _key_for(match)
    output = []
    for evidence in match.record.evidence:
        metadata = snapshot.sample_media.get((key, evidence.sample_id), SampleMediaMetadata(image_kind="unknown"))
        available = False
        if source_root is not None:
            try:
                resolve_sample_media(key, evidence.sample_id, snapshot, source_root)
                available = True
            except (UnknownMediaReference, UnavailableMedia):
                pass
        output.append(
            SampleMedia(
                sample_id=evidence.sample_id,
                url=_sample_url(key, evidence.sample_id),
                metadata=metadata,
                available=available,
            ).model_dump(mode="json")
        )
    return output


def _diagnostic(code: str, message: str) -> dict:
    return {"code": code, "record_key": None, "field": None, "message": message}


def search_workspace(
    snapshot: DatasetSnapshot | None,
    library: WorkspaceLibrary,
    query: StructuredQuery,
    limit: int,
    *,
    source_root: Path | None = None,
    ranker=None,
) -> dict:
    """Search each exact source/time context, then deduplicate by full record key."""
    if query.video_ids is not None:
        raise ValueError("video_ids_must_be_null")

    selected_cameras = (
        library.cameras
        if query.camera_ids is None
        else [camera for camera in library.cameras if camera.camera_id in set(query.camera_ids)]
    )
    selected_assets = [asset_id for camera in selected_cameras for asset_id in camera.asset_ids]
    assets_by_id = {asset.asset_id: asset for asset in library.assets}
    timeline_blocked_assets: set[str] = set()
    if snapshot is not None:
        for asset_id in selected_assets:
            asset = assets_by_id[asset_id]
            if asset.processing_status not in {"indexed_mock", "partial"} or asset.source_camera_id is None:
                continue
            source = snapshot.videos.get((asset.source_camera_id, asset.source_video_id))
            if source is not None and source.duration_ms != asset.duration_ms:
                timeline_blocked_assets.add(asset_id)

    timeline_library = library
    if timeline_blocked_assets:
        timeline_assets = [
            asset.model_copy(update={"duration_ms": 0}) if asset.asset_id in timeline_blocked_assets else asset
            for asset in library.assets
        ]
        timeline_library = library.model_copy(update={"assets": timeline_assets})
    contexts, coverage = resolve_playlist_contexts(timeline_library, query)
    contexts.sort(
        key=lambda context: (
            context.camera_id,
            context.position,
            context.offset_ms if context.offset_ms is not None else -1,
        )
    )
    diagnostics: list[dict] = []
    if snapshot is None:
        # The catalog can exist without the indexed mock snapshot. All indexed
        # looking source entries are still unusable until that snapshot returns.
        coverage["unindexed_entries"] = coverage["playlist_entries"]
        coverage["indexed_entries"] = 0
        coverage["relevant_unindexed_entries"] = coverage["playlist_entries"]
        coverage["partial"] = coverage["playlist_entries"] > 0 or coverage["timeline_incomplete"]
        diagnostics.append(_diagnostic("dataset_not_ready", "The indexed search snapshot is not available."))
    else:
        usable_entries = 0
        unusable_entries = 0
        for asset_id in selected_assets:
            asset = assets_by_id[asset_id]
            source = (
                snapshot.videos.get((asset.source_camera_id, asset.source_video_id))
                if asset.processing_status in {"indexed_mock", "partial"}
                and asset.source_camera_id is not None
                and asset.source_video_id is not None
                else None
            )
            if source is not None and asset.asset_id not in timeline_blocked_assets:
                usable_entries += 1
            else:
                unusable_entries += 1
                if source is None:
                    diagnostics.append(
                        _diagnostic("source_not_indexed", "A playlist source has no indexed mock records.")
                    )
                else:
                    diagnostics.append(
                        _diagnostic(
                            "source_duration_mismatch",
                            "Playlist and indexed source durations differ; time mapping was not guessed.",
                        )
                    )
        coverage["indexed_entries"] = usable_entries
        coverage["unindexed_entries"] = unusable_entries
        coverage["relevant_unindexed_entries"] = max(
            coverage["relevant_unindexed_entries"],
            sum(1 for context in contexts if context.asset.asset_id in timeline_blocked_assets),
        )
        coverage["partial"] = coverage["partial"] or coverage["relevant_unindexed_entries"] > 0
        output_contexts: list[PlaylistContext] = []
        for context in contexts:
            asset = context.asset
            source_key = (asset.source_camera_id, asset.source_video_id)
            source_metadata = snapshot.videos.get(source_key)
            if source_metadata is None:
                if query.time_range is None or context.local_time_range is not None:
                    coverage["relevant_unindexed_entries"] += 1
                    coverage["partial"] = True
                continue
            if asset.asset_id in timeline_blocked_assets:
                if query.time_range is None:
                    # Keep local retrieval when the user did not ask for a
                    # playlist time window, but do not invent a global offset.
                    output_contexts.append(replace(context, offset_ms=None))
                elif context.local_time_range is not None:
                    coverage["relevant_unindexed_entries"] += 1
                    coverage["partial"] = True
                continue
            output_contexts.append(context)
        contexts = output_contexts

    search_started = time.perf_counter()
    by_key: dict[RecordKey, dict] = {}
    ranking_diagnostics: list[dict] = []
    ranking_fingerprint = None
    ranked_context_count = 0
    if snapshot is not None:
        for context in contexts:
            asset = context.asset
            source_query = StructuredQuery(
                camera_ids=[asset.source_camera_id],
                video_ids=[asset.source_video_id],
                time_range=context.local_time_range,
                conditions=query.conditions,
                logic=query.logic,
                semantic_query=None,
                object_classes=query.object_classes,
                vehicle_colors=query.vehicle_colors,
            )
            try:
                found = filter_records(snapshot, source_query)
            except ValueError as exc:
                if str(exc) == "invalid_scope":
                    diagnostics.append(
                        _diagnostic("source_not_indexed", "A playlist source is not present in the indexed snapshot.")
                    )
                    continue
                raise
            coverage["scanned_entries"] += 1
            context_scores: dict[RecordKey, float] = {}
            if query.semantic_query is not None and ranker is not None:
                try:
                    ranking = ranker(
                        found,
                        query,
                        snapshot=snapshot,
                        data_root=source_root,
                        time_range=context.local_time_range,
                    )
                    ranking_diagnostics.extend(item.model_dump(mode="json") for item in ranking.diagnostics)
                    ranking_fingerprint = ranking.ranking_summary.get("fingerprint", ranking_fingerprint)
                    context_scores = {
                        RecordKey(
                            camera_id=item.record.camera_id,
                            video_id=item.record.video_id,
                            run_id=item.record.run_id,
                            track_id=item.record.track_id,
                        ): item.semantic_score
                        for item in ranking.ranked
                        if item.semantic_score is not None
                    }
                    ranked_context_count += len(context_scores)
                except Exception:
                    ranking_diagnostics.append(
                        _diagnostic("semantic_unavailable", "Semantic ranking failed for a playlist context.")
                    )
            for item in found:
                key = _key_for(item)
                evidence_by_id = {e.sample_id: e for e in item.record.evidence}
                local_preview = evidence_by_id[item.preview_sample_id].time_ms
                global_preview = context.offset_ms + local_preview if context.offset_ms is not None else None
                representative_outside_time_range = (
                    context.local_time_range is not None
                    and not context.local_time_range.start_ms <= local_preview <= context.local_time_range.end_ms
                )
                playlist_context = {
                    "camera_id": context.camera_id,
                    "camera_name": context.camera_name,
                    "asset_id": context.asset_id,
                    "position": context.position,
                    "offset_ms": context.offset_ms,
                    "local_time_range": (
                        context.local_time_range.model_dump(mode="json")
                        if context.local_time_range is not None
                        else None
                    ),
                    "preview_sample_id": item.preview_sample_id,
                    "preview_time_ms": global_preview,
                    "video_time_ms": local_preview,
                    "representative_outside_time_range": representative_outside_time_range,
                    "matched_conditions": [matched.model_dump(mode="json") for matched in item.matched_conditions],
                    "semantic_score": context_scores.get(key),
                }
                if key not in by_key:
                    by_key[key] = {
                        "record": item.record.model_dump(mode="json"),
                        "matched_conditions": [matched.model_dump(mode="json") for matched in item.matched_conditions],
                        "preview_sample_id": item.preview_sample_id,
                        "representative_outside_time_range": representative_outside_time_range,
                        "semantic_score": context_scores.get(key),
                        "sample_media": _sample_media(item, snapshot, source_root),
                        "playlist_contexts": [playlist_context],
                        "_sort": (
                            context.camera_id,
                            context.position,
                            global_preview if global_preview is not None else -1,
                            key.camera_id,
                            key.video_id,
                            key.run_id,
                            key.track_id,
                        ),
                    }
                else:
                    by_key[key]["playlist_contexts"].append(playlist_context)
                    score = context_scores.get(key)
                    if score is not None and (
                        by_key[key]["semantic_score"] is None or score > by_key[key]["semantic_score"]
                    ):
                        by_key[key]["semantic_score"] = score

    unique_matches = sorted(by_key.values(), key=lambda match: match["_sort"])
    if query.semantic_query is not None:
        unique_matches.sort(
            key=lambda match: (
                match["semantic_score"] is None,
                -(match["semantic_score"] or 0.0),
                (
                    match["record"]["camera_id"],
                    match["record"]["video_id"],
                    match["record"]["run_id"],
                    match["record"]["track_id"],
                )
                if match["semantic_score"] is not None
                else match["_sort"],
                match["_sort"],
            )
        )
    total = len(unique_matches)
    selected_matches = unique_matches[:limit]
    for match in selected_matches:
        match.pop("_sort", None)

    if query.semantic_query is not None and ranker is None:
        diagnostics.append(
            _diagnostic("semantic_unavailable", "Semantic ranking is disabled; structured results are returned.")
        )
    diagnostics.extend(ranking_diagnostics)
    if coverage["timeline_incomplete"] and not any(item["code"] == "timeline_incomplete" for item in diagnostics):
        diagnostics.append(_diagnostic("timeline_incomplete", "One or more playlist offsets cannot be mapped exactly."))

    ready_count = coverage["indexed_entries"]
    status = "not_ready" if snapshot is None or (ready_count == 0 and coverage["scanned_entries"] == 0) else "ok"
    coverage["partial"] = coverage["partial"] or coverage["relevant_unindexed_entries"] > 0
    ranked_unique_count = sum(match["semantic_score"] is not None for match in unique_matches)
    semantic_status = (
        "disabled"
        if query.semantic_query is None
        else "ready"
        if ranked_unique_count and ranked_unique_count == len(unique_matches)
        else "partial"
        if ranked_unique_count
        else "unavailable"
    )
    ranking_summary = None
    if query.semantic_query is not None:
        ranking_summary = {
            "filtered_count": len(unique_matches),
            "ranked_count": ranked_unique_count,
            "unranked_count": len(unique_matches) - ranked_unique_count,
            "fingerprint": ranking_fingerprint,
            "elapsed_ms": round((time.perf_counter() - search_started) * 1000, 3),
        }
    return {
        "status": status,
        "interpreted_query": query.model_dump(mode="json"),
        "matches": selected_matches,
        "diagnostics": (snapshot.diagnostics if snapshot is not None else []) + diagnostics,
        "total": total,
        "truncated": total > len(selected_matches),
        "snapshot_id": snapshot.snapshot_id if snapshot is not None else None,
        "semantic_status": semantic_status,
        "ranking_summary": ranking_summary,
        "dataset_mode": snapshot.dataset_mode if snapshot is not None else "mock",
        "workspace_version": library.version,
        "coverage": coverage,
    }
