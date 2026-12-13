"""Persistent camera workspace, upload, and prepared media API."""

import asyncio
import json
import logging
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any
from urllib.parse import quote
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from src.agents.search_parser import interpret
from src.config import get_settings
from src.models.search import Diagnostic, RecordKey, SearchMatch, SearchScope
from src.models.workspace import (
    CameraCreateRequest,
    CameraPlaybackRequest,
    CameraRenameRequest,
    PlaylistUpdateRequest,
    WorkspaceQueryRequest,
    WorkspaceSearchRequest,
    WorkspaceStructuredQuery,
)
from src.runtime import resource_budget
from src.services.access_control import get_store, require_admin, require_user
from src.services.search import workspace_import
from src.services.search.contracts import _path_is_contained
from src.services.search.processing_progress import LEGACY_STAGES, MAIN_STAGES, ProgressStore, resume_stages
from src.services.search.workspace_import import InvalidUpload, UploadTooLarge
from src.services.search.workspace_query_intent import interpret_workspace_query
from src.services.search.workspace_repository import (
    WorkspaceNotFound,
    WorkspaceRepository,
    WorkspaceStateError,
    WorkspaceVersionConflict,
)
from src.services.search.workspace_search import resolve_playlist_contexts, search_workspace

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/workspace", tags=["workspace"])
_DEFAULT_UPLOAD_LIMIT = 8 * 1024 * 1024 * 1024
# ponytail: per-process search capacity; use a shared limiter for multi-worker deployment.
_SEARCH_CAPACITY = resource_budget(get_settings().resource_mode).search_workers
_SEARCH_EXECUTOR = ThreadPoolExecutor(max_workers=_SEARCH_CAPACITY, thread_name_prefix="workspace-search")
_SEARCH_SLOTS = BoundedSemaphore(_SEARCH_CAPACITY)
router.dependencies.append(Depends(require_user))


async def _run_search_work(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Bound CPU and blocking I/O work, including requests abandoned by clients."""
    if not _SEARCH_SLOTS.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="workspace_search_busy")
    try:
        future = _SEARCH_EXECUTOR.submit(function, *args, **kwargs)
    except BaseException:
        _SEARCH_SLOTS.release()
        raise
    future.add_done_callback(lambda _: _SEARCH_SLOTS.release())
    return await asyncio.wrap_future(future)


def _data_root(request: Request) -> Path:
    return Path(getattr(request.app.state, "search_data_root", get_settings().search_data_root))


def get_repository(request: Request) -> WorkspaceRepository:
    root = _data_root(request).resolve()
    repository = getattr(request.app.state, "workspace_repository", None)
    if repository is None or repository.data_root != root:
        repository = WorkspaceRepository(root)
        request.app.state.workspace_repository = repository
    return repository


def _current_snapshot(request: Request):
    # Imported lazily so search_routes and workspace_routes remain independent.
    from src.api.search_routes import _current_snapshot as resolve_snapshot

    snapshot, _, _ = resolve_snapshot(request)
    return snapshot


def _catalog(repository: WorkspaceRepository, snapshot, request: Request, role: str = "admin", viewer_id: str = ""):
    from src.data.privacy_paths import ready_video
    from src.services.search.semantic import runtime_semantic_capability

    try:
        library = repository.load(snapshot)
    except WorkspaceStateError as exc:
        raise HTTPException(status_code=503, detail="workspace_state_invalid") from exc

    visible_ids = {asset_id for camera in library.cameras for asset_id in camera.asset_ids} if role == "staff" else None
    if visible_ids is not None:
        library = library.model_copy(update={"assets": [asset for asset in library.assets if asset.asset_id in visible_ids]})
    assets = []
    for asset in library.assets:
        try:
            ready_video(repository.media_path(asset.asset_id, snapshot), repository.data_root)
            media_available = True
        except (WorkspaceNotFound, WorkspaceStateError, OSError):
            media_available = False
        assets.append(
            {
                **asset.model_dump(mode="json"),
                "original_path": None,
                "playback_path": None,
                "media_url": f"/api/v1/workspace/assets/{quote(asset.asset_id, safe='')}/media",
                "media_available": media_available,
                "processing_progress": ProgressStore(repository.data_root, asset.asset_id).view(asset),
            }
        )
    # A production workspace is ready from ingestion state, not the demo files.
    production = not getattr(request.app.state, "search_snapshot_injected", False)
    viewer_id = viewer_id or getattr(request.state, "user", {}).get("id", "")
    playback = get_store(request).camera_playback(viewer_id)
    cameras = []
    for camera in library.cameras:
        state = playback.get(camera.camera_id)
        if state is not None and state["asset_id"] in camera.asset_ids:
            cameras.append({**camera.model_dump(mode="json"), "viewer_id": viewer_id, "playback_asset_id": state["asset_id"],
                            "playback_seconds": state["seconds"], "playback_updated_at": state["updated_at"]})
        else:
            cameras.append({**camera.model_dump(mode="json"), "viewer_id": viewer_id, "playback_asset_id": None,
                            "playback_seconds": 0.0, "playback_updated_at": None})
    return {
        "version": library.version,
        "uploads": _pending_uploads(repository, {asset.asset_id for asset in library.assets}) if role == "admin" else [],
        "cameras": cameras,
        "assets": assets,
        "ready": any(
            asset.processing_status in {"indexed_mock", "partial"} and asset.index_backend == "qdrant" for asset in library.assets
        )
        if production
        else snapshot is not None,
        "dataset_mode": "real" if production else snapshot.dataset_mode,
        "snapshot_id": None if production else (snapshot.snapshot_id if snapshot is not None else None),
        "capabilities": {"structured": True, "semantic": runtime_semantic_capability()},
        "diagnostics": (
            [{"code": "workspace_stale", "message": "Invalid workspace state; serving last valid library."}]
            if repository.load_warning
            else []
        ),
    }


def _pending_uploads(repository, known_assets):
    directory = repository.workspace_dir / "progress"
    if not directory.is_dir():
        return []
    result = []
    for path in directory.glob("asset-*.json"):
        if path.stem in known_assets:
            continue
        store = ProgressStore(repository.data_root, path.stem)
        data = store.read()
        if data["checkpoint"].get("upload_pending"):
            result.append({"asset_id": path.stem, "title": data["checkpoint"].get("filename", path.stem),
                           "processing_progress": store.view()})
    return result


@router.get("/uploads/{upload_id}/progress", dependencies=[Depends(require_admin)])
def upload_progress(upload_id: UUID, request: Request):
    store = ProgressStore(_data_root(request), f"asset-{upload_id.hex}")
    if not store.path.is_file():
        raise HTTPException(404, detail="progress_not_found")
    return store.view()


@router.post("/assets/{asset_id}/resume", dependencies=[Depends(require_admin)])
async def resume_asset(asset_id: str, request: Request, stage: str = "main"):
    from src.data.privacy_paths import source_key
    from src.services.search import workspace_processing as processing

    stage = LEGACY_STAGES.get(stage, stage)
    if stage not in {*MAIN_STAGES, "main", "privacy", "prepare"}:
        raise HTTPException(422, detail="invalid_processing_stage")
    repository = get_repository(request)
    library = repository.load(_current_snapshot(request))
    asset = next((item for item in library.assets if item.asset_id == asset_id), None)
    progress = ProgressStore(repository.data_root, asset_id)
    if asset is None:
        checkpoint = progress.read()["checkpoint"]
        contained, source = _path_is_contained(checkpoint.get("staged_path", ""), repository.data_root)
        if not checkpoint.get("upload_pending") or not contained or not source.is_file():
            raise HTTPException(409, detail="upload_required")
        if not processing.reserve_processing_slot():
            raise HTTPException(429, detail="processing_queue_full")
        reserved = True
        try:
            try:
                progress.reserve_resume(("prepare", *MAIN_STAGES, "privacy"))
            except ValueError as exc:
                raise HTTPException(409, detail="processing_not_failed") from exc
            with progress.stage("prepare"):
                asset = await asyncio.to_thread(workspace_import.prepare_uploaded_asset, source,
                    checkpoint["filename"], repository.data_root, asset_id=asset_id, keep_on_failure=True,
                    progress=lambda percent, metrics: progress.update("prepare", percent, metrics,
                        force=percent is not None and percent >= 99))
                repository.add_asset(asset)
                progress.update("prepare", 99, {"width": asset.width, "height": asset.height,
                                                "duration_ms": asset.duration_ms}, force=True)
            progress.checkpoint(upload_pending=False)
            processing.enqueue_asset_privacy(asset_id, repository.data_root, repository.data_root / asset.playback_path)
            queued = processing.enqueue_asset_processing(asset_id, repository.data_root)
            reserved = False
            if not queued:
                progress.fail("tracking", RuntimeError("Could not enqueue tracking job"))
                repository.patch_asset(asset_id, processing_status="failed", processing_error="processing_queue_failed")
            return _catalog(repository, None, request)
        except InvalidUpload as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        finally:
            if reserved:
                processing.release_processing_slot()
    source = repository.media_path(asset_id)
    privacy = stage == "privacy"
    failed_stage = next((item["id"] for item in progress.read()["stages"]
                         if item["status"] == "failed" and item["id"] in MAIN_STAGES), "tracking") if stage == "main" else stage
    if not privacy and asset.processing_status in {"pending", "processing"}:
        raise HTTPException(409, detail="processing_job_active")
    if get_settings().job_backend == "rq":
        job_id = f"privacy-{asset_id}-{source_key(source)}" if privacy else f"tracking-{asset_id}"
        if processing._rq_status("privacy" if privacy else "tracking", job_id) in {"queued", "started", "scheduled", "deferred"}:
            raise HTTPException(409, detail="processing_job_active")
    if not progress.path.exists() and (asset.privacy_status if privacy else asset.processing_status) == "failed":
        progress.fail("privacy" if privacy else "tracking", RuntimeError(asset.privacy_error if privacy else asset.processing_error))
    try:
        if privacy:
            progress.reserve_resume(("privacy",))
            repository.patch_asset(asset_id, privacy_status="pending", privacy_error=None)
            try:
                processing.enqueue_asset_privacy(asset_id, repository.data_root, source)
            except Exception as exc:
                progress.fail("privacy", exc)
                repository.patch_asset(asset_id, privacy_status="failed", privacy_error="privacy_queue_failed")
                raise HTTPException(503, detail="privacy_queue_failed") from exc
        else:
            if not processing.reserve_processing_slot():
                raise HTTPException(429, detail="processing_queue_full")
            reserved = True
            try:
                progress.reserve_resume(resume_stages(stage))
                repository.patch_asset(asset_id, processing_status="partial" if asset.processing_status == "partial" else "pending",
                                       processing_error=None)
                queued = processing.enqueue_asset_processing(asset_id, repository.data_root)
                reserved = False
                if not queued:
                    progress.fail(failed_stage, RuntimeError("Could not enqueue processing job"))
                    repository.patch_asset(asset_id, processing_status="partial" if asset.processing_status == "partial" else "failed",
                                           processing_error="processing_queue_failed")
                    raise HTTPException(503, detail="processing_queue_failed")
            finally:
                if reserved:
                    processing.release_processing_slot()
    except ValueError as exc:
        raise HTTPException(409, detail="processing_not_failed") from exc
    return _catalog(repository, None, request)


def _raise_mutation_error(exc: Exception):
    if isinstance(exc, WorkspaceVersionConflict):
        raise HTTPException(status_code=409, detail="version_conflict") from exc
    if isinstance(exc, WorkspaceNotFound):
        raise HTTPException(status_code=404, detail="workspace_item_not_found") from exc
    if isinstance(exc, WorkspaceStateError):
        raise HTTPException(status_code=409, detail="workspace_state_invalid") from exc
    if isinstance(exc, (ValueError, TypeError)):
        raise HTTPException(status_code=422, detail="invalid_workspace_request") from exc
    raise exc


def _upload_limit() -> int:
    try:
        configured = int(os.environ.get("CAMSEARCH_MAX_UPLOAD_BYTES", str(_DEFAULT_UPLOAD_LIMIT)))
    except ValueError:
        return _DEFAULT_UPLOAD_LIMIT
    return configured if configured > 0 else _DEFAULT_UPLOAD_LIMIT


@router.get("/catalog")
async def workspace_catalog(request: Request, user: dict = Depends(require_user)):
    return _catalog(get_repository(request), _current_snapshot(request), request, user["role"], user["id"])


def _search_snapshot_context(request: Request):
    # Preserve the legacy resolver's source-root binding for safe evidence lookup.
    from src.api.search_routes import _current_snapshot as resolve_snapshot

    return resolve_snapshot(request)


async def _workspace_search_snapshot(request: Request, repository, library):
    """Production reads Qdrant; explicitly injected test/demo snapshots remain supported."""
    if getattr(request.app.state, "search_snapshot_injected", False):
        snapshot, root, diagnostics = _search_snapshot_context(request)
        return snapshot, root, diagnostics, {}
    from src.services.qdrant_service import get_qdrant_service
    from src.services.search.qdrant_workspace import workspace_snapshot

    def load():
        service = getattr(request.app.state, "workspace_qdrant_service", None)
        if service is None:
            service = get_qdrant_service()
        return workspace_snapshot(library, repository.data_root, service)

    try:
        snapshot, identities = await asyncio.to_thread(load)
        return snapshot, repository.data_root, [], identities
    except Exception as exc:
        logger.exception("Workspace Qdrant search is unavailable")
        raise HTTPException(status_code=503, detail="workspace_search_unavailable") from exc


def _workspace_library_or_error(repository: WorkspaceRepository, snapshot):
    try:
        return repository.load(snapshot)
    except WorkspaceStateError as exc:
        raise HTTPException(status_code=503, detail="workspace_state_invalid") from exc


def _check_workspace_version(expected: int, current: int):
    if expected != current:
        raise HTTPException(status_code=409, detail="version_conflict")


def _workspace_state_diagnostics(repository: WorkspaceRepository) -> list[dict]:
    if repository.load_warning:
        return [
            Diagnostic(
                code="workspace_stale",
                record_key=None,
                field=None,
                message="Invalid workspace state; serving the last valid library.",
            ).model_dump(mode="json")
        ]
    return []


@router.post("/query")
async def query_workspace(body: WorkspaceQueryRequest, request: Request):
    """Interpret one question, then search the current workspace index."""
    repository = get_repository(request)
    bootstrap = _current_snapshot(request)
    library = _workspace_library_or_error(repository, bootstrap)
    if repository.load_warning:
        raise HTTPException(status_code=503, detail="workspace_state_invalid")
    _check_workspace_version(body.workspace_version, library.version)
    camera_ids = {camera.camera_id for camera in library.cameras}
    if body.scope.camera_ids is not None and not set(body.scope.camera_ids).issubset(camera_ids):
        raise HTTPException(status_code=422, detail="invalid_scope")
    if not camera_ids:
        return {
            "status": "needs_clarification",
            "clarification": "Hãy tạo camera trước khi tìm kiếm.",
            "workspace_version": library.version,
        }

    scope = SearchScope(
        camera_ids=body.scope.camera_ids or sorted(camera_ids),
        video_ids=None,
        time_range=body.scope.time_range,
    )
    offline = interpret(body.text, scope)
    if offline.status == "ok" and offline.interpreted_query and offline.interpreted_query.object_classes:
        query = WorkspaceStructuredQuery.model_validate(offline.interpreted_query.model_dump(mode="python"))
    else:
        intent = await interpret_workspace_query(body.text, body.scope, sorted(camera_ids))
        if intent.clarification:
            _check_workspace_version(body.workspace_version, _workspace_library_or_error(repository, bootstrap).version)
            return {
                "status": "needs_clarification",
                "clarification": intent.clarification,
                "workspace_version": library.version,
            }
        query = intent.query
    if query is None:
        raise HTTPException(status_code=422, detail="invalid_search_request")

    response = await search_workspace_route(
        WorkspaceSearchRequest(query=query, limit=body.limit, workspace_version=body.workspace_version),
        request,
    )
    response["interpreted_query"] = query.model_dump(mode="json")
    return response


@router.post("/search")
async def search_workspace_route(body: WorkspaceSearchRequest, request: Request):
    """Search uploaded sources in Qdrant, preserving playlist and evidence rules."""
    repository = get_repository(request)
    bootstrap = _current_snapshot(request)
    library = _workspace_library_or_error(repository, bootstrap)
    if repository.load_warning:
        raise HTTPException(status_code=503, detail="workspace_state_invalid")
    _check_workspace_version(body.workspace_version, library.version)
    query = body.query
    snapshot, source_root, snapshot_diagnostics, identities = await _workspace_search_snapshot(
        request, repository, library
    )

    scores: dict[tuple[str, str, str], float] = {}
    retrieval_limited = False
    ranker = None
    if query.semantic_query and snapshot is not None:
        contexts, _ = resolve_playlist_contexts(library, query)
        source_windows = list(dict.fromkeys(
            (
                context.asset.source_camera_id,
                context.asset.source_video_id,
                context.local_time_range.start_ms if context.local_time_range else None,
                context.local_time_range.end_ms if context.local_time_range else None,
            )
            for context in contexts
            if context.asset.source_camera_id and context.asset.source_video_id
            and (context.asset.source_camera_id, context.asset.source_video_id) in snapshot.videos
            and snapshot.videos[(context.asset.source_camera_id, context.asset.source_video_id)].duration_ms
            == context.asset.duration_ms
        ))
        if source_windows:
            filters = {}
            for condition in query.conditions:
                if condition.field in {"hat", "backpack", "handbag"} and condition.present is not None:
                    filters[condition.field] = condition.present
                elif condition.field in {"upper_clothing", "lower_clothing"} and condition.colors_any:
                    filters[condition.field] = condition.colors_any
            retrieval_limit = min(max(body.limit * 10, 100), 500)

            def retrieve_scores():
                from src.services.qdrant_service import get_qdrant_service

                service = getattr(request.app.state, "workspace_qdrant_service", None) or get_qdrant_service()
                return service.hybrid_search(
                    query=query.semantic_query,
                    limit=retrieval_limit,
                    filter_attributes=filters,
                    source_windows=source_windows,
                    auto_detect_attributes=False,
                    rerank=False,
                )

            try:
                ranked_items = await _run_search_work(retrieve_scores)
                retrieval_limited = len(ranked_items) >= retrieval_limit
                scores = {(item.camera_id, item.video_id, item.track_id): item.score for item in ranked_items}
            except HTTPException:
                raise
            except Exception:
                logger.exception("Workspace semantic retrieval failed")

        if scores:
            from src.services.search.semantic import RankingResult

            def ranker(candidates, _query, *, snapshot=None, data_root=None, time_range=None):
                ranked, unranked = [], []
                for candidate in candidates:
                    record = candidate.record
                    score = scores.get((record.camera_id, record.video_id, record.track_id))
                    match = SearchMatch(
                        record=record,
                        matched_conditions=candidate.matched_conditions,
                        preview_sample_id=candidate.preview_sample_id,
                        semantic_score=score,
                        sample_media=[],
                    )
                    (ranked if score is not None else unranked).append(match)
                return RankingResult(
                    ranked=ranked, unranked=unranked,
                    status="ready" if ranked else "unavailable",
                    diagnostics=[], ranking_summary={"fingerprint": "qdrant-hybrid"},
                )

    try:
        response = await _run_search_work(
            search_workspace, snapshot, library, query, body.limit, source_root=source_root, ranker=ranker
        )
    except ValueError as exc:
        if str(exc) == "invalid_scope":
            raise HTTPException(status_code=422, detail="invalid_scope") from exc
        raise HTTPException(status_code=422, detail="invalid_search_request") from exc
    _check_workspace_version(body.workspace_version, _workspace_library_or_error(repository, bootstrap).version)
    if repository.load_warning:
        raise HTTPException(status_code=503, detail="workspace_state_invalid")
    if query.semantic_query and not query.conditions:
        response["matches"] = [match for match in response["matches"] if match["semantic_score"] is not None]
        response["total"] = response["ranking_summary"]["ranked_count"] if response["ranking_summary"] else 0
        response["truncated"] = response["total"] > len(response["matches"])
        if response["semantic_status"] == "unavailable":
            response["status"] = "not_ready"
    for match in response["matches"]:
        match["match_level"] = (
            "semantic_candidate" if not query.conditions
            else "hard_match" if not query.semantic_query
            else "hard_match_ranked" if match["semantic_score"] is not None
            else "hard_match_unranked"
        )
    response["diagnostics"] += [item.model_dump(mode="json") for item in snapshot_diagnostics]
    if retrieval_limited:
        response["diagnostics"].append(Diagnostic(
            code="semantic_retrieval_limited", record_key=None, field=None,
            message="Semantic retrieval reached its candidate limit; more matches may exist.",
        ).model_dump(mode="json"))
        if response["semantic_status"] == "ready":
            response["semantic_status"] = "partial"
        response["total_is_lower_bound"] = bool(query.semantic_query and not query.conditions)
    if query.semantic_query and response["semantic_status"] in {"partial", "unavailable"}:
        response["coverage"]["partial"] = True
    response["diagnostics"] += _workspace_state_diagnostics(repository)
    response["workspace_version"] = library.version
    if snapshot is not None and any(
        diagnostic.code in {"invalid_record", "path_outside_data_root", "bbox_out_of_bounds", "video_duration_exceeded"}
        for diagnostic in snapshot.diagnostics
    ):
        response["coverage"]["partial"] = True
    for match in response["matches"]:
        record = match["record"]
        key = RecordKey(**{field: record[field] for field in ("camera_id", "video_id", "run_id", "track_id")})
        if key in identities:
            match["person_group_id"] = identities[key]
        if not getattr(request.app.state, "search_snapshot_injected", False):
            prefix = "/api/v1/workspace/records/" + "/".join(
                quote(record[field], safe="") for field in ("camera_id", "video_id", "run_id", "track_id")
            )
            for media in match["sample_media"]:
                media["url"] = f"{prefix}/samples/{quote(media['sample_id'], safe='')}/media"
    return response


@router.get("/records/{camera_id}/{video_id}/{run_id}/{track_id}/samples/{sample_id}/media")
async def workspace_sample_media(
    camera_id: str, video_id: str, run_id: str, track_id: str, sample_id: str, request: Request,
    user: dict = Depends(require_user),
):
    """Serve owned evidence using exact source/run/sample keys, including camera aliases."""
    from src.api.search_routes import _PRIVACY_EXECUTOR, _get_sample_full_frame, _get_sample_person_crop
    from src.data.privacy_worker import blurred_image, cached_blurred_image
    from src.services.search.media import UnavailableMedia, UnknownMediaReference, resolve_sample_media

    repository = get_repository(request)
    library = _workspace_library_or_error(repository, _current_snapshot(request))
    owned = [asset for asset in library.assets
             if asset.source_video_id == video_id
             and (asset.source_camera_id == camera_id
                  or any(c.camera_id == camera_id and asset.asset_id in c.asset_ids for c in library.cameras))
             and (user["role"] != "staff"
                  or any(asset.asset_id in c.asset_ids for c in library.cameras))]
    if not owned:
        raise HTTPException(status_code=404, detail="media_not_found")
    snapshot, root, _, _ = await _workspace_search_snapshot(request, repository, library)
    _check_workspace_version(library.version, repository.load().version)
    key = RecordKey(camera_id=camera_id, video_id=video_id, run_id=run_id, track_id=track_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="media_not_found")
    if key not in snapshot.records:
        source_cameras = {asset.source_camera_id for asset in owned}
        candidates = [k for k in snapshot.records
                      if k.camera_id in source_cameras and k.video_id == video_id
                      and k.run_id == run_id and k.track_id == track_id]
        if len(candidates) != 1:
            raise HTTPException(status_code=404, detail="media_not_found")
        key = candidates[0]
    record = snapshot.records[key]
    evidence = next((item for item in record.evidence if item.sample_id == sample_id), None)
    if evidence is None:
        raise HTTPException(status_code=404, detail="media_not_found")
    timestamp = evidence.time_ms / 1000.0
    bbox = list(evidence.bbox_xyxy) if evidence.bbox_xyxy else None
    if request.query_params.get("kind", "").lower() == "full":
        annotated = request.query_params.get("annotated", "false").lower() not in ("false", "0", "no")
        path = await asyncio.to_thread(
            _get_sample_full_frame, root, key.camera_id, video_id, track_id,
            sample_id, annotated, timestamp, bbox, run_id=run_id,
        )
        if path is not None and path.is_file():
            return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    try:
        path = resolve_sample_media(key, sample_id, snapshot, root)
    except (UnknownMediaReference, UnavailableMedia):
        path = None
    if path is None or not path.is_file():
        path = await asyncio.to_thread(
            _get_sample_person_crop, root, key.camera_id, video_id, track_id,
            sample_id, timestamp, bbox, run_id=run_id,
        )
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="media_not_found")
    try:
        path = cached_blurred_image(path, root) or await asyncio.get_running_loop().run_in_executor(
            _PRIVACY_EXECUTOR, blurred_image, path, root,
        )
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=503, detail="privacy_image_unavailable") from exc
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/cameras")
async def create_camera(body: CameraCreateRequest, request: Request, _: dict = Depends(require_admin)):
    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    try:
        repository.create_camera(
            body.name,
            body.expected_version,
            snapshot,
            asset_ids=body.asset_ids,
            recorded_start_time=body.recorded_start_time,
        )
    except Exception as exc:
        _raise_mutation_error(exc)
    return _catalog(repository, snapshot, request)


@router.delete("/cameras/{camera_id}", dependencies=[Depends(require_admin)])
async def delete_camera(camera_id: str, request: Request, expected_version: int | None = None):
    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    if expected_version is None:
        try:
            body = await request.json()
            if isinstance(body, dict) and "expected_version" in body:
                expected_version = int(body["expected_version"])
        except Exception:
            pass
    if expected_version is None:
        raise HTTPException(status_code=422, detail="missing_expected_version")
    try:
        repository.delete_camera(camera_id, expected_version, snapshot)
    except Exception as exc:
        _raise_mutation_error(exc)
    try:
        get_store(request).delete_camera_playback(camera_id)
    except Exception:
        logger.exception("Could not clear playback state for deleted camera %s", camera_id)
    return _catalog(repository, snapshot, request)


@router.patch("/cameras/{camera_id}", dependencies=[Depends(require_admin)])
async def rename_camera(camera_id: str, body: CameraRenameRequest, request: Request):
    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    try:
        repository.rename_camera(
            camera_id,
            body.name,
            body.expected_version,
            snapshot,
            recorded_start_time=body.recorded_start_time,
        )
    except Exception as exc:
        _raise_mutation_error(exc)
    return _catalog(repository, snapshot, request)


@router.put("/cameras/{camera_id}/playlist", dependencies=[Depends(require_admin)])
async def set_playlist(camera_id: str, body: PlaylistUpdateRequest, request: Request):
    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    try:
        repository.set_playlist(camera_id, body.asset_ids, body.expected_version, snapshot)
    except Exception as exc:
        _raise_mutation_error(exc)
    try:
        get_store(request).delete_camera_playback(camera_id, body.asset_ids)
    except Exception:
        logger.exception("Could not clear stale playback state for camera %s", camera_id)
    return _catalog(repository, snapshot, request)


@router.put("/cameras/{camera_id}/playback")
async def save_camera_playback(camera_id: str, body: CameraPlaybackRequest, request: Request,
                               user: dict = Depends(require_user)):
    repository = get_repository(request)
    try:
        library = repository.load()
        camera = next((item for item in library.cameras if item.camera_id == camera_id), None)
        if camera is None:
            raise WorkspaceNotFound("camera not found")
        if body.asset_id not in camera.asset_ids:
            raise ValueError("playback asset is not assigned to camera")
        asset = next((item for item in library.assets if item.asset_id == body.asset_id), None)
        if asset is None:
            raise WorkspaceNotFound("asset not found")
        seconds = min(body.seconds, asset.duration_ms / 1000) if asset.duration_ms > 0 else body.seconds
        playback = get_store(request).save_camera_playback(user["id"], camera_id, body.asset_id, seconds)
    except Exception as exc:
        _raise_mutation_error(exc)
    return {"camera_id": camera_id, **playback}


@router.post("/assets", dependencies=[Depends(require_admin)])
async def upload_asset(request: Request, filename: str, upload_id: UUID | None = None):
    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    from src.services.search.workspace_processing import (
        enqueue_asset_privacy,
        enqueue_asset_processing,
        release_processing_slot,
        reserve_processing_slot,
    )

    if not reserve_processing_slot():
        raise HTTPException(
            status_code=429,
            detail="processing_queue_full",
            headers={"Retry-After": "15"},
        )
    processing_slot_reserved = True
    staged_path = None
    asset = None
    committed = False
    progress_id = f"asset-{(upload_id or uuid4()).hex}"
    progress = ProgressStore(repository.data_root, progress_id)
    if progress.path.exists():
        try:
            if not progress.read()["checkpoint"].get("upload_pending"):
                raise ValueError("Upload already committed")
            progress.reserve_resume(("upload",))
        except ValueError as exc:
            release_processing_slot()
            raise HTTPException(409, detail="upload_id_exists") from exc
    progress.checkpoint(filename=filename, upload_pending=True)

    def rollback_files():
        if asset is None or committed:
            return
        for relative in (asset.original_path, asset.playback_path):
            contained, path = _path_is_contained(relative, repository.data_root)
            if contained:
                path.unlink(missing_ok=True)

    try:
        total_bytes = int(request.headers.get("content-length", "0"))
        with progress.stage("upload", {"total_bytes": total_bytes}):
            staged_path = await workspace_import.stream_upload(
                request.stream(), filename, repository.data_root, max_bytes=_upload_limit(),
                progress=lambda loaded: progress.update("upload", 100 * loaded / total_bytes if total_bytes else None,
                                                        {"bytes": loaded, "total_bytes": total_bytes}),
            )
            progress.update("upload", 99, {"bytes": staged_path.stat().st_size}, force=True)
            progress.checkpoint(staged_path=staged_path.relative_to(repository.data_root).as_posix())
        with progress.stage("prepare"):
            asset = await asyncio.to_thread(
                workspace_import.prepare_uploaded_asset, staged_path, filename, repository.data_root,
                probe=workspace_import.probe_media, prepare=workspace_import.prepare_media,
                asset_id=progress_id, keep_on_failure=True,
                progress=lambda percent, metrics: progress.update("prepare", percent, metrics,
                    force=percent is not None and percent >= 99),
            )
            progress.update("prepare", 99, {"width": asset.width, "height": asset.height,
                                            "duration_ms": asset.duration_ms}, force=True)
        repository.add_asset(asset, snapshot)
        committed = True
        progress.checkpoint(upload_pending=False)
    except UploadTooLarge as exc:
        logger.warning("Upload too large for %s: %s", filename, exc)
        raise HTTPException(status_code=413, detail="upload_too_large") from exc
    except InvalidUpload as exc:
        logger.warning("Invalid upload for %s: %s", filename, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WorkspaceVersionConflict as exc:
        rollback_files()
        raise HTTPException(status_code=409, detail="version_conflict") from exc
    except WorkspaceStateError as exc:
        rollback_files()
        raise HTTPException(status_code=409, detail="workspace_state_invalid") from exc
    except (ValueError, TypeError) as exc:
        rollback_files()
        raise HTTPException(status_code=422, detail="invalid_workspace_asset") from exc
    except (OSError, RuntimeError) as exc:
        rollback_files()
        raise HTTPException(status_code=400, detail="upload_interrupted") from exc
    except Exception as exc:
        rollback_files()
        raise HTTPException(status_code=500, detail="workspace_import_failed") from exc
    finally:
        if staged_path is not None and (committed or not progress.completed("upload")):
            try:
                staged_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove staged upload %s", staged_path, exc_info=True)
        if not committed and processing_slot_reserved:
            release_processing_slot()
            processing_slot_reserved = False

    try:
        enqueue_asset_privacy(
            asset.asset_id,
            repository.data_root,
            repository.data_root / asset.playback_path,
        )
    except Exception as exc:
        logger.exception("Could not queue privacy for uploaded asset %s", asset.asset_id)
        progress.fail("privacy", exc)
        try:
            repository.patch_asset(asset.asset_id, privacy_status="pending", privacy_error="privacy_queue_failed")
        except Exception:
            logger.exception("Could not save privacy queue status for asset %s", asset.asset_id)

    try:
        catalog = _catalog(repository, snapshot, request)
        catalog["imported_asset_id"] = asset.asset_id
    except Exception:
        release_processing_slot()
        try:
            repository.patch_asset(asset.asset_id, processing_status="failed", processing_error="catalog_failed")
        except Exception:
            logger.exception("Could not mark upload %s as failed after catalog error", asset.asset_id)
        raise

    try:
        queued = enqueue_asset_processing(asset.asset_id, repository.data_root)
        processing_slot_reserved = False
        if not queued:
            progress.fail("tracking", RuntimeError("Could not enqueue processing job"))
            repository.patch_asset(asset.asset_id, processing_status="failed", processing_error="processing_queue_failed")
            catalog = _catalog(repository, snapshot, request)
            catalog["imported_asset_id"] = asset.asset_id
    except Exception:
        if processing_slot_reserved:
            release_processing_slot()
            processing_slot_reserved = False
        logger.exception("Could not queue processing for uploaded asset %s", asset.asset_id)
        try:
            repository.patch_asset(
                asset.asset_id,
                processing_status="pending" if get_settings().job_backend == "rq" else "failed",
                processing_error="processing_queue_failed",
            )
        except Exception:
            logger.exception("Could not persist queue failure for asset %s", asset.asset_id)

    return catalog


@router.delete("/assets/{asset_id}", dependencies=[Depends(require_admin)])
async def delete_asset(asset_id: str, request: Request):
    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    try:
        repository.delete_asset(asset_id, snapshot)
    except Exception as exc:
        _raise_mutation_error(exc)
    return _catalog(repository, snapshot, request)


@router.api_route("/assets/{asset_id}/media", methods=["GET", "HEAD"])
def asset_media(asset_id: str, request: Request, user: dict = Depends(require_user)):
    from src.data.privacy_paths import ready_video

    repository = get_repository(request)
    snapshot = _current_snapshot(request)
    try:
        if user["role"] == "staff":
            library = repository.load(snapshot)
            if not any(asset_id in camera.asset_ids for camera in library.cameras):
                raise HTTPException(status_code=404, detail="asset_not_found")
        path = ready_video(repository.media_path(asset_id, snapshot), repository.data_root)
    except WorkspaceNotFound as exc:
        raise HTTPException(status_code=404, detail="asset_not_found") from exc
    except WorkspaceStateError as exc:
        raise HTTPException(status_code=409, detail="asset_media_unavailable") from exc
    except OSError as exc:
        raise HTTPException(status_code=409, detail="privacy_video_not_ready") from exc
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-store"})


_PARSED_BOXES_CACHE: dict[str, tuple[tuple[int, int, int], dict[str, list[dict]]]] = {}


def _parse_boxes_file_sync(file_path: Path) -> dict[str, list[dict]]:
    """Parse boxes.jsonl synchronously into a map of normalized track_id -> boxes."""
    track_map: dict[str, list[dict]] = {}
    if not file_path.is_file():
        return track_map

    try:
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                raw_tid = item.get("track_id", "")
                if not raw_tid:
                    continue
                norm_tid = raw_tid.strip().replace(" ", "_").lower()
                box_entry = {
                    "frame_id": item.get("frame_id"),
                    "time_ms": round(float(item.get("timestamp", 0)) * 1000),
                    "bbox_xyxy": item.get("bbox"),
                }
                track_map.setdefault(norm_tid, []).append(box_entry)
                if raw_tid != norm_tid:
                    track_map.setdefault(raw_tid, []).append(box_entry)
    except Exception:
        logger.exception("Failed to parse boxes file %s", file_path)
    return track_map


async def _get_cached_boxes_for_file(file_path: Path) -> dict[str, list[dict]]:
    """Get parsed boxes for a file, leveraging threadpool for non-blocking file I/O."""
    if file_path.is_symlink() or file_path.parent.is_symlink() or not file_path.is_file():
        return {}
    try:
        file_stat = file_path.stat()
        if file_stat.st_size > 16 * 1024 * 1024:
            return {}
        mtime = (file_stat.st_ino, file_stat.st_size, file_stat.st_mtime_ns)
    except OSError:
        return {}

    cache_key = str(file_path)
    cached = _PARSED_BOXES_CACHE.get(cache_key)
    if cached and cached[0] == mtime:
        return cached[1]

    parsed = await asyncio.to_thread(_parse_boxes_file_sync, file_path)
    if len(_PARSED_BOXES_CACHE) >= 8:
        _PARSED_BOXES_CACHE.pop(next(iter(_PARSED_BOXES_CACHE)))
    _PARSED_BOXES_CACHE[cache_key] = (mtime, parsed)
    return parsed


def _read_json_file_sync(p: Path) -> dict | list:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@router.get("/tracks/{track_id}/boxes")
async def track_boxes(track_id: str, request: Request, user: dict = Depends(require_user)):
    repository = get_repository(request)
    data_root = repository.data_root
    uploaded_match = re.fullmatch(r"(asset-[0-9a-f]{32})_track_\d+", track_id)
    if uploaded_match:
        library = _workspace_library_or_error(repository, _current_snapshot(request))
        if repository.load_warning:
            raise HTTPException(status_code=503, detail="workspace_state_invalid")
        if not any(
            asset.asset_id == uploaded_match[1]
            and asset.processing_status in {"indexed_mock", "partial"}
            and asset.source_camera_id == f"cam_{asset.asset_id}"
            and (user["role"] == "admin" or any(asset.asset_id in camera.asset_ids for camera in library.cameras))
            for asset in library.assets
        ):
            raise HTTPException(status_code=404, detail="track_not_found")
    candidates = [
        data_root / "tracking" / "workspace_3videos" / "boxes.jsonl",
        data_root / "tracking" / "metadata" / "boxes.jsonl",
        data_root / "tracking" / "demo" / "metadata" / "boxes.jsonl",
    ]
    if uploaded_match:
        candidates = [data_root / "tracking" / "workspace_3videos" / uploaded_match[1] / "boxes.jsonl"]
    norm_target = track_id.strip().replace(" ", "_").lower()
    clean_digits = "".join(filter(str.isdigit, track_id))

    # 1. Exact match & normalized space/underscore match from parsed boxes cache (non-blocking)
    for candidate in candidates:
        track_map = await _get_cached_boxes_for_file(candidate)
        matched = track_map.get(norm_target) or track_map.get(track_id)
        if matched:
            boxes = [
                {
                    "frame_id": b["frame_id"],
                    "time_ms": b["time_ms"],
                    "bbox_xyxy": b["bbox_xyxy"],
                }
                for b in matched
            ]
            boxes.sort(key=lambda b: b["time_ms"])
            return {"track_id": track_id, "boxes": boxes}

    # 2. Keyframe evidence from attributes files (workspace / garage / demo / cameras)
    attr_files = [
        data_root / "attributes" / "garage_attributes.auto.json",
        data_root / "attributes" / "demo_attributes.auto.json",
    ]
    ws_attr = data_root / "attributes" / "workspace_attributes.auto.json"
    if ws_attr.is_file():
        attr_files.insert(0, ws_attr)
    cameras_dir = data_root / "attributes" / "cameras"
    if cameras_dir.is_dir():
        for p in sorted(cameras_dir.glob("*.json")):
            if p not in attr_files:
                attr_files.append(p)
    for af in attr_files:
        if af.is_file():
            try:
                data = await asyncio.to_thread(_read_json_file_sync, af)
                tracks = data.get("tracks", data) if isinstance(data, dict) else data
                for t in tracks:
                    raw_tid = t.get("track_id", "")
                    if raw_tid == track_id or raw_tid.strip().replace(" ", "_").lower() == norm_target:
                        ev_list = t.get("evidence", [])
                        if ev_list:
                            boxes = []
                            for idx, ev in enumerate(ev_list):
                                bbox = ev.get("bbox_xyxy")
                                if bbox and len(bbox) == 4:
                                    boxes.append(
                                        {
                                            "frame_id": idx,
                                            "time_ms": ev.get("time_ms", 0),
                                            "bbox_xyxy": bbox,
                                        }
                                    )
                            if boxes:
                                boxes.sort(key=lambda b: b["time_ms"])
                                return {"track_id": track_id, "boxes": boxes}
            except Exception:
                pass

    # 3. Suffix / fuzzy match (only for non-camera prefixed queries)
    has_cam_prefix = any(p in norm_target for p in ["cầu_thang", "cửa_trước", "cửa_sau", "nhà_xe", "demo_cam"])
    if not has_cam_prefix:
        for candidate in candidates:
            track_map = await _get_cached_boxes_for_file(candidate)
            for k, matched in track_map.items():
                digits_tid = "".join(filter(str.isdigit, k))
                if k.endswith(f"_{norm_target}") or (
                    clean_digits
                    and digits_tid
                    and digits_tid.lstrip("0") == clean_digits.lstrip("0")
                    and (clean_digits in k)
                ):
                    boxes = [
                        {
                            "frame_id": b["frame_id"],
                            "time_ms": b["time_ms"],
                            "bbox_xyxy": b["bbox_xyxy"],
                        }
                        for b in matched
                    ]
                    if boxes:
                        boxes.sort(key=lambda b: b["time_ms"])
                        return {"track_id": track_id, "boxes": boxes}

    return {"track_id": track_id, "boxes": []}
