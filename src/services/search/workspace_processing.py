"""Queue independent tracking and head/plate privacy jobs for uploaded videos."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore

from src.config import get_settings
from src.data.privacy_paths import DEFAULT_MODEL, HEAD_MODEL, PLATE_MODEL, blurred_video_path, ready_video, source_key
from src.runtime import resource_budget
from src.services.search.processing_progress import DEPENDENCIES, MAIN_STAGES, ProgressStore, invoke_progress
from src.services.search.workspace_repository import WorkspaceNotFound, WorkspaceRepository, WorkspaceStateError

logger = logging.getLogger(__name__)
_PROCESSING_QUEUE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workspace-video-processing")
_MAX_OUTSTANDING_JOBS = resource_budget(get_settings().resource_mode).outstanding_jobs  # one running and at most two waiting
_PROCESSING_SLOTS = BoundedSemaphore(_MAX_OUTSTANDING_JOBS)
_PRIVACY_QUEUE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workspace-face-plate-privacy")
_PRIVACY_OPTIONS = {
    "model": str(DEFAULT_MODEL), "input_size": 960, "score": 0.3, "threads": 1,
    "full_scan_every": 10, "block_size": 18, "margin": 0.1,
    "supplement_head_model": str(HEAD_MODEL), "supplement_head_size": 640,
    "supplement_scan_every": 15, "head_score": 0.2, "head_margin": 0.2,
    "plate_detection_interval": 10, "plate_full_frame": True,
}


def blur_video(*args, progress=None, **kwargs):
    from src.data.privacy_worker import blur_video as run

    return run(*args, progress=progress, **kwargs)


@lru_cache(maxsize=1)
def _redis_connection(url: str):
    from redis import Redis

    return Redis.from_url(url)


def _rq_queue(name: str):
    from rq import Queue
    from rq.serializers import JSONSerializer

    return Queue(name, connection=_redis_connection(get_settings().redis_url), serializer=JSONSerializer)


def _enqueue_rq(name: str, function: str, asset_id: str, data_root: Path, job_id: str):
    from rq.exceptions import DuplicateJobError

    queue = _rq_queue(name)
    existing = queue.fetch_job(job_id)
    if existing is not None:
        if str(existing.get_status()) in {"JobStatus.QUEUED", "JobStatus.STARTED", "JobStatus.DEFERRED",
                                          "JobStatus.SCHEDULED", "queued", "started", "deferred", "scheduled"}:
            return existing
        existing.delete()
    try:
        return queue.enqueue(
            function, asset_id, str(data_root), job_id=job_id, unique=True,
            job_timeout=21600, result_ttl=3600, failure_ttl=86400,
        )
    except DuplicateJobError:
        return queue.fetch_job(job_id)


def _rq_status(name: str, job_id: str) -> str | None:
    job = _rq_queue(name).fetch_job(job_id)
    return str(job.get_status()).rsplit(".", 1)[-1].lower() if job is not None else None


def reserve_processing_slot() -> bool:
    """Reserve capacity before accepting a video upload."""
    if not _PROCESSING_SLOTS.acquire(blocking=False):
        return False
    keep_slot = False
    try:
        if get_settings().job_backend == "rq":
            from rq.registry import StartedJobRegistry

            for name in ("tracking", "privacy"):
                queue = _rq_queue(name)
                if len(queue) + StartedJobRegistry(queue=queue).count >= _MAX_OUTSTANDING_JOBS:
                    return False
        keep_slot = True
        return True
    finally:
        if not keep_slot:
            _PROCESSING_SLOTS.release()


def release_processing_slot() -> None:
    _PROCESSING_SLOTS.release()


def _set_processing_state(asset_id: str, data_root: Path, status: str, error: str | None = None) -> None:
    repository = WorkspaceRepository(data_root)
    try:
        repository.patch_asset(asset_id, processing_status=status, processing_error=error)
    except WorkspaceNotFound:
        return


def _set_privacy_state(asset_id: str, data_root: Path, status: str, error: str | None = None) -> bool:
    try:
        WorkspaceRepository(data_root).patch_asset(asset_id, privacy_status=status, privacy_error=error)
        return True
    except WorkspaceNotFound:
        return False


def _process_privacy_asset(asset_id: str, data_root: Path, source: Path) -> None:
    started_at = time.monotonic()
    progress = ProgressStore(data_root, asset_id)
    try:
        if not _set_privacy_state(asset_id, data_root, "processing"):
            return
        if blurred_video_path(source, data_root).is_file():
            progress.update("privacy", 100, status="completed", force=True)
            _set_privacy_state(asset_id, data_root, "ready")
            return
        with progress.stage("privacy"):
            if not DEFAULT_MODEL.is_file() or not HEAD_MODEL.is_file() or not PLATE_MODEL.is_file():
                raise FileNotFoundError("SCRFD, head, or plate model is missing")
            options = {**_PRIVACY_OPTIONS, "threads": get_settings().privacy_threads,
                       "plate_yolo_model": str(get_settings().tracking_yolo_model)}
            result = invoke_progress(blur_video, source, None, data_root, options,
                                     progress=lambda percent, metrics: progress.update("privacy", percent, metrics))
            ready_video(source, data_root)
            progress.update("privacy", 99, {"processed_frames": result["frames"],
                            "head_regions": result.get("head_regions", 0), "plate_regions": result["plate_regions"]}, force=True)
        _set_privacy_state(asset_id, data_root, "ready")
        logger.info(
            "Head/plate privacy complete for asset %s in %.1fs (%d frames, %d plate regions)",
            asset_id, time.monotonic() - started_at, result["frames"],
            result["plate_regions"],
        )
    except FileNotFoundError:
        logger.exception("Privacy model missing for asset %s", asset_id)
        _set_privacy_state(asset_id, data_root, "failed", "privacy_model_missing")
        raise
    except Exception:
        logger.exception("Head/plate privacy processing failed for asset %s", asset_id)
        try:
            _set_privacy_state(asset_id, data_root, "failed", "privacy_failed")
        except Exception:
            logger.exception("Could not save face privacy failure for asset %s", asset_id)
        raise


def enqueue_asset_privacy(asset_id: str, data_root: Path, source: Path):
    """Start independent full-frame blurring alongside tracking for this source video."""
    data_root, source = Path(data_root), Path(source)
    if blurred_video_path(source, data_root).is_file():
        ProgressStore(data_root, asset_id).update("privacy", 100, {"cached": True}, status="completed", force=True)
        _set_privacy_state(asset_id, data_root, "ready")
        return
    if get_settings().job_backend == "rq":
        return _enqueue_rq("privacy", "src.services.search.workspace_processing.run_privacy_job",
                           asset_id, data_root, f"privacy-{asset_id}-{source_key(source)}")
    return _PRIVACY_QUEUE.submit(_process_privacy_asset, asset_id, data_root, source)


def run_privacy_job(asset_id: str, data_root: str) -> None:
    """RQ entrypoint; resolve the current asset path at execution time."""
    import cv2

    cv2.setNumThreads(1)
    repository = WorkspaceRepository(Path(data_root))
    try:
        source = repository.media_path(asset_id)
    except (WorkspaceNotFound, WorkspaceStateError):
        return
    _process_privacy_asset(asset_id, repository.data_root, source)


def recover_privacy_jobs(data_root: Path) -> int:
    """Resume missing privacy outputs after restart, including older uploaded assets."""
    repository = WorkspaceRepository(data_root)
    if not repository.library_path.is_file():
        return 0
    count = 0
    for asset in repository.load().assets:
        try:
            source = repository.media_path(asset.asset_id)
            if blurred_video_path(source, repository.data_root).is_file():
                if asset.privacy_status != "ready":
                    repository.patch_asset(asset.asset_id, privacy_status="ready", privacy_error=None)
                continue
            if get_settings().job_backend == "rq":
                if asset.privacy_status == "failed":
                    continue
                job_id = f"privacy-{asset.asset_id}-{source_key(source)}"
                if _rq_status("privacy", job_id) == "failed":
                    store = ProgressStore(data_root, asset.asset_id)
                    if not any(item["id"] == "privacy" and item["status"] == "failed" for item in store.read()["stages"]):
                        store.fail("privacy", RuntimeError("Privacy worker stopped before completing this step"))
                    repository.patch_asset(asset.asset_id, privacy_status="failed", privacy_error="privacy_worker_failed")
                    continue
            if asset.privacy_status not in {"pending", "processing"}:
                repository.patch_asset(asset.asset_id, privacy_status="pending", privacy_error=None)
            enqueue_asset_privacy(asset.asset_id, repository.data_root, source)
            count += 1
        except Exception:
            logger.exception("Could not recover privacy job for asset %s", asset.asset_id)
    return count


def recover_processing_jobs(data_root: Path) -> int:
    """Requeue upload tracking jobs lost between asset commit and submission."""
    if get_settings().job_backend != "rq":
        return 0
    repository = WorkspaceRepository(data_root)
    if not repository.library_path.is_file():
        return 0
    count = 0
    for asset in repository.load().assets:
        store = ProgressStore(data_root, asset.asset_id)
        saved = store.read()
        if asset.processing_status == "partial" and not saved["checkpoint"].get("main_resume_reserved") and not any(
            item["status"] == "running" and item["id"] in MAIN_STAGES for item in saved["stages"]
        ):
            continue
        if asset.processing_status not in {"pending", "processing", "partial"}:
            continue
        try:
            if _rq_status("tracking", f"tracking-{asset.asset_id}") == "failed":
                stages = store.read()["stages"]
                active = [item["id"] for item in stages if item["status"] == "running" and item["id"] != "privacy"]
                if not active and (saved["checkpoint"].get("main_resume_reserved") or not any(
                    item["status"] == "failed" for item in stages if item["id"] != "privacy"
                )):
                    completed = {item["id"] for item in stages if item["status"] == "completed"}
                    active = [next((item["id"] for item in stages if item["id"] in MAIN_STAGES
                        and item["status"] == "pending" and set(DEPENDENCIES[item["id"]]).issubset(completed)), "tracking")]
                for step in active:
                    store.fail(step, RuntimeError("Processing worker stopped before completing this step"))
                repository.patch_asset(asset.asset_id, processing_status="partial" if asset.processing_status == "partial" else "failed",
                                       processing_error="tracking_worker_failed")
                continue
            _enqueue_rq("tracking", "src.services.search.workspace_processing.run_processing_job",
                        asset.asset_id, repository.data_root, f"tracking-{asset.asset_id}")
            count += 1
        except Exception:
            logger.exception("Could not recover tracking job for asset %s", asset.asset_id)
    return count


def _process_asset(asset_id: str, data_root: Path, release_slot: bool = True) -> None:
    try:
        current = next((item for item in WorkspaceRepository(data_root).load().assets if item.asset_id == asset_id), None)
        _set_processing_state(asset_id, data_root, "partial" if current and current.processing_status == "partial" else "processing")
        from src.services.search.auto_ingest_service import run_auto_ingestion

        run_auto_ingestion(asset_id, data_root, resume=True)
        asset = next((item for item in WorkspaceRepository(data_root).load().assets if item.asset_id == asset_id), None)
        if asset is not None and asset.processing_status == "failed":
            raise RuntimeError(asset.processing_error or "Processing paused")
    except Exception:
        logger.exception("Background processing failed for asset %s", asset_id)
        try:
            asset = next((item for item in WorkspaceRepository(data_root).load().assets if item.asset_id == asset_id), None)
            if asset is not None and asset.processing_status not in {"failed", "partial"}:
                _set_processing_state(asset_id, data_root, "failed", "processing_failed")
        except Exception:
            logger.exception("Could not save failed status for asset %s", asset_id)
        raise
    finally:
        if release_slot:
            release_processing_slot()


def run_processing_job(asset_id: str, data_root: str) -> None:
    """RQ entrypoint for the existing YOLO/OSNet/VLM ingestion."""
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(get_settings().tracking_threads)
    _process_asset(asset_id, Path(data_root), release_slot=False)


def enqueue_asset_processing(asset_id: str, data_root: Path) -> bool:
    """Submit one job that already owns a reserved processing slot."""
    try:
        if get_settings().job_backend == "rq":
            _enqueue_rq("tracking", "src.services.search.workspace_processing.run_processing_job",
                        asset_id, Path(data_root), f"tracking-{asset_id}")
            release_processing_slot()
            return True
        _PROCESSING_QUEUE.submit(_process_asset, asset_id, Path(data_root))
        return True
    except Exception:
        release_processing_slot()
        logger.exception("Background processing queue is unavailable for asset %s", asset_id)
        try:
            WorkspaceRepository(data_root).patch_asset(
                asset_id,
                processing_status="partial" if any(ProgressStore(data_root, asset_id).completed(f"{kind}_index")
                    for kind in ("person", "vehicle")) else ("pending" if get_settings().job_backend == "rq" else "failed"),
                processing_error="processing_queue_failed",
            )
        except Exception:
            logger.exception("Could not save failed queue status for asset %s", asset_id)
        return False
