"""Offline camera search and media API."""

import asyncio
import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from src.agents.search_parser import interpret
from src.models.search import (
    Diagnostic,
    InterpretationResult,
    InterpretRequest,
    RecordKey,
    SampleMedia,
    SampleMediaMetadata,
    SearchRequest,
    SearchResponse,
)
from src.services.access_control import require_user
from src.services.search.json_repository import DatasetPaths, DatasetSnapshot, load_snapshot
from src.services.search.media import (
    UnavailableMedia,
    UnknownMediaReference,
    resolve_sample_media,
    resolve_video_media,
)
from src.services.search.service import search_records
from src.services.search.structured import _valid_scoped_videos

router = APIRouter(prefix="/search", tags=["search"], dependencies=[Depends(require_user)])
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _REPO_ROOT / "data"
_PRIVACY_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="search-privacy")


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(code=code, record_key=None, field=None, message=message)


def _paths(data_root: Path) -> DatasetPaths:
    demo = data_root / "index" / "search_ui" / "demo"
    return DatasetPaths(demo / "videos.jsonl", demo / "records.jsonl", demo / "manifest.json")


def _current_snapshot(request: Request) -> tuple[DatasetSnapshot | None, Path, list[Diagnostic]]:
    state = request.app.state
    from src.config import get_settings

    data_root = Path(getattr(state, "search_data_root", get_settings().search_data_root))
    injected = getattr(state, "search_snapshot", None)
    if getattr(state, "search_snapshot_injected", False) and injected is not None:
        return injected, Path(getattr(state, "search_snapshot_root", data_root)), []
    try:
        snapshot = load_snapshot(_paths(data_root), data_root)
        state.search_snapshot = snapshot
        state.search_snapshot_root = data_root
        return snapshot, data_root, []
    except (OSError, ValueError):
        previous = getattr(state, "search_snapshot", None)
        if previous is not None:
            previous_root = Path(getattr(state, "search_snapshot_root", data_root))
            return previous, previous_root, [
                _diagnostic("snapshot_stale", "Dataset reload failed; serving the last valid snapshot.")
            ]
        return None, data_root, [
            _diagnostic("dataset_not_ready", "The normalized search dataset is not available.")
        ]


def _sample_url(key: RecordKey, sample_id: str) -> str:
    ids = [key.camera_id, key.video_id, key.run_id, key.track_id, sample_id]
    encoded = [quote(value, safe="") for value in ids]
    if str(key.video_id).startswith("asset-"):
        return (
            f"/api/v1/workspace/records/{encoded[0]}/{encoded[1]}/{encoded[2]}"
            f"/{encoded[3]}/samples/{encoded[4]}/media"
        )
    return (
        f"/api/v1/search/cameras/{encoded[0]}/videos/{encoded[1]}"
        f"/runs/{encoded[2]}/tracks/{encoded[3]}/samples/{encoded[4]}/media"
    )


@router.post("/interpret", response_model=InterpretationResult)
async def interpret_query(body: InterpretRequest, request: Request) -> InterpretationResult:
    snapshot, _, _ = _current_snapshot(request)
    if snapshot is not None:
        try:
            _valid_scoped_videos(snapshot, body.scope)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="invalid_scope") from exc
    return interpret(body.text, body.scope)


@router.post("", response_model=SearchResponse)
async def search(body: SearchRequest, request: Request) -> SearchResponse:
    snapshot, data_root, diagnostics = _current_snapshot(request)
    if snapshot is None:
        if body.query.semantic_query is not None:
            diagnostics.append(
                _diagnostic("semantic_unavailable", "Semantic ranking is not enabled; structured search requires a dataset.")
            )
        return SearchResponse(
            status="not_ready",
            interpreted_query=body.query,
            matches=[],
            diagnostics=diagnostics,
            total=0,
            truncated=False,
            snapshot_id=None,
            semantic_status="unavailable" if body.query.semantic_query else "disabled",
            dataset_mode="mock",
        )
    try:
        ranker = getattr(request.app.state, "search_ranker", None)
        if ranker is None and body.query.semantic_query is not None:
            from src.services.search.semantic import runtime_ranker

            ranker = runtime_ranker(request)
        response = await asyncio.to_thread(
            search_records, snapshot, body.query, body.limit, ranker, data_root=data_root
        )
    except ValueError as exc:
        if str(exc) == "invalid_scope":
            raise HTTPException(status_code=422, detail="invalid_scope") from exc
        raise HTTPException(status_code=422, detail="invalid_search_request") from exc

    enriched = []
    for match in response.matches:
        key = RecordKey(
            camera_id=match.record.camera_id,
            video_id=match.record.video_id,
            run_id=match.record.run_id,
            track_id=match.record.track_id,
        )
        sample_media = []
        for evidence in match.record.evidence:
            metadata = snapshot.sample_media.get((key, evidence.sample_id), SampleMediaMetadata(image_kind="unknown"))
            try:
                resolve_sample_media(key, evidence.sample_id, snapshot, data_root)
                available = True
            except (UnknownMediaReference, UnavailableMedia):
                available = False
            sample_media.append(
                SampleMedia(
                    sample_id=evidence.sample_id,
                    url=_sample_url(key, evidence.sample_id),
                    metadata=metadata,
                    available=available,
                )
            )
        enriched.append(match.model_copy(update={"sample_media": sample_media}))
    return response.model_copy(update={"matches": enriched, "diagnostics": response.diagnostics + diagnostics})


@router.get("/catalog")
async def catalog(request: Request):
    snapshot, data_root, diagnostics = _current_snapshot(request)
    from src.services.search.semantic import runtime_semantic_capability

    semantic_capability = runtime_semantic_capability()
    if snapshot is None:
        return {
            "dataset_mode": "mock",
            "snapshot_id": None,
            "cameras": [],
            "videos": [],
            "capabilities": {"structured": True, "semantic": semantic_capability},
            "diagnostics": diagnostics,
        }
    camera_ids = sorted({camera_id for camera_id, _ in snapshot.videos})
    videos = []
    for key, metadata in sorted(snapshot.videos.items()):
        try:
            resolve_video_media(key[0], key[1], snapshot, data_root)
            media_available = True
        except (UnknownMediaReference, UnavailableMedia):
            media_available = False
        videos.append(
            {
                **metadata.model_dump(mode="json"),
                "selected_run_id": snapshot.active_runs.get(key),
                "media_available": media_available,
            }
        )
    return {
        "dataset_mode": snapshot.dataset_mode,
        "snapshot_id": snapshot.snapshot_id,
        "cameras": [{"camera_id": camera_id, "name": camera_id} for camera_id in camera_ids],
        "videos": videos,
        "capabilities": {"structured": True, "semantic": semantic_capability},
        "diagnostics": snapshot.diagnostics + diagnostics,
    }


def _is_h264_playable(path: Path) -> bool:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        codec = res.stdout.strip().lower()
        return codec in ("h264", "avc1", "vp8", "vp9", "av1")
    except Exception:
        return True


def _get_web_playable_path(path: Path) -> Path:
    if not path.is_file():
        return path
    if _is_h264_playable(path):
        return path
    cached = path.with_name(f"{path.stem}_web.mp4")
    if cached.is_file() and cached.stat().st_size > 0:
        return cached
    try:
        tmp_cached = path.with_name(f"{path.stem}_web_tmp.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_cached),
            ],
            check=True,
            timeout=60,
        )
        tmp_cached.rename(cached)
        return cached
    except Exception:
        return path


def _privacy_video_path(path: Path, data_root: Path) -> Path:
    """Resolve a source video to a published privacy-blurred artifact.

    Legacy search fallbacks can discover files outside the normalized snapshot.
    They must follow the same privacy gate as workspace and snapshot media instead
    of returning the source path directly.
    """
    from src.data.privacy_paths import ready_video

    resolved = path.resolve()
    blurred_root = (data_root / "privacy" / "blurred" / "videos").resolve()
    if resolved == blurred_root or blurred_root in resolved.parents:
        return path
    return ready_video(path, data_root)


async def _privacy_image_path(path: Path, data_root: Path) -> Path:
    """Return a cached/generated blurred image for any evidence fallback."""
    from src.data.privacy_worker import blurred_image, cached_blurred_image

    resolved = path.resolve()
    blurred_root = (data_root / "privacy" / "blurred" / "images").resolve()
    if resolved == blurred_root or blurred_root in resolved.parents:
        return path
    cached = cached_blurred_image(path, data_root)
    if cached is not None:
        return cached
    return await asyncio.get_running_loop().run_in_executor(
        _PRIVACY_EXECUTOR, blurred_image, path, data_root
    )


def _find_video_path(data_root: Path, vid: str, camera_id: str | None = None) -> Path | None:
    if not vid and not camera_id:
        return None

    clean_vid = Path(vid).stem if vid else ""
    clean_uuid = clean_vid.replace("asset-", "")

    # Priority 0: Workspace repository / library.json
    try:
        from src.services.search.workspace_repository import WorkspaceRepository

        repo = WorkspaceRepository(data_root)
        lib = repo.load()
        for a in lib.assets:
            a_cam = (getattr(a, "source_camera_id", "") or "").lower()
            a_title = (getattr(a, "title", "") or "").lower()
            a_asset_id = (getattr(a, "asset_id", "") or "").lower()
            a_src_vid = (getattr(a, "source_video_id", "") or "").lower()

            match = False
            if vid:
                v_low = vid.lower()
                cv_low = clean_vid.lower()
                cu_low = clean_uuid.lower()
                if (
                    v_low in (a_asset_id, a_title, a_src_vid)
                    or cv_low in (Path(a.title).stem.lower(), a_src_vid)
                    or (cu_low and cu_low in a_asset_id)
                    or (a_cam and a_cam == v_low)
                ):
                    match = True
            if not match and camera_id:
                c_low = camera_id.lower()
                if a_cam == c_low or c_low in a_cam or c_low in a_title:
                    match = True

            if match:
                for rel in (a.playback_path, a.original_path):
                    if rel:
                        p = data_root / rel
                        if p.is_file():
                            return p
    except Exception:
        pass

    # Direct candidates
    candidates = [
        data_root / "videos" / vid if vid else None,
        data_root / "videos" / f"{clean_vid}.mp4" if clean_vid else None,
        data_root / "videos" / f"{clean_vid}.avi" if clean_vid else None,
        data_root / "tracking" / "videos" / f"{clean_vid}.mp4" if clean_vid else None,
        data_root / "tracking" / "demo" / "videos" / f"{clean_vid}.mp4" if clean_vid else None,
        data_root / "processed" / "videos" / f"{clean_vid}.mp4" if clean_vid else None,
        data_root / "processed" / "demo" / "videos" / f"{clean_vid}.mp4" if clean_vid else None,
        data_root / "processed" / "demo" / "videos" / "video1.mp4",
        data_root / "tracking" / "demo" / "videos" / "demo_video1.mp4",
    ]
    if clean_uuid:
        candidates.extend([
            data_root / "index" / "search_ui" / "workspace" / "playback" / f"{clean_uuid}.mp4",
            data_root / "index" / "search_ui" / "workspace" / "originals" / f"{clean_uuid}.mp4",
            data_root / "index" / "search_ui" / "workspace" / "originals" / f"{clean_uuid}.avi",
        ])

    for cand in candidates:
        if cand and cand.is_file():
            return cand

    # Search in workspace playback & originals by glob
    search_dirs = [
        data_root / "index" / "search_ui" / "workspace" / "playback",
        data_root / "index" / "search_ui" / "workspace" / "originals",
        data_root / "tracking" / "videos",
        data_root / "processed" / "videos",
    ]
    for sdir in search_dirs:
        if sdir.is_dir():
            if clean_uuid:
                for p in sdir.glob(f"*{clean_uuid}*.*"):
                    if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv"):
                        return p
            if camera_id:
                for p in sdir.glob(f"*{camera_id}*.*"):
                    if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv"):
                        return p

    # Fallback to any playback mp4
    pb_dir = data_root / "index" / "search_ui" / "workspace" / "playback"
    if pb_dir.is_dir():
        for p in pb_dir.glob("*.mp4"):
            if p.is_file() and not p.name.endswith("_tmp.mp4"):
                return p

    return None


@router.api_route(
    "/cameras/{camera_id}/videos/{video_id}/media", methods=["GET", "HEAD"]
)
def video_media(camera_id: str, video_id: str, request: Request, user: dict = Depends(require_user)):
    snapshot, data_root, _ = _current_snapshot(request)
    if re.fullmatch(r"asset-[0-9a-f]{32}", video_id):
        from src.data.privacy_paths import ready_video
        from src.services.search.workspace_repository import WorkspaceNotFound, WorkspaceRepository, WorkspaceStateError

        repository = WorkspaceRepository(data_root)
        try:
            library = repository.load(snapshot)
            asset = next((item for item in library.assets if item.asset_id == video_id), None)
            if asset is None or asset.source_video_id != video_id:
                raise HTTPException(status_code=404, detail="media_not_found")
            is_valid_cam = (camera_id == f"cam_{video_id}" or camera_id == asset.source_camera_id or any(camera_id == c.camera_id and video_id in c.asset_ids for c in library.cameras))
            if not is_valid_cam:
                raise HTTPException(status_code=404, detail="media_not_found")
            if user["role"] == "staff" and not any(video_id in camera.asset_ids for camera in library.cameras):
                raise HTTPException(status_code=404, detail="media_not_found")
            path = ready_video(repository.media_path(video_id, snapshot), data_root)
        except WorkspaceNotFound as exc:
            raise HTTPException(status_code=404, detail="media_not_found") from exc
        except WorkspaceStateError as exc:
            raise HTTPException(status_code=409, detail="media_unavailable") from exc
        except OSError as exc:
            raise HTTPException(status_code=409, detail="privacy_video_not_ready") from exc
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-store"})
    if snapshot is not None and (camera_id, video_id) in snapshot.videos:
        try:
            path = resolve_video_media(camera_id, video_id, snapshot, data_root)
            from src.data.privacy_paths import ready_video

            try:
                path = ready_video(path, data_root)
            except OSError as exc:
                raise HTTPException(status_code=409, detail="privacy_video_not_ready") from exc
            return FileResponse(_get_web_playable_path(path), media_type="video/mp4", headers={"Cache-Control": "private, no-store"})
        except UnavailableMedia as exc:
            raise HTTPException(status_code=409, detail="media_unavailable") from exc
    found = _find_video_path(data_root, video_id, camera_id)
    if found and found.is_file():
        try:
            found = _privacy_video_path(found, data_root)
        except OSError as exc:
            raise HTTPException(status_code=409, detail="privacy_video_not_ready") from exc
        return FileResponse(_get_web_playable_path(found), media_type="video/mp4", headers={"Cache-Control": "private, no-store"})

    raise HTTPException(status_code=404, detail="media_not_found")


_FRAME_METADATA_CACHE: dict[str, list[dict]] = {}


def _load_frame_metadata(data_root: Path) -> dict[str, list[dict]]:
    global _FRAME_METADATA_CACHE
    if _FRAME_METADATA_CACHE:
        return _FRAME_METADATA_CACHE

    res: dict[str, list[dict]] = {}
    metadata_files = [
        data_root / "tracking" / "metadata" / "frames.jsonl",
        data_root / "tracking" / "demo" / "metadata" / "frames.jsonl",
    ]
    for mf in metadata_files:
        if mf.is_file():
            try:
                with open(mf, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        tid = entry.get("track_id", "")
                        if tid:
                            res.setdefault(tid, []).append(entry)
            except Exception:
                pass

    boxes_files = [
        data_root / "tracking" / "workspace_3videos" / "boxes.jsonl",
        data_root / "tracking" / "metadata" / "boxes.jsonl",
        data_root / "tracking" / "demo" / "metadata" / "boxes.jsonl",
    ]
    for bf in boxes_files:
        if bf.is_file():
            try:
                with open(bf, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        tid = entry.get("track_id", "")
                        if tid and tid not in res:
                            res.setdefault(tid, []).append(entry)
            except Exception:
                pass
    _FRAME_METADATA_CACHE = res
    return _FRAME_METADATA_CACHE


def _get_sample_full_frame(
    data_root: Path,
    camera_id: str,
    video_id: str,
    track_id: str,
    sample_id: str,
    annotated: bool = True,
    timestamp: float | None = None,
    bbox: list[int] | None = None,
    *, run_id: str | None = None,
) -> Path | None:
    import cv2
    if run_id is not None and timestamp is None:
        return None
    cache_dir = data_root / "tracking" / "cache" / "full_frames"
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = "annotated" if annotated else "clean"
    # Version the cache so images generated before the privacy gate was applied
    # cannot be served as if they were already blurred.
    if run_id is not None:
        identity = json.dumps([camera_id, video_id, run_id, track_id, sample_id, timestamp, bbox])
        cache_key = hashlib.sha256(identity.encode()).hexdigest()
        cached_path = cache_dir / f"{cache_key}_{suffix}_privacy-v14.jpg"
    else:
        cached_path = cache_dir / f"{camera_id}_{video_id}_{track_id}_{sample_id}_{suffix}_privacy-v14.jpg"
    if cached_path.is_file() and cached_path.stat().st_size > 0:
        return cached_path

    norm_target = track_id.strip().replace(" ", "_").lower()
    vid = video_id

    # 1. Tra cứu timestamp & bbox từ attributes nếu chưa truyền
    if run_id is None and (timestamp is None or bbox is None):
        attr_files = [
            data_root / "attributes" / "street_attributes.auto.json",
            data_root / "attributes" / "demo_attributes.auto.json",
            data_root / "attributes" / "garage_attributes.auto.json",
        ]
        ws_attr = data_root / "attributes" / "workspace_attributes.auto.json"
        if ws_attr.is_file():
            attr_files.insert(0, ws_attr)
        cameras_dir = data_root / "attributes" / "cameras"
        if cameras_dir.is_dir():
            for p in sorted(cameras_dir.glob("*.json")):
                if p not in attr_files:
                    attr_files.append(p)
        attr_dir = data_root / "attributes"
        if attr_dir.is_dir():
            for p in sorted(attr_dir.glob("*.json")):
                if p not in attr_files and not p.name.endswith(".bak"):
                    attr_files.append(p)

        for af in attr_files:
            if af.is_file():
                try:
                    with open(af, encoding="utf-8") as f:
                        data = json.load(f)
                    tracks = data.get("tracks", data) if isinstance(data, dict) else data
                    for t in tracks:
                        raw_tid = t.get("track_id", "")
                        if raw_tid == track_id or raw_tid.strip().replace(" ", "_").lower() == norm_target:
                            vid = t.get("video_id") or t.get("video_name") or vid
                            for ev in t.get("evidence", []):
                                if ev.get("sample_id") == sample_id:
                                    if timestamp is None:
                                        timestamp = ev.get("time_ms", 0) / 1000.0
                                    if bbox is None:
                                        bbox = ev.get("bbox_xyxy")
                                    break
                            if timestamp is None and t.get("evidence"):
                                first_ev = t.get("evidence")[0]
                                timestamp = first_ev.get("time_ms", 0) / 1000.0
                                if bbox is None:
                                    bbox = first_ev.get("bbox_xyxy")
                            if timestamp is not None:
                                break
                    if timestamp is not None:
                        break
                except Exception:
                    pass

    # 2. Tra cứu từ boxes.jsonl nếu vẫn thiếu timestamp
    if timestamp is None:
        boxes_candidates = [
            data_root / "tracking" / "workspace_3videos" / "boxes.jsonl",
            data_root / "tracking" / "metadata" / "boxes.jsonl",
            data_root / "tracking" / "demo" / "metadata" / "boxes.jsonl",
        ]
        for bf in boxes_candidates:
            if bf.is_file():
                try:
                    with open(bf, encoding="utf-8") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            b_item = json.loads(line)
                            raw_tid = b_item.get("track_id", "")
                            if raw_tid == track_id or raw_tid.strip().replace(" ", "_").lower() == norm_target:
                                timestamp = b_item.get("timestamp", b_item.get("time_ms", 0) / 1000.0)
                                if bbox is None:
                                    bbox = b_item.get("bbox")
                                vid = b_item.get("video_id", vid)
                                break
                    if timestamp is not None:
                        break
                except Exception:
                    pass

    if timestamp is None:
        timestamp = 1.0

    video_path = _find_video_path(data_root, vid, camera_id)
    if not video_path:
        return None

    try:
        frame = None
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, int(timestamp * 1000)))
        ret, frame = cap.read()
        cap.release()

        if (not ret or frame is None) and shutil.which("ffmpeg"):
            tmp_frame = cache_dir / f"tmp_{cached_path.name}"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(max(0.0, timestamp)), "-i", str(video_path), "-vframes", "1", "-q:v", "2", str(tmp_frame)],
                capture_output=True,
                timeout=5,
            )
            if tmp_frame.is_file() and tmp_frame.stat().st_size > 0:
                frame = cv2.imread(str(tmp_frame))
                tmp_frame.unlink(missing_ok=True)

        if frame is None or frame.size == 0:
            return None

        # The source selected above may be an original legacy video. Blur the
        # complete frame before adding the target annotation or publishing it.
        from src.data.privacy_worker import blurred_image

        raw_path = cache_dir / f".raw_{cached_path.name}"
        try:
            if not cv2.imwrite(str(raw_path), frame):
                return None
            blurred_path = blurred_image(raw_path, data_root)
            blurred_frame = cv2.imread(str(blurred_path))
            if blurred_frame is None or blurred_frame.size == 0:
                return None
            frame = blurred_frame
        finally:
            raw_path.unlink(missing_ok=True)

        if annotated and bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = frame.shape[:2]
            x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
            y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 255), 3)
            label = "Mục tiêu"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, font, 0.6, 2)
            badge_y1 = max(0, y1 - th - 8)
            badge_y2 = y1
            cv2.rectangle(frame, (x1, badge_y1), (x1 + tw + 8, badge_y2), (0, 230, 255), -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 4), font, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

        cv2.imwrite(str(cached_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return cached_path
    except Exception:
        return None


def _resolve_image_candidate(data_root: Path, p_str: str | None) -> Path | None:
    if not p_str or not isinstance(p_str, str):
        return None
    p_clean = p_str.strip()
    candidates = [
        data_root / p_clean,
        data_root.parent / p_clean,
        Path(p_clean),
    ]
    if p_clean.startswith("data/"):
        candidates.append(data_root / p_clean[5:])
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _get_sample_person_crop(
    data_root: Path,
    camera_id: str,
    video_id: str,
    track_id: str,
    sample_id: str,
    timestamp: float | None = None,
    bbox: list[int] | None = None,
    *, run_id: str | None = None,
) -> Path | None:
    import cv2
    if run_id is not None:
        # Workspace evidence is authoritative. Never scan other sources/runs
        # for a matching track number when its exact stored crop is missing.
        if timestamp is None or not bbox or len(bbox) != 4:
            return None
        full_path = _get_sample_full_frame(
            data_root, camera_id, video_id, track_id, sample_id, False,
            timestamp, bbox, run_id=run_id,
        )
        if full_path is None:
            return None
        frame = cv2.imread(str(full_path))
        if frame is None or frame.size == 0:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        crop_path = full_path.with_name(full_path.stem + "_crop.jpg")
        return crop_path if cv2.imwrite(str(crop_path), frame[y1:y2, x1:x2]) else None
    norm_target = track_id.strip().replace(" ", "_").lower()
    sample_digits = re.findall(r"\d+", sample_id)
    target_sample_num = int(sample_digits[0]) if sample_digits else None

    # 1. Tra cứu trực tiếp từ metadata evidence hoặc crop_paths của track trong các file attributes
    attr_files = [
        data_root / "attributes" / "street_attributes.auto.json",
        data_root / "attributes" / "demo_attributes.auto.json",
        data_root / "attributes" / "garage_attributes.auto.json",
    ]
    ws_attr = data_root / "attributes" / "workspace_attributes.auto.json"
    if ws_attr.is_file():
        attr_files.insert(0, ws_attr)
    cameras_dir = data_root / "attributes" / "cameras"
    if cameras_dir.is_dir():
        for p in sorted(cameras_dir.glob("*.json")):
            if p not in attr_files:
                attr_files.append(p)
    attr_dir = data_root / "attributes"
    if attr_dir.is_dir():
        for p in sorted(attr_dir.glob("*.json")):
            if p not in attr_files and not p.name.endswith(".bak"):
                attr_files.append(p)

    for af in attr_files:
        if af.is_file():
            try:
                with open(af, encoding="utf-8") as f:
                    data = json.load(f)
                tracks = data.get("tracks", data) if isinstance(data, dict) else data
                for t in tracks:
                    raw_tid = t.get("track_id", "")
                    if raw_tid == track_id or raw_tid.strip().replace(" ", "_").lower() == norm_target:
                        ev_list = t.get("evidence", [])
                        for ev in ev_list:
                            ev_sid = ev.get("sample_id", "")
                            ev_digits = re.findall(r"\d+", ev_sid)
                            ev_snum = int(ev_digits[0]) if ev_digits else None

                            sid_matched = (ev_sid == sample_id) or (target_sample_num is not None and target_sample_num == ev_snum)
                            if sid_matched:
                                cand = _resolve_image_candidate(data_root, ev.get("image_path"))
                                if cand:
                                    return cand
                                if timestamp is None:
                                    timestamp = ev.get("time_ms", 0) / 1000.0
                                if bbox is None:
                                    bbox = ev.get("bbox_xyxy")

                        if ev_list and timestamp is None:
                            first_ev = ev_list[0]
                            first_cand = _resolve_image_candidate(data_root, first_ev.get("image_path"))
                            if first_cand:
                                return first_cand
                            timestamp = first_ev.get("time_ms", 0) / 1000.0
                            if bbox is None:
                                bbox = first_ev.get("bbox_xyxy")

                        crop_paths = t.get("crop_paths", [])
                        if crop_paths:
                            idx = (target_sample_num - 1) if (target_sample_num is not None and target_sample_num > 0) else 0
                            cp = crop_paths[idx % len(crop_paths)]
                            cand = _resolve_image_candidate(data_root, cp)
                            if cand:
                                return cand
                            for cp in crop_paths:
                                cand = _resolve_image_candidate(data_root, cp)
                                if cand:
                                    return cand
            except Exception:
                pass

    # 2. Tra cứu trực tiếp từ crop_path trong boxes.jsonl
    boxes_path = data_root / "tracking" / "metadata" / "boxes.jsonl"
    if boxes_path.is_file():
        try:
            with open(boxes_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    raw_tid = item.get("track_id", "")
                    if raw_tid == track_id or raw_tid.strip().replace(" ", "_").lower() == norm_target:
                        cand = _resolve_image_candidate(data_root, item.get("crop_path"))
                        if cand:
                            return cand
        except Exception:
            pass

    # 3. Quét các thư mục lưu trữ crop
    search_dirs = []
    clean_digits = "".join(filter(str.isdigit, track_id))
    track_patterns = [track_id, norm_target]
    if clean_digits:
        track_patterns.append(f"track_{int(clean_digits):04d}")
        track_patterns.append(f"track_{clean_digits}")

    ws_dir = data_root / "tracking" / "workspace_3videos"
    if ws_dir.is_dir():
        for cam_dir in ws_dir.iterdir():
            if cam_dir.is_dir():
                for pat in track_patterns:
                    target_sub = cam_dir / pat
                    if target_sub.is_dir() and target_sub not in search_dirs:
                        search_dirs.append(target_sub)

    t_tail = ""
    if "_track_" in norm_target:
        parts = norm_target.split("_track_")
        c_part = parts[0].strip()
        t_tail = parts[1].strip()
        t_sub = f"track_{int(t_tail):04d}" if t_tail.isdigit() else f"track_{t_tail}"

        if ws_dir.is_dir():
            for cam_folder in ws_dir.iterdir():
                if cam_folder.is_dir():
                    cf_name = cam_folder.name.lower()
                    if cf_name == c_part or cf_name == camera_id.lower() or not c_part:
                        for trk_folder in cam_folder.iterdir():
                            if trk_folder.is_dir():
                                tf_name = trk_folder.name.lower()
                                if tf_name == t_sub.lower() or (t_tail and tf_name == f"track_{int(t_tail)}"):
                                    if trk_folder not in search_dirs:
                                        search_dirs.append(trk_folder)

    for base_parent in [data_root / "tracking" / "frames", data_root / "tracking" / "demo" / "frames"]:
        if base_parent.is_dir():
            for folder in base_parent.iterdir():
                if folder.is_dir():
                    fname = folder.name.lower()
                    if norm_target in fname or (t_tail and f"track_{int(t_tail):06d}" in fname):
                        if folder not in search_dirs:
                            search_dirs.append(folder)

    search_dirs.extend([
        data_root / "tracking" / "workspace_3videos" / track_id,
        data_root / "tracking" / "frames" / track_id,
        data_root / "tracking" / "tracks" / track_id,
        data_root / "tracking" / "demo" / "frames" / track_id,
        data_root / "tracking" / "demo" / "tracks" / track_id,
    ])

    for sdir in search_dirs:
        if sdir.is_dir():
            exact_sample = sdir / f"{sample_id}.jpg"
            if exact_sample.is_file():
                return exact_sample
            if target_sample_num is not None:
                pad_sample = sdir / f"sample_{target_sample_num:03d}.jpg"
                if pad_sample.is_file():
                    return pad_sample
            files = sorted(sdir.glob("*.jpg"))
            if files:
                idx = (target_sample_num - 1) if (target_sample_num is not None and target_sample_num > 0) else 0
                return files[idx % len(files)]

    # 3. Trích xuất (crop) động trực tiếp từ video nguồn
    video_path = _find_video_path(data_root, video_id, camera_id)
    if video_path and video_path.is_file():
        cache_dir = data_root / "tracking" / "cache" / "person_crops"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_path = cache_dir / f"{camera_id}_{video_id}_{track_id}_{sample_id}.jpg"
        if cached_path.is_file() and cached_path.stat().st_size > 0:
            return cached_path

        if timestamp is None:
            for bf in [
                data_root / "tracking" / "workspace_3videos" / "boxes.jsonl",
                data_root / "tracking" / "metadata" / "boxes.jsonl",
                data_root / "tracking" / "demo" / "metadata" / "boxes.jsonl",
            ]:
                if bf.is_file():
                    try:
                        with open(bf, encoding="utf-8") as f:
                            for line in f:
                                if not line.strip():
                                    continue
                                b_item = json.loads(line)
                                if b_item.get("track_id") == track_id or b_item.get("track_id", "").strip().replace(" ", "_").lower() == norm_target:
                                    timestamp = b_item.get("timestamp", b_item.get("time_ms", 0) / 1000.0)
                                    if bbox is None:
                                        bbox = b_item.get("bbox")
                                    break
                    except Exception:
                        pass
                if timestamp is not None:
                    break

        if timestamp is None:
            timestamp = 1.0

        try:
            frame = None
            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, int(timestamp * 1000)))
            ret, frame = cap.read()
            cap.release()

            if (not ret or frame is None) and shutil.which("ffmpeg"):
                tmp_frame = cache_dir / f"tmp_f_{cached_path.name}"
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", str(max(0.0, timestamp)), "-i", str(video_path), "-vframes", "1", "-q:v", "2", str(tmp_frame)],
                    capture_output=True,
                    timeout=5,
                )
                if tmp_frame.is_file() and tmp_frame.stat().st_size > 0:
                    frame = cv2.imread(str(tmp_frame))
                    tmp_frame.unlink(missing_ok=True)

            if frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                if bbox and len(bbox) == 4:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
                    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
                else:
                    x1, y1, x2, y2 = int(w * 0.25), int(h * 0.1), int(w * 0.75), int(h * 0.9)
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    cv2.imwrite(str(cached_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    return cached_path
        except Exception:
            pass

    return None


def _find_fallback_crop_file(data_root: Path, track_id: str) -> Path | None:
    """Tìm nhanh file crop dự phòng trong các thư mục tracking đã biết mà KHÔNG dùng glob recursive (**) gây nghẽn event loop."""
    clean_digits = "".join(filter(str.isdigit, track_id))
    candidates = {track_id}
    if clean_digits:
        candidates.add(f"track_{int(clean_digits):04d}")
        candidates.add(f"track_{clean_digits}")

    # 1. Kiểm tra trực tiếp các thư mục cố định
    base_dirs = [
        data_root / "tracking" / "frames",
        data_root / "tracking" / "demo" / "frames",
        data_root / "tracking" / "tracks",
    ]
    for bdir in base_dirs:
        for cname in candidates:
            tdir = bdir / cname
            if tdir.is_dir():
                for f in tdir.iterdir():
                    if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg") and f.stat().st_size > 0:
                        return f

    # 2. Kiểm tra thư mục camera trong workspace_3videos
    w3_dir = data_root / "tracking" / "workspace_3videos"
    if w3_dir.is_dir():
        for cam_dir in w3_dir.iterdir():
            if cam_dir.is_dir():
                for cname in candidates:
                    tdir = cam_dir / cname
                    if tdir.is_dir():
                        for f in tdir.iterdir():
                            if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg") and f.stat().st_size > 0:
                                return f

    # 3. Kiểm tra các run trong tracking_v3/workspace (asset-*/run_*/frames/...)
    v3_ws = data_root / "tracking_v3" / "workspace"
    if v3_ws.is_dir():
        for asset_dir in v3_ws.iterdir():
            if asset_dir.is_dir():
                for run_dir in asset_dir.iterdir():
                    if run_dir.is_dir():
                        fdir = run_dir / "frames"
                        if fdir.is_dir():
                            for cname in candidates:
                                tdir = fdir / cname
                                if tdir.is_dir():
                                    for f in tdir.iterdir():
                                        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg") and f.stat().st_size > 0:
                                            return f
    return None


@router.api_route(
    "/cameras/{camera_id}/videos/{video_id}/runs/{run_id}/tracks/{track_id}/samples/{sample_id}/media",
    methods=["GET", "HEAD"],
)
async def sample_media(camera_id: str, video_id: str, run_id: str, track_id: str, sample_id: str, request: Request,
                       user: dict = Depends(require_user)):
    snapshot, data_root, _ = _current_snapshot(request)
    key = RecordKey(camera_id=camera_id, video_id=video_id, run_id=run_id, track_id=track_id)
    kind = request.query_params.get("kind", "").lower()

    # Nhan timestamp va bbox tu query param neu duoc truyen
    t_ms_param = request.query_params.get("t_ms")
    bbox_param = request.query_params.get("bbox")
    req_timestamp = float(t_ms_param) / 1000.0 if t_ms_param else None
    req_bbox = None
    if bbox_param:
        try:
            req_bbox = [int(float(v)) for v in bbox_param.split(",")]
        except Exception:
            req_bbox = None

    if re.fullmatch(r"asset-[0-9a-f]{32}", video_id):
        from src.services.search.workspace_live_snapshot import with_uploaded_records
        from src.services.search.workspace_repository import WorkspaceRepository, WorkspaceStateError

        try:
            library = await asyncio.to_thread(WorkspaceRepository(data_root).load, snapshot)
        except WorkspaceStateError as exc:
            raise HTTPException(status_code=503, detail="workspace_state_invalid") from exc
        if user["role"] == "staff" and not any(video_id in camera.asset_ids for camera in library.cameras):
            raise HTTPException(status_code=404, detail="media_not_found")
        try:
            snapshot = await asyncio.to_thread(with_uploaded_records, snapshot, library, data_root)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="workspace_records_unavailable") from exc

    if snapshot is None or key not in snapshot.records:
        alt_key = RecordKey(camera_id=f"cam_{video_id}", video_id=video_id, run_id=run_id, track_id=track_id)
        if snapshot is not None and alt_key in snapshot.records:
            key = alt_key
        else:
            raise HTTPException(status_code=404, detail="media_not_found")
    record = snapshot.records[key]
    evidence = next((item for item in record.evidence if item.sample_id == sample_id), None)
    if evidence is None:
        raise HTTPException(status_code=404, detail="media_not_found")
    if req_timestamp is None:
        req_timestamp = evidence.time_ms / 1000.0
    if req_bbox is None:
        req_bbox = [int(round(value)) for value in evidence.bbox_xyxy]

    # Priority 1: serve the exact evidence declared by the indexed snapshot.
    if kind != "full":
        try:
            path = resolve_sample_media(key, sample_id, snapshot, data_root)
        except UnknownMediaReference as exc:
            raise HTTPException(status_code=404, detail="media_not_found") from exc
        except UnavailableMedia as exc:
            raise HTTPException(status_code=409, detail="media_unavailable") from exc
        try:
            path = await _privacy_image_path(path, data_root)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            raise HTTPException(status_code=503, detail="privacy_image_unavailable") from exc
        if path.is_file():
            return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})

    # Priority 2: If explicitly asking for full wide camera frame (?kind=full)
    if kind == "full":
        annotated_param = request.query_params.get("annotated", "true").lower()
        annotated = annotated_param not in ("false", "0", "no")
        full_frame_path = _get_sample_full_frame(
            data_root=data_root,
            camera_id=camera_id,
            video_id=video_id,
            track_id=track_id,
            sample_id=sample_id,
            annotated=annotated,
            timestamp=req_timestamp,
            bbox=req_bbox,
        )
        if full_frame_path is not None and full_frame_path.is_file():
            return FileResponse(full_frame_path, media_type="image/jpeg", headers={"Cache-Control": "no-cache, must-revalidate"})

    # Priority 3 (Default): Person crop (ảnh cắt đối tượng)
    crop_path = _get_sample_person_crop(
        data_root=data_root,
        camera_id=camera_id,
        video_id=video_id,
        track_id=track_id,
        sample_id=sample_id,
        timestamp=req_timestamp,
        bbox=req_bbox,
    )
    if crop_path is not None and crop_path.is_file():
        try:
            crop_path = await _privacy_image_path(crop_path, data_root)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            raise HTTPException(status_code=503, detail="privacy_image_unavailable") from exc
        return FileResponse(crop_path, media_type="image/jpeg", headers={"Cache-Control": "no-cache, must-revalidate"})

    # Priority 4: Fallback targeted lookup running off the event loop without blocking
    fallback_file = await asyncio.to_thread(_find_fallback_crop_file, data_root, track_id)
    if fallback_file is not None and fallback_file.is_file():
        try:
            fallback_file = await _privacy_image_path(fallback_file, data_root)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            raise HTTPException(status_code=503, detail="privacy_image_unavailable") from exc
        return FileResponse(fallback_file, media_type="image/jpeg", headers={"Cache-Control": "no-cache, must-revalidate"})

    raise HTTPException(status_code=404, detail="media_not_found")
