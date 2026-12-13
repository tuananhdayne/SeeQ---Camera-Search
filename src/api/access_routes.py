"""Account sessions and human-reviewed access requests."""

import logging
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from src.config import get_settings
from src.data.privacy_paths import ready_video
from src.services.access_control import COOKIE_NAME, SESSION_SECONDS, get_store, require_admin, require_user
from src.services.search.workspace_repository import WorkspaceNotFound, WorkspaceRepository, WorkspaceStateError

router = APIRouter(tags=["access"])
logger = logging.getLogger(__name__)
_LOGIN_SLOTS = BoundedSemaphore(2)
_MAX_CLIP_BYTES = 512 * 1024 * 1024


class StaffCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=254)
    name: str = Field(min_length=2, max_length=60)
    password: str = Field(min_length=12, max_length=128)
    phone: str = Field(default="", max_length=32)
    hometown: str = Field(default="", max_length=120)
    birth_date: str = Field(default="", max_length=10)


class StaffUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str | None = Field(default=None, min_length=3, max_length=254)
    name: str | None = Field(default=None, min_length=2, max_length=60)
    password: str | None = Field(default=None, min_length=12, max_length=128)
    is_active: bool | None = None
    phone: str | None = Field(default=None, max_length=32)
    hometown: str | None = Field(default=None, max_length=120)
    birth_date: str | None = Field(default=None, max_length=10)


class LoginBody(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)
    role: Literal["staff", "admin"]


class AccessRequestBody(BaseModel):
    camera_id: str = Field(min_length=1, max_length=100)
    asset_id: str = Field(min_length=1, max_length=100)
    start_ms: int = Field(ge=0, le=2**53 - 1, strict=True)
    end_ms: int = Field(gt=0, le=2**53 - 1, strict=True)
    reason: str = Field(min_length=15, max_length=2000)
    case_reference: str = Field(default="", max_length=100)


class DecisionBody(BaseModel):
    decision: Literal["approved", "rejected"]
    reason: str = Field(min_length=3, max_length=1000)
    hours: int = Field(default=24, ge=1, le=168)


class RevokeBody(BaseModel):
    reason: str = Field(min_length=3, max_length=1000)


@router.get("/admin/staff")
def list_staff(request: Request, response: Response, admin: dict = Depends(require_admin)):
    del admin
    response.headers["Cache-Control"] = "no-store"
    return get_store(request).list_staff()


@router.post("/admin/staff", status_code=201)
def create_staff(body: StaffCreateBody, request: Request, response: Response, admin: dict = Depends(require_admin)):
    del admin
    response.headers["Cache-Control"] = "no-store"
    try:
        return get_store(request).create_user(
            body.email, body.name, body.password, role="staff",
            phone=body.phone, hometown=body.hometown, birth_date=body.birth_date,
        )
    except ValueError as exc:
        raise HTTPException(422, detail="invalid_account") from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, detail="email_unavailable") from exc


@router.patch("/admin/staff/{user_id}")
def update_staff(user_id: str, body: StaffUpdateBody, request: Request, response: Response, admin: dict = Depends(require_admin)):
    del admin
    response.headers["Cache-Control"] = "no-store"
    changes = body.model_dump(exclude_unset=True)
    if not changes or all(value is None for value in changes.values()):
        raise HTTPException(422, detail="empty_account_update")
    try:
        item = get_store(request).update_staff(user_id, **changes)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, detail="email_unavailable") from exc
    if item is None:
        raise HTTPException(404, detail="staff_not_found")
    return item


@router.delete("/admin/staff/{user_id}")
def deactivate_staff(user_id: str, request: Request, response: Response, admin: dict = Depends(require_admin)):
    del admin
    response.headers["Cache-Control"] = "no-store"
    item = get_store(request).update_staff(user_id, is_active=False)
    if item is None:
        raise HTTPException(404, detail="staff_not_found")
    return item


@router.post("/auth/login")
def login(body: LoginBody, request: Request, response: Response):
    store = get_store(request)
    if not _LOGIN_SLOTS.acquire(blocking=False):
        raise HTTPException(429, detail="login_rate_limited", headers={"Retry-After": "5"})
    try:
        if not store.allow_login_attempt(body.email, request.client.host if request.client else "unknown"):
            raise HTTPException(429, detail="login_rate_limited", headers={"Retry-After": "300"})
        user, token, csrf = store.login(body.email, body.password, body.role)
    except ValueError as exc:
        raise HTTPException(401, detail="invalid_credentials") from exc
    finally:
        _LOGIN_SLOTS.release()
    response.set_cookie(
        COOKIE_NAME, token, max_age=SESSION_SECONDS, httponly=True,
        secure=(get_settings().app_env == "production" or request.url.scheme == "https"),
        samesite="lax", path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"user": user, "csrf_token": csrf}


@router.get("/auth/me")
def me(request: Request, response: Response, user: dict = Depends(require_user)):
    session = get_store(request).session(request.cookies.get(COOKIE_NAME))
    if session is None:
        raise HTTPException(401, detail="authentication_required")
    response.headers["Cache-Control"] = "no-store"
    return {"user": user, "csrf_token": session[1]}


@router.post("/auth/logout")
def logout(request: Request, response: Response, user: dict = Depends(require_user)):
    del user
    get_store(request).logout(request.cookies.get(COOKIE_NAME))
    response.delete_cookie(COOKIE_NAME, path="/")
    response.headers["Cache-Control"] = "no-store"
    return {"ok": True}


@router.get("/access-requests")
def list_requests(request: Request, response: Response, user: dict = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    return get_store(request).list_requests(user)


@router.post("/access-requests", status_code=201)
def create_request(body: AccessRequestBody, request: Request, response: Response, user: dict = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    if body.end_ms <= body.start_ms or len(body.reason.strip()) < 15:
        raise HTTPException(422, detail="invalid_access_scope")
    if body.end_ms - body.start_ms > 10 * 60 * 1000:
        raise HTTPException(422, detail="access_scope_too_long")
    repository = WorkspaceRepository(get_store(request).path.parent)
    try:
        library = repository.load()
    except WorkspaceStateError as exc:
        raise HTTPException(503, detail="workspace_state_invalid") from exc
    asset = next((item for item in library.assets if item.asset_id == body.asset_id), None)
    if asset is None:
        # Older search clients send source video IDs rather than workspace asset IDs.
        candidates = [item for item in library.assets
                      if item.source_camera_id == body.camera_id and item.source_video_id == body.asset_id
                      and (user["role"] == "admin" or any(item.asset_id in c.asset_ids for c in library.cameras))]
        if len(candidates) > 1:
            raise HTTPException(422, detail="ambiguous_access_scope")
        asset = candidates[0] if candidates else None
    if asset is None:
        raise HTTPException(404, detail="media_not_found")
    camera_match = (
        asset.source_camera_id == body.camera_id
        or any(c.camera_id == body.camera_id and asset.asset_id in c.asset_ids for c in library.cameras)
    )
    if not camera_match:
        raise HTTPException(404, detail="media_not_found")
    if user["role"] == "staff" and not any(asset.asset_id in camera.asset_ids for camera in library.cameras):
        raise HTTPException(404, detail="media_not_found")
    if asset.duration_ms is not None and body.end_ms > asset.duration_ms:
        raise HTTPException(422, detail="invalid_access_scope")
    return get_store(request).create_request(
        user["id"], body.camera_id, asset.asset_id, body.start_ms, body.end_ms,
        body.reason.strip(), body.case_reference.strip(),
    )


@router.get("/access-requests/{request_id}")
def request_detail(request_id: str, request: Request, response: Response, user: dict = Depends(require_user)):
    item = get_store(request).get_request(request_id, user)
    if item is None:
        raise HTTPException(404, detail="request_not_found")
    response.headers["Cache-Control"] = "no-store"
    return item


@router.get("/access-requests/{request_id}/history")
def request_history(request_id: str, request: Request, response: Response, admin: dict = Depends(require_admin)):
    store = get_store(request)
    if store.get_request(request_id, admin) is None:
        raise HTTPException(404, detail="request_not_found")
    response.headers["Cache-Control"] = "no-store"
    return store.request_history(request_id)


@router.post("/access-requests/{request_id}/decision")
def decide_request(request_id: str, body: DecisionBody, request: Request, admin: dict = Depends(require_admin)):
    if len(body.reason.strip()) < 3:
        raise HTTPException(422, detail="decision_reason_required")
    item = get_store(request).decide(request_id, admin["id"], body.decision, body.reason.strip(), body.hours)
    if item is None:
        raise HTTPException(409, detail="request_not_pending")
    return item


@router.post("/access-requests/{request_id}/revoke")
def revoke_request(request_id: str, body: RevokeBody, request: Request, admin: dict = Depends(require_admin)):
    if len(body.reason.strip()) < 3:
        raise HTTPException(422, detail="decision_reason_required")
    item = get_store(request).revoke(request_id, admin["id"], body.reason.strip())
    if item is None:
        raise HTTPException(409, detail="request_not_approved")
    return item


@router.get("/access-requests/{request_id}/media")
def granted_media(request_id: str, request: Request, user: dict = Depends(require_user)):
    """Return only the approved interval, with a new authorization check on every request."""
    store = get_store(request)
    item = store.get_request(request_id, user)
    if item is None or item["status"] != "approved":
        raise HTTPException(404, detail="media_not_found")
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise HTTPException(503, detail="ffmpeg_unavailable")
    repository = WorkspaceRepository(store.path.parent)
    try:
        library = repository.load()
        asset = next((asset for asset in library.assets if asset.asset_id == item["asset_id"]), None)
        if asset is None:
            raise HTTPException(404, detail="media_not_found")
        camera_match = (
            asset.source_camera_id == item["camera_id"]
            or any(c.camera_id == item["camera_id"] and item["asset_id"] in c.asset_ids for c in library.cameras)
        )
        if not camera_match:
            raise HTTPException(404, detail="media_not_found")
        # Return original unblurred source video for approved requests, fallback to blurred if needed
        try:
            source = repository.media_path(item["asset_id"])
        except Exception:
            source = ready_video(repository.media_path(item["asset_id"]), repository.data_root)
    except (WorkspaceNotFound, WorkspaceStateError) as exc:
        raise HTTPException(404, detail="media_not_found") from exc
    except OSError as exc:
        raise HTTPException(409, detail="privacy_video_not_ready") from exc
    job_id, unavailable = store.reserve_clip(user["id"])
    if job_id is None:
        retry_after = "15" if unavailable == "clip_worker_busy" else "300"
        raise HTTPException(429, detail=unavailable, headers={"Retry-After": retry_after})
    output = None
    published = False
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", prefix="camsearch-grant-", dir=store.path.parent, delete=False) as handle:
            output = Path(handle.name)
        result = subprocess.run([
            executable, "-nostdin", "-v", "error", "-y", "-threads", "1", "-protocol_whitelist", "file",
            "-ss", f"{item['start_ms'] / 1000:.3f}",
            "-i", str(source), "-t", f"{(item['end_ms'] - item['start_ms']) / 1000:.3f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-c:a", "aac", "-movflags", "+faststart",
            "-fs", str(_MAX_CLIP_BYTES),
            "-f", "mp4", str(output),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300, check=False)
        if result.returncode != 0 or not 0 < output.stat().st_size < _MAX_CLIP_BYTES:
            raise RuntimeError("clip_encode_failed")
        # A concurrent revocation must invalidate this access before the response starts.
        latest = store.get_request(request_id, user)
        if latest is None or latest["status"] != "approved":
            raise HTTPException(404, detail="media_not_found")
        store.record_media_access(request_id, user["id"])
        clip_response = FileResponse(output, media_type="video/mp4", headers={"Cache-Control": "private, no-store"},
                                     background=BackgroundTask(output.unlink, missing_ok=True))
        published = True
        return clip_response
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(503, detail="clip_unavailable") from exc
    finally:
        try:
            if output is not None and not published:
                output.unlink(missing_ok=True)
        finally:
            try:
                store.finish_clip(job_id)
            except sqlite3.Error:
                logger.exception("Could not release clip worker reservation %s", job_id)
