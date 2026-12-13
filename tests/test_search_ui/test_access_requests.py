from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.api.access_routes import router
from src.models.workspace import WorkspaceAsset, WorkspaceCamera, WorkspaceLibrary
from src.services.access_control import COOKIE_NAME, AccessStore
from src.services.search.workspace_repository import WorkspaceRepository


@pytest.fixture
def access_data(tmp_path):
    store = AccessStore(tmp_path)
    users = {
        role: store.create_user(f"{role}@test.local", role.title(), "strong-test-password", "admin" if role == "admin" else "staff")
        for role in ("admin", "staff", "other")
    }
    assets = [WorkspaceAsset(
        asset_id=f"asset-{name}", title=name, original_path=f"{name}.mp4", playback_path=f"{name}.mp4",
        width=640, height=480, duration_ms=duration, source_camera_id="source-camera",
        source_video_id=f"video-{name}", processing_status="indexed_mock",
    ) for name, duration in (("short", 850), ("long", 900000), ("hidden", 900000))]
    for asset in assets:
        (tmp_path / asset.playback_path).write_bytes(b"synthetic-source")
    repository = WorkspaceRepository(tmp_path)
    repository._write_atomic(WorkspaceLibrary(
        schema_version="1.0", version=1, assets=assets,
        cameras=[WorkspaceCamera(camera_id="playlist-camera", name="Playlist", asset_ids=["asset-short", "asset-long"]),
                 WorkspaceCamera(camera_id="empty-camera", name="Empty", asset_ids=[])],
    ))
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.state.search_data_root = tmp_path
    app.state.access_store = store
    return SimpleNamespace(app=app, store=store, users=users, repository=repository)


@pytest_asyncio.fixture
async def access_clients(access_data):
    clients = {}
    for name, user in access_data.users.items():
        _, token, csrf = access_data.store.login(user["email"], "strong-test-password", user["role"])
        clients[name] = AsyncClient(transport=ASGITransport(app=access_data.app), base_url="http://test",
                                    cookies={COOKIE_NAME: token}, headers={"X-CSRF-Token": csrf})
    try:
        yield clients
    finally:
        for client in clients.values():
            await client.aclose()


def payload(**changes):
    return {"camera_id": "playlist-camera", "asset_id": "asset-short", "start_ms": 156, "end_ms": 850,
            "reason": "Verify the incident in this video", "case_reference": "CASE-1", **changes}


@pytest.mark.asyncio
async def test_staff_submission_admin_review_and_revocation(access_data, access_clients, monkeypatch):
    staff, admin, other = (access_clients[name] for name in ("staff", "admin", "other"))
    created = await staff.post("/api/v1/access-requests", json=payload())
    assert created.status_code == 201
    assert created.headers["cache-control"] == "no-store"
    item = created.json()
    request_id = item["id"]
    assert item["status"] == "pending"
    listed = (await admin.get("/api/v1/access-requests")).json()
    assert listed[0]["id"] == request_id
    assert listed[0]["requester_email"] == "staff@test.local"
    assert (await other.get("/api/v1/access-requests")).json() == []
    assert (await other.get(f"/api/v1/access-requests/{request_id}")).status_code == 404
    assert (await staff.get(f"/api/v1/access-requests/{request_id}/media")).status_code == 404
    decision = {"decision": "approved", "reason": "Verified incident", "hours": 1}
    assert (await staff.post(f"/api/v1/access-requests/{request_id}/decision", json=decision)).status_code == 403
    approved = await admin.post(f"/api/v1/access-requests/{request_id}/decision", json=decision)
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert (await admin.post(f"/api/v1/access-requests/{request_id}/decision", json=decision)).status_code == 409

    commands = []

    def encode(command, **_kwargs):
        commands.append(command)
        Path(command[-1]).write_bytes(b"approved-clip")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.api.access_routes.shutil.which", lambda _name: "ffmpeg")
    monkeypatch.setattr("src.api.access_routes.subprocess.run", encode)
    media = await staff.get(f"/api/v1/access-requests/{request_id}/media")
    assert media.status_code == 200 and media.content == b"approved-clip"
    assert media.headers["cache-control"] == "private, no-store"
    assert commands[0][commands[0].index("-ss") + 1] == "0.156"
    assert commands[0][commands[0].index("-t") + 1] == "0.694"
    assert not Path(commands[0][-1]).exists()
    assert (await other.get(f"/api/v1/access-requests/{request_id}/media")).status_code == 404
    revoked = await admin.post(f"/api/v1/access-requests/{request_id}/revoke", json={"reason": "Review completed"})
    assert revoked.status_code == 200 and revoked.json()["status"] == "revoked"
    assert (await staff.get(f"/api/v1/access-requests/{request_id}/media")).status_code == 404
    history = (await admin.get(f"/api/v1/access-requests/{request_id}/history")).json()
    assert [event["action"] for event in history] == ["approved", "revoked"]


@pytest.mark.asyncio
async def test_source_id_compatibility_and_retry_return_canonical_pending_request(access_clients):
    staff = access_clients["staff"]
    body = payload(camera_id="source-camera", asset_id="video-short")
    first = await staff.post("/api/v1/access-requests", json=body)
    assert first.status_code == 201 and first.json()["asset_id"] == "asset-short"
    repeated = await staff.post("/api/v1/access-requests", json=body)
    assert repeated.status_code == 201 and repeated.json()["id"] == first.json()["id"]
    assert len((await access_clients["admin"].get("/api/v1/access-requests")).json()) == 1


@pytest.mark.asyncio
async def test_invalid_scope_is_rejected_without_creating_requests(access_clients):
    staff = access_clients["staff"]
    invalid = [
        ({"end_ms": 851}, 422), ({"start_ms": 850}, 422), ({"start_ms": -1}, 422),
        ({"start_ms": 0.5}, 422), ({"start_ms": True}, 422), ({"end_ms": 2**63}, 422),
        ({"asset_id": "asset-long", "end_ms": 600157}, 422), ({"reason": " " * 20}, 422),
        ({"camera_id": "empty-camera"}, 404), ({"asset_id": "missing"}, 404),
        ({"camera_id": "source-camera", "asset_id": "asset-hidden"}, 404),
        ({"camera_id": "source-camera", "asset_id": "video-hidden"}, 404),
    ]
    for changes, status in invalid:
        response = await staff.post("/api/v1/access-requests", json=payload(**changes))
        assert response.status_code == status, (changes, response.text)
    assert (await staff.get("/api/v1/access-requests")).json() == []
    assert (await staff.post("/api/v1/access-requests", json=payload(asset_id="asset-long", start_ms=0, end_ms=600000))).status_code == 201


@pytest.mark.asyncio
async def test_submission_requires_session_and_csrf(access_data, access_clients):
    async with AsyncClient(transport=ASGITransport(app=access_data.app), base_url="http://test") as anonymous:
        assert (await anonymous.post("/api/v1/access-requests", json=payload())).status_code == 401
    assert (await access_clients["staff"].post("/api/v1/access-requests", json=payload(), headers={"X-CSRF-Token": "wrong"})).status_code == 403


@pytest.mark.asyncio
async def test_ambiguous_source_and_removed_playlist_assets_fail_closed(access_data, access_clients):
    library = access_data.repository.load()
    duplicate = library.assets[0].model_copy(update={"asset_id": "asset-duplicate"})
    camera = library.cameras[0].model_copy(update={"asset_ids": ["asset-short", "asset-duplicate", "asset-long"]})
    access_data.repository._write_atomic(library.model_copy(update={
        "assets": [*library.assets, duplicate], "cameras": [camera, library.cameras[1]],
    }))
    staff = access_clients["staff"]
    ambiguous = await staff.post("/api/v1/access-requests", json=payload(camera_id="source-camera", asset_id="video-short"))
    assert ambiguous.status_code == 422 and ambiguous.json()["detail"] == "ambiguous_access_scope"
    exact = await staff.post("/api/v1/access-requests", json=payload())
    assert exact.status_code == 201 and exact.json()["asset_id"] == "asset-short"
    access_data.repository._write_atomic(library.model_copy(update={
        "cameras": [camera.model_copy(update={"asset_ids": []}), library.cameras[1]],
    }))
    assert (await staff.post("/api/v1/access-requests", json=payload())).status_code == 404


@pytest.mark.asyncio
async def test_expired_grant_and_revocation_during_encoding_deny_media(access_data, access_clients, monkeypatch):
    staff, admin = access_clients["staff"], access_clients["admin"]
    created = (await staff.post("/api/v1/access-requests", json=payload())).json()
    request_id = created["id"]
    decision = {"decision": "approved", "reason": "Verified incident", "hours": 1}
    assert (await admin.post(f"/api/v1/access-requests/{request_id}/decision", json=decision)).status_code == 200
    with access_data.store._db() as db:
        db.execute("UPDATE access_requests SET expires_at=0 WHERE id=?", (request_id,))
    assert (await staff.get(f"/api/v1/access-requests/{request_id}")).json()["status"] == "expired"
    assert (await staff.get(f"/api/v1/access-requests/{request_id}/media")).status_code == 404
    with access_data.store._db() as db:
        db.execute("UPDATE access_requests SET expires_at=9999999999 WHERE id=?", (request_id,))
    outputs = []

    def revoke_while_encoding(command, **_kwargs):
        output = Path(command[-1])
        output.write_bytes(b"approved-clip")
        outputs.append(output)
        access_data.store.revoke(request_id, access_data.users["admin"]["id"], "Revoked during encoding")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.api.access_routes.shutil.which", lambda _name: "ffmpeg")
    monkeypatch.setattr("src.api.access_routes.subprocess.run", revoke_while_encoding)
    assert (await staff.get(f"/api/v1/access-requests/{request_id}/media")).status_code == 404
    assert outputs and not outputs[0].exists()
    with access_data.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM media_access_log").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM clip_jobs WHERE active=1").fetchone()[0] == 0


def test_concurrent_retries_create_one_pending_request(access_data):
    store, user_id = access_data.store, access_data.users["staff"]["id"]

    def submit(_index):
        return store.create_request(user_id, "playlist-camera", "asset-short", 156, 850, "Verify incident", "CASE-1")["id"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        ids = list(executor.map(submit, range(16)))
    assert len(set(ids)) == 1
    assert len(store.list_requests(access_data.users["admin"])) == 1
    assert store.create_request(user_id, "playlist-camera", "asset-short", 0, 850, "Verify incident", "CASE-1")["id"] != ids[0]
    assert store.create_request(access_data.users["other"]["id"], "playlist-camera", "asset-short", 156, 850, "Verify incident", "CASE-1")["id"] != ids[0]


def test_pending_requests_are_never_hidden_by_history_limits(access_data):
    store, user = access_data.store, access_data.users["staff"]
    pending = store.create_request(user["id"], "playlist-camera", "asset-short", 156, 850, "Verify incident", "CASE-1")
    with store._db() as db:
        db.executemany("""INSERT INTO access_requests
            (id,requester_id,camera_id,asset_id,start_ms,end_ms,reason,case_reference,status,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""", [
                (f"history-{index}", user["id"], "playlist-camera", "asset-short", 0, 850, "Resolved", "", "rejected", pending["created_at"] + index + 1)
                for index in range(310)
            ] + [
                (f"pending-{index}", user["id"], "playlist-camera", "asset-short", 0, 850, "Pending", "", "pending", pending["created_at"] + index + 1)
                for index in range(305)
            ])
    for viewer, history_limit in ((user, 100), (access_data.users["admin"], 300)):
        listed = store.list_requests(viewer)
        assert sum(item["status"] == "pending" for item in listed) == 306
        assert len(listed) == 306 + history_limit
        assert pending["id"] in {item["id"] for item in listed}
