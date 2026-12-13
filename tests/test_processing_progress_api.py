"""Progress API, admin-only resume, and preparing an already uploaded source."""

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.api import workspace_routes as routes
from src.models.workspace import WorkspaceAsset
from src.services import access_control
from src.services.access_control import require_admin, require_user
from src.services.search import workspace_import, workspace_processing
from src.services.search.processing_progress import ProgressStore
from src.services.search.workspace_repository import WorkspaceRepository


@pytest.fixture
def environment(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.state.search_data_root = tmp_path
    admin = {"id": "test-admin", "role": "admin", "name": "Admin"}
    app.dependency_overrides[require_user] = lambda: admin
    app.dependency_overrides[require_admin] = lambda: admin
    monkeypatch.setattr(routes, "get_store", lambda _: SimpleNamespace(camera_playback=lambda *_: {}))
    monkeypatch.setattr(workspace_processing, "reserve_processing_slot", lambda: True)
    monkeypatch.setattr(workspace_processing, "release_processing_slot", lambda: None)
    monkeypatch.setattr(workspace_processing, "enqueue_asset_privacy", lambda *_: None)
    queued = []
    monkeypatch.setattr(workspace_processing, "enqueue_asset_processing", lambda *args: queued.append(args) or True)
    repository = WorkspaceRepository(tmp_path)
    return app, repository, queued


def add_asset(repository):
    (repository.data_root / "source.mp4").write_bytes(b"existing source")
    asset = WorkspaceAsset(asset_id="asset-test", title="test.mp4", original_path="source.mp4",
        playback_path="source.mp4", width=640, height=480, duration_ms=1000,
        source_camera_id=None, source_video_id=None, processing_status="failed", privacy_status="pending")
    repository.add_asset(asset)
    return asset


@pytest.mark.asyncio
async def test_catalog_reads_live_progress_without_mutating_library_version(environment):
    app, repository, _ = environment
    asset = add_asset(repository)
    version = repository.load().version
    store = ProgressStore(repository.data_root, asset.asset_id)
    store.update("tracking", 24, {"read_frames": 24, "source_frames": 100}, force=True)
    store.checkpoint(person_attributes=[{"private": "not public"}])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        first = (await client.get("/api/v1/workspace/catalog")).json()
        store.update("privacy", 75, force=True)
        second = (await client.get("/api/v1/workspace/catalog")).json()
    assert first["version"] == second["version"] == version
    assert first["assets"][0]["processing_progress"]["stages"][2]["percent"] == 24
    assert second["assets"][0]["processing_progress"]["stages"][-1]["percent"] == 75
    assert "checkpoint" not in second["assets"][0]["processing_progress"]


@pytest.mark.asyncio
async def test_resume_preserves_completed_stages_and_rejects_duplicate_click(environment):
    app, repository, queued = environment
    asset = add_asset(repository)
    store = ProgressStore(repository.data_root, asset.asset_id)
    store.update("tracking", 100, status="completed", force=True)
    store.fail("person_attributes", TimeoutError("VLM offline"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=person_attributes")
        duplicate = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=person_attributes")
    assert response.status_code == 200 and duplicate.status_code == 409
    assert len(queued) == 1 and store.completed("tracking")
    assert repository.load().assets[0].processing_status == "pending"


@pytest.mark.asyncio
async def test_staff_cannot_resume_processing(environment, monkeypatch):
    app, repository, queued = environment
    asset = add_asset(repository)
    app.dependency_overrides.pop(require_admin)
    monkeypatch.setattr(access_control, "require_user", lambda _: {"id": "staff", "role": "staff"})
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume")
    assert response.status_code == 403 and queued == []


@pytest.mark.asyncio
async def test_queue_failure_during_index_resume_does_not_erase_completed_work(environment, monkeypatch):
    app, repository, _ = environment
    asset = add_asset(repository)
    store = ProgressStore(repository.data_root, asset.asset_id)
    for key in ("tracking", "selection", "person_attributes", "person_evidence"):
        store.update(key, 100, status="completed", force=True)
    store.checkpoint(person_attributes=[{"track_id": "one"}])
    store.fail("person_index", ConnectionError("Qdrant offline"))
    monkeypatch.setattr(workspace_processing, "enqueue_asset_processing", lambda *_: False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=person_index")
    assert response.status_code == 503
    assert store.completed("tracking") and store.completed("person_attributes") and store.completed("person_evidence")
    assert store.read()["checkpoint"]["person_attributes"] == [{"track_id": "one"}]


@pytest.mark.asyncio
async def test_preparation_failure_keeps_uploaded_bytes_and_resumes_without_upload(environment, monkeypatch):
    app, repository, queued = environment
    upload_id = uuid4()
    asset_id = f"asset-{upload_id.hex}"
    monkeypatch.setattr(workspace_import, "probe_media", lambda _: {"width": 640, "height": 480, "duration_ms": 1000})
    def fail_prepare(source, output):
        raise workspace_import.InvalidUpload("Encoder unavailable")
    monkeypatch.setattr(workspace_import, "prepare_media", fail_prepare)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        failed = await client.post(f"/api/v1/workspace/assets?filename=test.mp4&upload_id={upload_id}", content=b"uploaded-source")
        assert failed.status_code == 422
        store = ProgressStore(repository.data_root, asset_id)
        staged = repository.data_root / store.read()["checkpoint"]["staged_path"]
        assert staged.read_bytes() == b"uploaded-source"
        view = (await client.get(f"/api/v1/workspace/uploads/{upload_id}/progress")).json()
        assert view["stages"][0]["percent"] == 100 and view["stages"][1]["status"] == "failed"
        real_prepare = workspace_import.prepare_uploaded_asset
        def prepare(*args, **kwargs):
            kwargs["probe"] = workspace_import.probe_media
            kwargs["prepare"] = lambda source, destination: Path(destination).write_bytes(b"prepared-video")
            return real_prepare(*args, **kwargs)
        monkeypatch.setattr(workspace_import, "prepare_uploaded_asset", prepare)
        resumed = await client.post(f"/api/v1/workspace/assets/{asset_id}/resume?stage=prepare")
    assert resumed.status_code == 200 and len(queued) == 1
    assert repository.load().assets[0].asset_id == asset_id
    assert store.completed("prepare") and not staged.exists()


@pytest.mark.asyncio
async def test_final_prepare_metrics_are_published_even_for_a_fast_encoder(environment, monkeypatch):
    app, _, _ = environment
    upload_id = uuid4()
    monkeypatch.setattr(workspace_import, "probe_media", lambda _: {
        "width": 128, "height": 128, "duration_ms": 1000, "frame_count": 12, "fps": 12,
    })
    def encode(source, destination, progress=None, duration_ms=None):
        progress(10, {"encoded_ms": 100})
        Path(destination).write_bytes(b"encoded video")
    monkeypatch.setattr(workspace_import, "prepare_media", encode)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/workspace/assets?filename=fast.mp4&upload_id={upload_id}", content=b"source")
    assert response.status_code == 200
    measured = response.json()["assets"][0]["processing_progress"]["stages"][1]
    assert measured["status"] == "completed" and measured["percent"] == 100
    assert measured["metrics"]["source_frames"] == 12 and measured["metrics"]["fps"] == 12


@pytest.mark.asyncio
async def test_resume_only_reserves_requested_object_branch(environment):
    app, repository, queued = environment
    asset = add_asset(repository)
    store = ProgressStore(repository.data_root, asset.asset_id)
    store.fail("person_attributes", TimeoutError("VLM offline"))
    store.fail("vehicle_attributes", RuntimeError("Intel offline"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=person_attributes")
        duplicate = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=vehicle_attributes")
    assert response.status_code == 200 and duplicate.status_code == 409 and len(queued) == 1
    states = {item["id"]: item["status"] for item in store.read()["stages"]}
    assert states["person_attributes"] == "pending" and states["person_index"] == "pending"
    assert states["vehicle_attributes"] == "failed" and states["vehicle_index"] == "blocked"


@pytest.mark.asyncio
async def test_partial_results_remain_available_during_retry_and_queue_failure(environment, monkeypatch):
    app, repository, _ = environment
    asset = add_asset(repository)
    repository.patch_asset(asset.asset_id, processing_status="partial", index_backend="qdrant")
    store = ProgressStore(repository.data_root, asset.asset_id)
    store.update("vehicle_index", 100, status="completed", force=True)
    store.fail("person_attributes", TimeoutError("VLM offline"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=person_attributes")
        assert response.status_code == 200
        assert response.json()["assets"][0]["processing_status"] == "partial" and response.json()["ready"]
        # Reproduce enqueue failure on the next reserved retry.
        store.fail("person_attributes", TimeoutError("VLM offline"))
        monkeypatch.setattr(workspace_processing, "enqueue_asset_processing", lambda *_: False)
        response = await client.post(f"/api/v1/workspace/assets/{asset.asset_id}/resume?stage=person_attributes")
    assert response.status_code == 503
    assert repository.load().assets[0].processing_status == "partial"
    assert store.completed("vehicle_index")
