import pytest

from src.main import app


@pytest.fixture
def workspace_app_state(search_api_dataset):
    snapshot, data_root = search_api_dataset
    names = ("search_snapshot", "search_data_root", "search_snapshot_root", "search_snapshot_injected", "workspace_repository")
    old = {name: getattr(app.state, name, None) for name in names}
    existed = {name: hasattr(app.state, name) for name in names}
    app.state.search_snapshot = snapshot
    app.state.search_data_root = data_root
    app.state.search_snapshot_root = data_root
    app.state.search_snapshot_injected = True
    app.state.workspace_repository = None
    yield snapshot, data_root
    for name in names:
        if existed[name]:
            setattr(app.state, name, old[name])
        elif hasattr(app.state, name):
            delattr(app.state, name)


@pytest.mark.asyncio
async def test_workspace_camera_crud_playlist_and_version_conflicts(client, workspace_app_state):
    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    assert catalog["dataset_mode"] == "mock"
    assert catalog["snapshot_id"]
    assert catalog["capabilities"] == {"structured": True, "semantic": "disabled"}
    camera_id = catalog["cameras"][0]["camera_id"]
    asset_ids = catalog["cameras"][0]["asset_ids"]

    created = await client.post("/api/v1/workspace/cameras", json={
        "name": "Entrance", "expected_version": catalog["version"], "recorded_start_time": "12:00:00",
    })
    assert created.status_code == 200
    data = created.json()
    added = next(camera for camera in data["cameras"] if camera["name"] == "Entrance")
    assert added["asset_ids"] == []
    assert added["recorded_start_time"] == "12:00:00"

    renamed = await client.patch(
        f"/api/v1/workspace/cameras/{added['camera_id']}",
        json={"name": "Main entrance", "expected_version": data["version"]},
    )
    assert renamed.status_code == 200
    reordered = await client.put(
        f"/api/v1/workspace/cameras/{camera_id}/playlist",
        json={"asset_ids": list(reversed(asset_ids)), "expected_version": renamed.json()["version"]},
    )
    assert reordered.status_code == 200
    assert next(camera for camera in reordered.json()["cameras"] if camera["camera_id"] == camera_id)["asset_ids"] == list(reversed(asset_ids))

    stale = await client.put(
        f"/api/v1/workspace/cameras/{camera_id}/playlist",
        json={"asset_ids": asset_ids, "expected_version": catalog["version"]},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"] == "version_conflict"
    unknown_camera = await client.patch(
        "/api/v1/workspace/cameras/no-such-camera",
        json={"name": "Nope", "expected_version": reordered.json()["version"]},
    )
    assert unknown_camera.status_code == 404
    unknown_asset = await client.put(
        f"/api/v1/workspace/cameras/{camera_id}/playlist",
        json={"asset_ids": ["unknown-asset"], "expected_version": reordered.json()["version"]},
    )
    assert unknown_asset.status_code == 422

    # Delete camera
    deleted = await client.delete(
        f"/api/v1/workspace/cameras/{added['camera_id']}?expected_version={reordered.json()['version']}"
    )
    assert deleted.status_code == 200
    assert not any(c["camera_id"] == added["camera_id"] for c in deleted.json()["cameras"])

    # Create camera with initial asset_ids
    with_assets = await client.post(
        "/api/v1/workspace/cameras",
        json={"name": "WithVideos", "asset_ids": [asset_ids[0]], "expected_version": deleted.json()["version"]},
    )
    assert with_assets.status_code == 200
    added_with_assets = next(c for c in with_assets.json()["cameras"] if c["name"] == "WithVideos")
    assert added_with_assets["asset_ids"] == [asset_ids[0]]


@pytest.mark.asyncio
async def test_camera_playback_is_private_to_each_account(client, workspace_app_state):
    from src.services.access_control import require_user

    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    camera = next(item for item in catalog["cameras"] if item["asset_ids"])
    camera_id, asset_id = camera["camera_id"], camera["asset_ids"][0]
    saved = await client.put(
        f"/api/v1/workspace/cameras/{camera_id}/playback",
        json={"asset_id": asset_id, "seconds": 1.25},
    )
    assert saved.status_code == 200
    own = (await client.get("/api/v1/workspace/catalog")).json()
    assert next(item for item in own["cameras"] if item["camera_id"] == camera_id)["playback_asset_id"] == asset_id

    app.dependency_overrides[require_user] = lambda: {"id": "other-user", "role": "staff"}
    other = (await client.get("/api/v1/workspace/catalog")).json()
    other_camera = next(item for item in other["cameras"] if item["camera_id"] == camera_id)
    assert other_camera["playback_asset_id"] is None
    assert other_camera["playback_seconds"] == 0


@pytest.mark.asyncio
async def test_raw_upload_import_catalog_and_media_ranges(client, workspace_app_state, monkeypatch):
    from src.data.privacy_worker import blurred_video_path
    from src.services.search import workspace_import, workspace_processing

    def probe(path):
        return {"width": 1280, "height": 720, "duration_ms": 3500}

    def prepare(source, output):
        output.write_bytes(b"prepared-playback-bytes")

    monkeypatch.setattr(workspace_import, "probe_media", probe)
    monkeypatch.setattr(workspace_import, "prepare_media", prepare)
    def skip_analysis(*_args):
        workspace_processing.release_processing_slot()
        return True

    monkeypatch.setattr(workspace_processing, "enqueue_asset_processing", skip_analysis)
    privacy_jobs = []
    monkeypatch.setattr(workspace_processing, "enqueue_asset_privacy", lambda *args: privacy_jobs.append(args))
    response = await client.post(
        "/api/v1/workspace/assets?filename=door-camera.MOV",
        content=b"original-upload-bytes",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 200
    data = response.json()
    asset = next(item for item in data["assets"] if item["asset_id"] == data["imported_asset_id"])
    assert asset["title"] == "door-camera.MOV"
    assert asset["processing_status"] == "pending"
    assert asset["source_camera_id"] is None
    assert asset["width"] == 1280 and asset["duration_ms"] == 3500
    assert asset["original_path"] is None and asset["playback_path"] is None
    assert asset["media_available"] is False
    media_url = asset["media_url"]
    assert len(privacy_jobs) == 1
    assert privacy_jobs[0][0] == asset["asset_id"]
    pending = await client.get(media_url)
    assert pending.status_code == 409
    assert pending.json()["detail"] == "privacy_video_not_ready"
    source = privacy_jobs[0][2]
    blurred = blurred_video_path(source, workspace_app_state[1])
    blurred.parent.mkdir(parents=True, exist_ok=True)
    blurred.write_bytes(b"blurred-playback-bytes")
    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    assert next(item for item in catalog["assets"] if item["asset_id"] == asset["asset_id"])["media_available"] is True
    full = await client.get(media_url)
    assert full.content == b"blurred-playback-bytes"
    ranged = await client.get(media_url, headers={"Range": "bytes=2-5"})
    assert ranged.status_code == 206
    assert ranged.content == b"urre"
    assert ranged.headers["content-range"] == f"bytes 2-5/{len(b'blurred-playback-bytes')}"

    # Verify the uploaded original is retained exactly as sent.
    root = workspace_app_state[1]
    library_json = (root / "index" / "search_ui" / "workspace" / "library.json").read_text(encoding="utf-8")
    import json
    stored = json.loads(library_json)
    imported = next(item for item in stored["assets"] if item["asset_id"] == data["imported_asset_id"])
    assert (root / imported["original_path"]).read_bytes() == b"original-upload-bytes"


@pytest.mark.asyncio
async def test_processing_queue_failure_does_not_leave_privacy_pending(
    client, workspace_app_state, monkeypatch
):
    from src.services.search import workspace_import, workspace_processing

    monkeypatch.setattr(
        workspace_import,
        "probe_media",
        lambda _path: {"width": 640, "height": 480, "duration_ms": 1000},
    )
    monkeypatch.setattr(
        workspace_import,
        "prepare_media",
        lambda _source, output: output.write_bytes(b"prepared-playback"),
    )

    def reject_job(*_args, **_kwargs):
        raise RuntimeError("queue is shutting down")

    monkeypatch.setattr(workspace_processing._PROCESSING_QUEUE, "submit", reject_job)
    privacy_jobs = []
    monkeypatch.setattr(workspace_processing, "enqueue_asset_privacy", lambda *args: privacy_jobs.append(args))
    response = await client.post(
        "/api/v1/workspace/assets?filename=queue-failure.mp4",
        content=b"source-video",
        headers={"Content-Type": "application/octet-stream"},
    )

    assert response.status_code == 200
    asset = next(
        item for item in response.json()["assets"]
        if item["asset_id"] == response.json()["imported_asset_id"]
    )
    assert asset["processing_status"] == "failed"
    assert asset["privacy_status"] == "pending"
    assert asset["privacy_error"] is None
    assert len(privacy_jobs) == 1


@pytest.mark.asyncio
async def test_uploaded_search_video_waits_for_blurred_output(client, workspace_app_state):
    from src.data.privacy_worker import blurred_video_path
    from src.models.workspace import WorkspaceAsset
    from src.services.search.workspace_repository import WorkspaceRepository

    _snapshot, data_root = workspace_app_state
    asset_id = "asset-0123456789abcdef0123456789abcdef"
    camera_id = f"cam_{asset_id}"
    relative_path = f"index/search_ui/workspace/playback/{asset_id}.mp4"
    source = data_root / relative_path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"raw-source-video")
    asset = WorkspaceAsset(
        asset_id=asset_id,
        title="camera clip",
        original_path=relative_path,
        playback_path=relative_path,
        width=640,
        height=480,
        duration_ms=1000,
        source_camera_id=camera_id,
        source_video_id=asset_id,
        processing_status="indexed_mock",
        privacy_status="ready",
    )
    WorkspaceRepository(data_root).add_asset(asset, _snapshot)
    url = f"/api/v1/search/cameras/{camera_id}/videos/{asset_id}/media"

    pending = await client.get(url)
    assert pending.status_code == 409
    assert pending.json()["detail"] == "privacy_video_not_ready"

    blurred_bytes = b"blurred-output-video"
    blurred = blurred_video_path(source, data_root)
    blurred.parent.mkdir(parents=True, exist_ok=True)
    blurred.write_bytes(blurred_bytes)
    response = await client.get(url)
    assert response.status_code == 200
    assert response.content == blurred_bytes
    ranged = await client.get(url, headers={"Range": "bytes=2-5"})
    assert ranged.status_code == 206
    assert ranged.content == blurred_bytes[2:6]


@pytest.mark.asyncio
async def test_upload_rejects_oversize_and_malformed_video_without_assets(client, workspace_app_state, monkeypatch):
    from src.services.search import workspace_import

    monkeypatch.setenv("CAMSEARCH_MAX_UPLOAD_BYTES", "3")
    oversized = await client.post("/api/v1/workspace/assets?filename=large.mp4", content=b"1234")
    assert oversized.status_code == 413
    monkeypatch.setenv("CAMSEARCH_MAX_UPLOAD_BYTES", "1024")
    bad_type = await client.post("/api/v1/workspace/assets?filename=bad.exe", content=b"x")
    assert bad_type.status_code == 422

    monkeypatch.setattr(workspace_import, "probe_media", lambda path: (_ for _ in ()).throw(workspace_import.InvalidUpload("bad")))
    malformed = await client.post("/api/v1/workspace/assets?filename=bad.mp4", content=b"not-a-video")
    assert malformed.status_code == 422
    root = workspace_app_state[1] / "index" / "search_ui" / "workspace"
    assert list((root / ".tmp").glob("*")) == []
    assert list((root / "originals").glob("*")) == []
    assert list((root / "playback").glob("*")) == []


@pytest.mark.asyncio
async def test_upload_rolls_back_prepared_files_if_library_commit_fails(client, workspace_app_state, monkeypatch):
    from src.services.search import workspace_import
    from src.services.search.workspace_repository import WorkspaceRepository, WorkspaceVersionConflict

    monkeypatch.setattr(workspace_import, "probe_media", lambda path: {"width": 640, "height": 480, "duration_ms": 1000})
    monkeypatch.setattr(workspace_import, "prepare_media", lambda source, output: output.write_bytes(b"playback"))

    def fail_add(self, asset, snapshot=None):
        raise WorkspaceVersionConflict("changed during upload")

    monkeypatch.setattr(WorkspaceRepository, "add_asset", fail_add)
    response = await client.post("/api/v1/workspace/assets?filename=clip.mp4", content=b"original")
    assert response.status_code == 409
    workspace = workspace_app_state[1] / "index" / "search_ui" / "workspace"
    assert list((workspace / ".tmp").glob("*")) == []
    assert list((workspace / "originals").glob("*")) == []
    assert list((workspace / "playback").glob("*")) == []


@pytest.mark.asyncio
async def test_delete_asset_removes_from_library_and_cameras(client, workspace_app_state):
    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    assert len(catalog["assets"]) > 0
    asset_to_delete = catalog["assets"][0]["asset_id"]

    response = await client.delete(f"/api/v1/workspace/assets/{asset_to_delete}")
    assert response.status_code == 200
    updated_catalog = response.json()
    assert not any(a["asset_id"] == asset_to_delete for a in updated_catalog["assets"])

    missing = await client.delete("/api/v1/workspace/assets/non-existent-id")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_track_boxes_exact_and_fuzzy_matching(client, workspace_app_state):
    import json

    data_root = workspace_app_state[1]
    boxes_dir = data_root / "tracking" / "metadata"
    boxes_dir.mkdir(parents=True, exist_ok=True)
    boxes_file = boxes_dir / "boxes.jsonl"

    sample_boxes = [
        {"track_id": "track_000001", "frame_id": 10, "timestamp": 0.5, "bbox": [10, 20, 30, 40]},
        {"track_id": "cam1_track_000002", "frame_id": 20, "timestamp": 1.0, "bbox": [50, 60, 70, 80]},
        {"track_id": "video_t3", "frame_id": 30, "timestamp": 1.5, "bbox": [15, 25, 35, 45]},
    ]
    with boxes_file.open("w", encoding="utf-8") as f:
        for item in sample_boxes:
            f.write(json.dumps(item) + "\n")

    # 1. Exact match
    res1 = await client.get("/api/v1/workspace/tracks/track_000001/boxes")
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["track_id"] == "track_000001"
    assert len(data1["boxes"]) == 1
    assert data1["boxes"][0]["frame_id"] == 10
    assert data1["boxes"][0]["time_ms"] == 500

    # 2. Fuzzy match via short track id 't1' or 'track_1' -> matches 'track_000001'
    res2 = await client.get("/api/v1/workspace/tracks/t1/boxes")
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["track_id"] == "t1"
    assert len(data2["boxes"]) == 1
    assert data2["boxes"][0]["frame_id"] == 10

    # 3. Fuzzy match via suffix 't3' -> matches 'video_t3'
    res3 = await client.get("/api/v1/workspace/tracks/t3/boxes")
    assert res3.status_code == 200
    data3 = res3.json()
    assert len(data3["boxes"]) == 1
    assert data3["boxes"][0]["frame_id"] == 30

    # 4. Non-existent track ID
    res4 = await client.get("/api/v1/workspace/tracks/unknown_track/boxes")
    assert res4.status_code == 200
    assert res4.json()["boxes"] == []
