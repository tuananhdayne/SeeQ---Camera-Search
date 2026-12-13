"""Production query/search use ingestion's Qdrant even without a demo snapshot."""

import copy

import numpy as np
import pytest

from src.attributes.vehicle import normalize_vehicle, unknown_vehicle
from src.main import app
from src.models.workspace import WorkspaceAsset
from src.services import qdrant_service
from src.services.search import auto_ingest_service
from src.services.search.qdrant_workspace import workspace_snapshot
from src.services.search.sync_workspace_index import synchronize
from src.services.search.workspace_repository import WorkspaceRepository


class Encoder:
    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        return np.tile(np.array([1.0, 0.0]), (len(texts), 1))


@pytest.fixture
def indexed_workspace(tmp_path, monkeypatch):
    def forbid_model(*args, **kwargs):
        raise AssertionError("Structured search must not download a model")

    monkeypatch.setattr(qdrant_service, "SentenceTransformer", forbid_model)
    service = qdrant_service.QdrantHybridSearchService(path=":memory:", initialize=False, use_rerank=False)
    service._encoder = Encoder()  # Controlled embeddings for indexing; real Qdrant IO.
    repository = WorkspaceRepository(tmp_path)
    records = []
    for number, duration in [(1, 6000), (2, 4000)]:
        video_id = f"asset-{number}"
        video = tmp_path / f"media/{video_id}.mp4"
        crop = tmp_path / f"media/{video_id}.jpg"
        video.parent.mkdir(exist_ok=True)
        video.write_bytes(b"video fixture")
        crop.write_bytes(b"image fixture")
        asset = WorkspaceAsset(
            asset_id=video_id,
            title="same-name.mp4",
            original_path=video.relative_to(tmp_path).as_posix(),
            playback_path=video.relative_to(tmp_path).as_posix(),
            width=640,
            height=480,
            duration_ms=duration,
            source_camera_id=f"source-{number}",
            source_video_id=video_id,
            processing_status="indexed_mock",
            index_backend="qdrant",
        )
        repository.add_asset(asset)
        record = {
            "track_id": f"track-{number}",
            "camera_id": f"source-{number}",
            "video_id": video_id,
            "run_id": "v3-test",
            "global_id": f"person-{number}",
            "tracking_version": "3.0",
            "start_ms": 1000,
            "end_ms": 2000,
            "description": "Áo trắng",
            "attributes": {"upper_clothing": {"present": True, "colors": ["white"], "evidence_ids": ["sample-1"]}},
            "evidence": [
                {
                    "sample_id": "sample-1",
                    "time_ms": 1000,
                    "image_path": crop.relative_to(tmp_path).as_posix(),
                    "bbox_xyxy": [10, 10, 50, 100],
                }
            ],
        }
        service.replace_video_tracks(record["camera_id"], video_id, [record])
        records.append(record)
    library = repository.create_camera("Logical playlist", repository.load().version, asset_ids=["asset-1", "asset-2"])
    names = (
        "search_data_root",
        "search_snapshot_injected",
        "search_snapshot",
        "workspace_repository",
        "workspace_qdrant_service",
    )
    saved = {name: getattr(app.state, name, None) for name in names}
    existed = {name: hasattr(app.state, name) for name in names}
    app.state.search_data_root = tmp_path
    app.state.search_snapshot_injected = False
    app.state.search_snapshot = None
    app.state.workspace_repository = repository
    app.state.workspace_qdrant_service = service
    yield repository, service, records, library.cameras[0].camera_id
    for name in names:
        if existed[name]:
            setattr(app.state, name, saved[name])
        else:
            delattr(app.state, name)
    service.client.close()


def query_body(repository, camera, **overrides):
    body = {
        "text": "Tìm người mặc áo trắng",
        "scope": {"camera_ids": [camera], "video_ids": None, "time_range": None},
        "workspace_version": repository.load().version,
        "limit": 20,
    }
    return {**body, **overrides}


@pytest.mark.asyncio
async def test_query_and_structured_search_share_qdrant_with_no_demo_json(client, indexed_workspace):
    repository, _, _, camera = indexed_workspace
    assert not (repository.data_root / "index/search_ui/demo").exists()
    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    assert catalog["ready"] and catalog["dataset_mode"] == "real"
    query = await client.post("/api/v1/workspace/query", json=query_body(repository, camera))
    assert query.status_code == 200
    response = query.json()
    assert response["status"] == "ok" and response["total"] == 2
    assert response["snapshot_id"].startswith("qdrant-")
    assert response["coverage"]["indexed_entries"] == 2
    assert {match["person_group_id"] for match in response["matches"]} == {"person-1", "person-2"}
    structured = await client.post(
        "/api/v1/workspace/search",
        json={"query": response["interpreted_query"], "workspace_version": response["workspace_version"], "limit": 20},
    )
    assert structured.status_code == 200
    assert structured.json()["matches"] == response["matches"]


@pytest.mark.asyncio
async def test_playlist_time_maps_to_exact_source_and_local_evidence(client, indexed_workspace):
    repository, _, _, camera = indexed_workspace
    body = query_body(repository, camera)
    body["scope"]["time_range"] = {"start_ms": 6500, "end_ms": 7500}
    response = (await client.post("/api/v1/workspace/query", json=body)).json()
    assert response["total"] == 1
    match = response["matches"][0]
    assert match["record"]["video_id"] == "asset-2"
    context = match["playlist_contexts"][0]
    assert context["offset_ms"] == 6000 and context["preview_time_ms"] == 7000
    assert context["video_time_ms"] == 1000


@pytest.mark.asyncio
async def test_query_clarification_scope_and_version_validation(client, indexed_workspace):
    repository, _, _, camera = indexed_workspace
    response = await client.post("/api/v1/workspace/query", json=query_body(repository, camera, text="áo xanh"))
    assert response.status_code == 200
    assert response.json()["status"] == "needs_clarification"
    assert isinstance(response.json()["clarification"], str)
    assert (
        await client.post("/api/v1/workspace/query", json=query_body(repository, camera, workspace_version=0))
    ).status_code == 409
    body = query_body(repository, "foreign-camera")
    assert (await client.post("/api/v1/workspace/query", json=body)).status_code == 422
    assert (
        await client.post("/api/v1/workspace/query", json=query_body(repository, camera, limit=51))
    ).status_code == 422


@pytest.mark.asyncio
async def test_reingestion_changes_search_immediately_and_clears_obsolete_tracks(client, indexed_workspace):
    repository, service, records, camera = indexed_workspace
    new = copy.deepcopy(records[0])
    new.update(track_id="new-track", run_id="v3-new", global_id="new-person")
    new["attributes"]["upper_clothing"]["colors"] = ["black"]
    service.replace_video_tracks(new["camera_id"], new["video_id"], [new])
    white = (await client.post("/api/v1/workspace/query", json=query_body(repository, camera))).json()
    assert white["total"] == 1 and white["matches"][0]["record"]["video_id"] == "asset-2"
    black = (await client.post("/api/v1/workspace/query", json=query_body(repository, camera, text="áo đen"))).json()
    assert black["total"] == 1 and black["matches"][0]["record"]["track_id"] == "new-track"


@pytest.mark.asyncio
async def test_pending_failed_and_foreign_sources_are_excluded(client, indexed_workspace):
    repository, service, records, camera = indexed_workspace
    foreign = copy.deepcopy(records[0])
    foreign.update(track_id="foreign", camera_id="another-source")
    service.index_tracks([foreign])
    asset = repository.load().assets[0]
    repository.patch_asset(asset.asset_id, processing_status="failed")
    response = (await client.post("/api/v1/workspace/query", json=query_body(repository, camera))).json()
    assert response["total"] == 1 and response["coverage"]["partial"]
    assert response["matches"][0]["record"]["video_id"] == "asset-2"


@pytest.mark.asyncio
async def test_partial_source_remains_searchable_and_reports_partial_coverage(client, indexed_workspace):
    repository, _, _, camera = indexed_workspace
    asset = repository.load().assets[0]
    repository.patch_asset(asset.asset_id, processing_status="partial", processing_error="Other branch offline")
    response = (await client.post("/api/v1/workspace/query", json=query_body(repository, camera))).json()
    assert response["total"] == 2 and response["coverage"]["partial"]
    assert response["coverage"]["indexed_entries"] == 2


@pytest.mark.asyncio
async def test_exact_evidence_route_works_without_historical_snapshot(client, indexed_workspace, monkeypatch):
    from src.data import privacy_worker

    monkeypatch.setattr(privacy_worker, "cached_blurred_image", lambda path, root: path)
    repository, _, _, camera = indexed_workspace
    response = (await client.post("/api/v1/workspace/query", json=query_body(repository, camera))).json()
    media = response["matches"][0]["sample_media"][0]
    assert media["available"] and media["url"].startswith("/api/v1/workspace/records/")
    assert (await client.get(media["url"])).content == b"image fixture"
    assert (await client.get(media["url"].replace("sample-1", "missing-sample"))).status_code == 404


@pytest.mark.asyncio
async def test_qdrant_failure_is_reported_not_hidden_by_json_fallback(client, indexed_workspace, monkeypatch):
    repository, service, _, camera = indexed_workspace

    def unavailable(*args):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(service, "read_source_tracks", unavailable)
    response = await client.post("/api/v1/workspace/query", json=query_body(repository, camera))
    assert response.status_code == 503 and response.json()["detail"] == "workspace_search_unavailable"


def test_migration_targets_only_owned_sources_and_preserves_json(indexed_workspace):
    repository, service, records, _ = indexed_workspace
    path = repository.data_root / "attributes/workspace_attributes.auto.json"
    auto_ingest_service._replace_json_source(path, [records[0]], records[0]["video_id"])
    original = path.read_bytes()
    report = synchronize(repository, service)
    assert report["indexed_tracks"] == 1 and report["skipped_sources"] == [("source-2", "asset-2")]
    assert path.read_bytes() == original
    assert len(service.read_source_tracks({("source-2", "asset-2")})) == 1


def test_invalid_qdrant_evidence_path_is_quarantined(indexed_workspace):
    repository, service, records, _ = indexed_workspace
    bad = copy.deepcopy(records[0])
    bad["evidence"][0]["image_path"] = "../../outside.jpg"
    service.replace_video_tracks(bad["camera_id"], bad["video_id"], [bad])
    snapshot, _ = workspace_snapshot(repository.load(), repository.data_root, service)
    assert len(snapshot.records) == 1
    assert any(d.code == "path_outside_data_root" for d in snapshot.diagnostics)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "class_id,object_class,question",
    [
        (1, "bicycle", "xe đạp đỏ"),
        (2, "car", "ô tô đỏ"),
        (3, "motorcycle", "xe máy đỏ"),
        (5, "bus", "xe buýt đỏ"),
        (7, "truck", "xe tải đỏ"),
    ],
)
async def test_vehicle_class_survives_index_normalization_and_query(
    client, indexed_workspace, class_id, object_class, question
):
    repository, service, records, camera = indexed_workspace
    row = copy.deepcopy(records[0])
    fields = unknown_vehicle(object_class)
    fields["object_visible"] = {"value": True, "evidence_ids": ["sample-1"]}
    fields["color"] = {"value": ["red"], "evidence_ids": ["sample-1"]}
    norm = normalize_vehicle({"attributes": fields}, object_class, ["sample-1"])
    row.update(
        object_type="vehicle",
        object_class=object_class,
        detector_class_id=class_id,
        global_id=None,
        vehicle_attributes=norm["vehicle_attributes"],
        description=norm["description"],
        attributes={},
    )
    assert service.replace_video_tracks(row["camera_id"], row["video_id"], [row]) == 1
    response = await client.post("/api/v1/workspace/query", json=query_body(repository, camera, text=question))
    assert response.status_code == 200
    result = response.json()
    assert result["total"] == 1
    assert result["interpreted_query"]["object_classes"] == [object_class]
    assert result["matches"][0]["record"]["vehicle_attributes"]["color"]["value"] == ["red"]
    assert result["matches"][0]["record"]["object_class"] == object_class
    assert (
        await client.post(
            "/api/v1/workspace/query", json=query_body(repository, camera, text=question.replace("đỏ", "trắng"))
        )
    ).json()["total"] == 0


@pytest.mark.asyncio
async def test_ambiguous_vehicle_color_asks_instead_of_broadening(client, indexed_workspace):
    repository, _, _, camera = indexed_workspace
    result = (
        await client.post("/api/v1/workspace/query", json=query_body(repository, camera, text="ô tô xanh"))
    ).json()
    assert result["status"] == "needs_clarification"


@pytest.mark.asyncio
async def test_workspace_role_guards_remain_active_after_merge(client, indexed_workspace, monkeypatch):
    from src.services.access_control import COOKIE_NAME, AccessStore, require_admin, require_user

    repository, _, _, _ = indexed_workspace
    store = AccessStore(repository.data_root)
    monkeypatch.setattr(app.state, "access_store", store, raising=False)
    store.create_user("staff@test.local", "Test Staff", "strong-test-password", "staff")
    store.create_user("admin@test.local", "Test Admin", "strong-test-password", "admin")
    _, staff_token, staff_csrf = store.login("staff@test.local", "strong-test-password", "staff")
    _, admin_token, admin_csrf = store.login("admin@test.local", "strong-test-password", "admin")

    overrides = dict(app.dependency_overrides)
    app.dependency_overrides.pop(require_user, None)
    app.dependency_overrides.pop(require_admin, None)
    try:
        assert (await client.get("/api/v1/workspace/catalog")).status_code == 401
        staff_headers = {"X-CSRF-Token": staff_csrf, "Cookie": f"{COOKIE_NAME}={staff_token}"}
        staff_catalog = await client.get("/api/v1/workspace/catalog", headers=staff_headers)
        assert staff_catalog.status_code == 200
        assert len(staff_catalog.json()["assets"]) == 2
        request = {"name": "Staff cannot create", "expected_version": repository.load().version}
        assert (await client.post("/api/v1/workspace/cameras", json=request, headers=staff_headers)).status_code == 403

        admin_headers = {"X-CSRF-Token": admin_csrf, "Cookie": f"{COOKIE_NAME}={admin_token}"}
        assert (await client.post("/api/v1/workspace/cameras", json=request, headers=admin_headers)).status_code == 200
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(overrides)



@pytest.mark.asyncio
async def test_alias_media_never_falls_back_to_another_run(client, indexed_workspace, monkeypatch):
    from src.data import privacy_worker
    monkeypatch.setattr(privacy_worker, "cached_blurred_image", lambda path, root: path)
    repository, _, records, camera = indexed_workspace
    record = records[0]
    url = (f"/api/v1/workspace/records/{camera}/{record['video_id']}/"
           f"{record['run_id']}/{record['track_id']}/samples/sample-1/media")
    assert (await client.get(url)).content == b"image fixture"
    assert (await client.get(url.replace("v3-test", "wrong-run"))).status_code == 404
    assert (await client.get(url.replace("sample-1", "unknown-sample"))).status_code == 404


@pytest.mark.asyncio
async def test_full_frame_uses_stored_evidence_for_server_video(client, indexed_workspace, monkeypatch):
    from src.api import search_routes
    repository, _, records, camera = indexed_workspace
    record = records[0]
    calls = []
    def full_frame(*args, **kwargs):
        assert kwargs == {"run_id": record["run_id"]}
        calls.append(args)
        return repository.data_root / record["evidence"][0]["image_path"]
    monkeypatch.setattr(search_routes, "_get_sample_full_frame", full_frame)
    url = (f"/api/v1/workspace/records/{camera}/{record['video_id']}/"
           f"{record['run_id']}/{record['track_id']}/samples/sample-1/media")
    response = await client.get(url + "?kind=full&t_ms=4999&bbox=0,0,1,1")
    assert response.status_code == 200
    assert calls[0][-2:] == (1.0, [10, 10, 50, 100])
