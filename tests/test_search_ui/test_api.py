
import pytest

from src.main import app
from src.models.search import StructuredQuery


@pytest.fixture
def api_dataset(search_api_dataset):
    snapshot, data_root = search_api_dataset
    old_snapshot = getattr(app.state, "search_snapshot", None)
    old_root = getattr(app.state, "search_data_root", None)
    old_snapshot_root = getattr(app.state, "search_snapshot_root", None)
    old_injected = getattr(app.state, "search_snapshot_injected", None)
    app.state.search_snapshot = snapshot
    app.state.search_data_root = data_root
    app.state.search_snapshot_root = data_root
    app.state.search_snapshot_injected = True
    yield snapshot
    app.state.search_snapshot = old_snapshot
    if old_snapshot_root is None:
        del app.state.search_snapshot_root
    else:
        app.state.search_snapshot_root = old_snapshot_root
    if old_injected is None:
        del app.state.search_snapshot_injected
    else:
        app.state.search_snapshot_injected = old_injected
    if old_root is None:
        del app.state.search_data_root
    else:
        app.state.search_data_root = old_root


@pytest.mark.asyncio
async def test_edited_query_searches_without_reinterpret(client, api_dataset, monkeypatch):
    import src.api.search_routes as routes

    monkeypatch.setattr(routes, "interpret", lambda *args: (_ for _ in ()).throw(AssertionError("reparsed")))
    query = StructuredQuery(
        camera_ids=["c1"], video_ids=["v1"], time_range=None,
        conditions=[], logic="and", semantic_query=None,
    )
    response = await client.post("/api/v1/search", json={"query": query.model_dump(mode="json"), "limit": 2})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3
    assert data["truncated"] is True
    assert len(data["matches"]) == 2
    assert data["semantic_status"] == "disabled"
    assert all(match["sample_media"] for match in data["matches"])


@pytest.mark.asyncio
async def test_interpret_clarification_does_not_search(client, api_dataset, monkeypatch):
    import src.api.search_routes as routes

    monkeypatch.setattr(routes, "search_records", lambda *args: (_ for _ in ()).throw(AssertionError("searched")))
    response = await client.post(
        "/api/v1/search/interpret",
        json={"text": "người đứng cạnh cửa", "scope": {"camera_ids": ["c1"], "video_ids": None, "time_range": None}},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "needs_clarification"
    invalid_scope = await client.post(
        "/api/v1/search/interpret",
        json={"text": "áo trắng", "scope": {"camera_ids": ["unknown"], "video_ids": None, "time_range": None}},
    )
    assert invalid_scope.status_code == 422


@pytest.mark.asyncio
async def test_semantic_request_keeps_structured_results_and_scope_errors(client, api_dataset):
    query = {
        "camera_ids": ["c1"], "video_ids": ["v1"], "time_range": None,
        "conditions": [], "logic": "and", "semantic_query": "người đi vào cửa hàng",
    }
    response = await client.post("/api/v1/search", json={"query": query, "limit": 20})
    assert response.status_code == 200
    assert len(response.json()["matches"]) == 3
    assert response.json()["semantic_status"] == "unavailable"
    assert any(d["code"] == "semantic_unavailable" for d in response.json()["diagnostics"])

    query["camera_ids"] = ["c2"]
    query["video_ids"] = ["v2"]
    invalid = await client.post("/api/v1/search", json={"query": query})
    assert invalid.status_code == 422


@pytest.mark.asyncio
async def test_catalog_is_scoped_and_not_ready_is_explicit(client, api_dataset, privacy_media_passthrough):
    catalog = await client.get("/api/v1/search/catalog")
    assert catalog.status_code == 200
    data = catalog.json()
    assert data["dataset_mode"] == "mock"
    assert data["capabilities"]["semantic"] == "disabled"
    assert {item["camera_id"] for item in data["cameras"]} == {"c1", "c2"}
    assert all("selected_run_id" in video and "media_available" in video for video in data["videos"])

    app.state.search_snapshot_injected = False
    original_root = app.state.search_snapshot_root
    broken_root = original_root.parent / "broken-root"
    (broken_root / "synthetic").mkdir(parents=True)
    (broken_root / "synthetic" / "video-bytes.mp4").write_bytes(b"wrong-dataset")
    bad_manifest = broken_root / "index" / "search_ui" / "demo" / "manifest.json"
    bad_manifest.parent.mkdir(parents=True)
    bad_manifest.write_text("{invalid", encoding="utf-8")
    app.state.search_snapshot_injected = False
    app.state.search_data_root = broken_root
    media = await client.get("/api/v1/search/cameras/c1/videos/v1/media")
    assert media.status_code == 200
    assert media.content == (original_root / "synthetic" / "video-bytes.mp4").read_bytes()
    stale = await client.get("/api/v1/search/catalog")
    assert stale.json()["snapshot_id"] == api_dataset.snapshot_id
    assert stale.json()["diagnostics"][-1]["code"] == "snapshot_stale"

    app.state.search_snapshot = None
    response = await client.get("/api/v1/search/catalog")
    assert response.status_code == 200
    assert response.json()["snapshot_id"] is None
    assert response.json()["diagnostics"][0]["code"] == "dataset_not_ready"
    not_ready = await client.post(
        "/api/v1/search",
        json={"query": {"camera_ids": ["c1"], "video_ids": None, "time_range": None, "conditions": [], "logic": "and", "semantic_query": "mô tả"}},
    )
    assert not_ready.status_code == 200
    assert not_ready.json()["status"] == "not_ready"
    assert not_ready.json()["semantic_status"] == "unavailable"
    assert any(item["code"] == "semantic_unavailable" for item in not_ready.json()["diagnostics"])
