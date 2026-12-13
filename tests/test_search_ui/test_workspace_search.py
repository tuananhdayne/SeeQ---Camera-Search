import hashlib
import json
from pathlib import Path

import pytest

from src.main import app
from src.models.search import Condition, RecordKey, SearchRecord, StructuredQuery, TimeRange, VideoMetadata
from src.models.workspace import WorkspaceAsset, WorkspaceCamera, WorkspaceLibrary, WorkspaceStructuredQuery
from src.services.search.embedding_cache import EmbeddingCache, EmbeddingConfig
from src.services.search.json_repository import DatasetSnapshot
from src.services.search.semantic import rank_candidates
from src.services.search.workspace_search import resolve_playlist_contexts, search_workspace

FIXTURE_ROOT = Path(__file__).parents[2] / "data" / "index" / "search_ui" / "fixtures"


def _snapshot():
    videos = [
        VideoMetadata.model_validate(json.loads(line))
        for line in (FIXTURE_ROOT / "videos.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    raw_records = [
        json.loads(line)
        for line in (FIXTURE_ROOT / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    records = {}
    for raw in raw_records:
        key = RecordKey.model_validate({name: raw[name] for name in ("camera_id", "video_id", "run_id", "track_id")})
        record = SearchRecord.model_validate(raw)
        if key.camera_id == "c1" and key.video_id == "v1" and key.run_id == "r1" and key.track_id == "t1":
            row = record.model_dump(mode="python")
            row["end_ms"] = 12000
            row["evidence"] = [
                {**row["evidence"][0], "time_ms": 1000},
                {**row["evidence"][1], "time_ms": 11000},
            ]
            record = SearchRecord.model_validate(row)
        if key.camera_id == "c1" and key.video_id == "v2" and key.track_id == "t1":
            row = record.model_dump(mode="python")
            row["end_ms"] = 20000
            row["evidence"] = [{**row["evidence"][0], "time_ms": 10000}]
            record = SearchRecord.model_validate(row)
        records[key] = record

    video_map = {(video.camera_id, video.video_id): video for video in videos}
    video_map[("c1", "v1")] = video_map[("c1", "v1")].model_copy(update={"duration_ms": 30000})
    video_map[("c1", "v2")] = video_map[("c1", "v2")].model_copy(update={"duration_ms": 40000})
    return DatasetSnapshot(
        snapshot_id="snapshot-cp2",
        records=records,
        videos=video_map,
        active_runs={("c1", "v1"): "r1", ("c1", "v2"): "r1", ("c2", "v1"): "r1"},
        semantic_eligible=set(),
        sample_media={},
        diagnostics=[],
        dataset_mode="mock",
    )


def _asset(asset_id, source_camera, source_video, duration_ms, *, status="indexed_mock"):
    return WorkspaceAsset(
        asset_id=asset_id,
        title=asset_id,
        original_path=f"workspace/originals/{asset_id}.mp4",
        playback_path=f"workspace/playback/{asset_id}.mp4",
        width=640,
        height=480,
        duration_ms=duration_ms,
        source_camera_id=source_camera,
        source_video_id=source_video,
        processing_status=status,
    )


def _library(cameras, assets, version=7):
    return WorkspaceLibrary(schema_version="1.0", version=version, cameras=cameras, assets=assets)


def _query(cameras=None, time_range=None, conditions=(), video_ids=None):
    return StructuredQuery(
        camera_ids=cameras,
        video_ids=video_ids,
        time_range=time_range,
        conditions=list(conditions),
        logic="and",
        semantic_query=None,
    )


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


def test_playlist_time_range_uses_half_open_segments_and_inclusive_query_endpoints():
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["A", "B"])],
        [_asset("A", "c1", "v1", 30000), _asset("B", "c1", "v2", 40000)],
    )
    query = _query(cameras=["logical"], time_range=TimeRange(start_ms=35000, end_ms=45000))
    contexts, coverage = resolve_playlist_contexts(library, query)
    assert [(item.asset_id, item.offset_ms, item.local_time_range) for item in contexts] == [
        ("B", 30000, TimeRange(start_ms=5000, end_ms=15000))
    ]
    assert coverage["indexed_entries"] == 2

    seam_query = _query(cameras=["logical"], time_range=TimeRange(start_ms=30000, end_ms=30000))
    seam_contexts, _ = resolve_playlist_contexts(library, seam_query)
    assert [(item.asset_id, item.local_time_range) for item in seam_contexts] == [
        ("B", TimeRange(start_ms=0, end_ms=0))
    ]


def test_time_search_35_to_45_seconds_maps_to_video_b_5_to_15_seconds():
    snapshot = _snapshot()
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["A", "B"])],
        [_asset("A", "c1", "v1", 30000), _asset("B", "c1", "v2", 40000)],
    )
    response = search_workspace(
        snapshot,
        library,
        _query(cameras=["logical"], time_range=TimeRange(start_ms=35000, end_ms=45000)),
        limit=20,
    )
    assert response["status"] == "ok"
    assert len(response["matches"]) == 1
    context = response["matches"][0]["playlist_contexts"][0]
    assert (context["asset_id"], context["offset_ms"]) == ("B", 30000)
    assert context["local_time_range"] == {"start_ms": 5000, "end_ms": 15000}
    assert (context["preview_time_ms"], context["video_time_ms"]) == (40000, 10000)


def test_exact_seam_belongs_only_to_next_video():
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["A", "B"])],
        [_asset("A", "c1", "v1", 30000), _asset("B", "c1", "v2", 40000)],
    )
    snapshot = _snapshot()
    key = RecordKey(camera_id="c1", video_id="v2", run_id="r1", track_id="t1")
    record = snapshot.records[key]
    row = record.model_dump(mode="python")
    row["evidence"][0]["time_ms"] = 0
    snapshot.records[key] = SearchRecord.model_validate(row)
    response = search_workspace(
        snapshot,
        library,
        _query(cameras=["logical"], time_range=TimeRange(start_ms=30000, end_ms=30000)),
        limit=20,
    )
    assert len(response["matches"]) == 1
    contexts = response["matches"][0]["playlist_contexts"]
    assert len(contexts) == 1
    assert contexts[0]["asset_id"] == "B"
    assert contexts[0]["video_time_ms"] == 0


def test_shared_source_contexts_are_independent_and_never_merge_evidence():
    snapshot = _snapshot()
    library = _library(
        [
            WorkspaceCamera(camera_id="logical-a", name="A", asset_ids=["prefix", "shared"]),
            WorkspaceCamera(camera_id="logical-b", name="B", asset_ids=["shared"]),
        ],
        [
            _asset("prefix", None, None, 10000, status="pending"),
            _asset("shared", "c1", "v1", 30000),
        ],
    )
    query = _query(
        cameras=["logical-a", "logical-b"],
        time_range=TimeRange(start_ms=10000, end_ms=15000),
        conditions=[
            Condition(field="upper_clothing", present=True, colors_any=["white"], colors_all=None),
            Condition(field="handbag", present=True, colors_any=["brown"], colors_all=None),
        ],
    )
    response = search_workspace(snapshot, library, query, limit=20)
    # logical-a sees only upper evidence, logical-b sees only handbag evidence;
    # neither context independently satisfies both AND conditions.
    assert response["matches"] == []

    broad = search_workspace(
        snapshot,
        library,
        _query(cameras=["logical-a", "logical-b"], time_range=TimeRange(start_ms=0, end_ms=50000)),
        limit=20,
    )
    duplicate = next(match for match in broad["matches"] if match["record"].get("track_id") == "t1" and match["record"].get("video_id") == "v1")
    assert [context["camera_id"] for context in duplicate["playlist_contexts"]] == ["logical-a", "logical-b"]
    assert [context["offset_ms"] for context in duplicate["playlist_contexts"]] == [10000, 0]
    assert [context["preview_time_ms"] for context in duplicate["playlist_contexts"]] == [11000, 1000]
    assert all(context["matched_conditions"] == [] for context in duplicate["playlist_contexts"])


def test_source_pair_is_exact_and_not_crossed_with_logical_camera_ids():
    library = _library(
        [WorkspaceCamera(camera_id="logical-c2", name="Camera two", asset_ids=["source-c2"])],
        [_asset("source-c2", "c2", "v1", 6000)],
    )
    response = search_workspace(
        _snapshot(),
        library,
        _query(cameras=["logical-c2"], conditions=[Condition(field="backpack", present=False, colors_any=None, colors_all=None)]),
        limit=20,
    )
    assert [match["record"]["camera_id"] for match in response["matches"]] == ["c2"]


@pytest.mark.parametrize(
    "camera_ids",
    [None, ["empty"], ["pending"]],
)
def test_empty_or_pending_camera_is_valid_scope_and_not_ready(camera_ids):
    assets = [_asset("pending-asset", None, None, 5000, status="pending")]
    library = _library(
        [
            WorkspaceCamera(camera_id="empty", name="Empty", asset_ids=[]),
            WorkspaceCamera(camera_id="pending", name="Pending", asset_ids=["pending-asset"]),
        ],
        assets,
    )
    query = (
        WorkspaceStructuredQuery(
            camera_ids=None,
            video_ids=None,
            time_range=None,
            conditions=[],
            logic="and",
            semantic_query=None,
        )
        if camera_ids is None
        else _query(cameras=camera_ids)
    )
    response = search_workspace(_snapshot(), library, query, limit=20)
    assert response["status"] == "not_ready"
    assert response["matches"] == []
    assert response["coverage"]["unindexed_entries"] == (1 if camera_ids == ["pending"] or camera_ids is None else 0)
    assert response["coverage"]["partial"] is (camera_ids == ["pending"] or camera_ids is None)


def test_unknown_selected_camera_and_video_scope_are_rejected():
    library = _library([WorkspaceCamera(camera_id="known", name="Known", asset_ids=[])], [])
    with pytest.raises(ValueError, match="invalid_scope"):
        resolve_playlist_contexts(library, _query(cameras=["unknown"]))
    with pytest.raises(ValueError, match="video_ids_must_be_null"):
        resolve_playlist_contexts(library, _query(cameras=["known"], video_ids=["v1"]))


def test_unknown_duration_never_fabricates_later_playlist_offset():
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["A", "B", "C"])],
        [_asset("A", "c1", "v1", 30000), _asset("B", None, None, 0, status="pending"), _asset("C", "c1", "v2", 40000)],
    )
    contexts, coverage = resolve_playlist_contexts(
        library,
        _query(cameras=["logical"], time_range=TimeRange(start_ms=40000, end_ms=41000)),
    )
    assert [context.asset_id for context in contexts] == []
    assert coverage["timeline_incomplete"] is True
    assert coverage["partial"] is True


def test_missing_source_pair_is_explicitly_partial_when_relevant():
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["missing"])],
        [_asset("missing", "c9", "absent", 6000)],
    )
    response = search_workspace(_snapshot(), library, _query(cameras=["logical"]), limit=20)
    assert response["status"] == "not_ready"
    assert response["coverage"]["indexed_entries"] == 0
    assert response["coverage"]["unindexed_entries"] == 1
    assert response["coverage"]["relevant_unindexed_entries"] == 1
    assert response["coverage"]["partial"] is True


def test_untimed_duration_mismatch_keeps_local_search_but_nulls_global_time():
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["stale-duration"])],
        [_asset("stale-duration", "c1", "v1", 29000)],
    )
    response = search_workspace(
        _snapshot(),
        library,
        _query(cameras=["logical"], conditions=[Condition(field="backpack", present=False, colors_any=None, colors_all=None)]),
        limit=20,
    )
    assert response["status"] == "ok"
    assert response["coverage"]["timeline_incomplete"] is True
    assert response["coverage"]["partial"] is True
    context = response["matches"][0]["playlist_contexts"][0]
    assert context["offset_ms"] is None
    assert context["preview_time_ms"] is None
    assert context["video_time_ms"] == 1000


def test_limit_is_applied_after_unique_record_aggregation():
    library = _library(
        [
            WorkspaceCamera(camera_id="a", name="A", asset_ids=["shared"]),
            WorkspaceCamera(camera_id="b", name="B", asset_ids=["shared"]),
        ],
        [_asset("shared", "c1", "v1", 30000)],
    )
    response = search_workspace(_snapshot(), library, _query(cameras=["a", "b"]), limit=1)
    assert response["total"] == 3
    assert response["truncated"] is True
    assert len(response["matches"]) == 1
    assert len(response["matches"][0]["playlist_contexts"]) == 2


def test_semantic_workspace_scores_contexts_after_local_hard_filter_and_encodes_query_once(search_api_dataset):
    snapshot, data_root = search_api_dataset
    library = _library(
        [WorkspaceCamera(camera_id="logical", name="Logical", asset_ids=["source"])],
        [_asset("source", "c1", "v1", 6000)],
    )
    query = StructuredQuery(
        camera_ids=["logical"], video_ids=None, time_range=None, conditions=[],
        logic="and", semantic_query="Người mặc áo trắng",
    )
    target_key = RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1")
    text = snapshot.records[target_key].description.text
    config = EmbeddingConfig("test/model", "rev", 2, "mean", True, "none", 128)
    cache = EmbeddingCache(config, {target_key: [1.0, 0.0]}, {target_key: hashlib.sha256(text.encode()).hexdigest()})

    class Encoder:
        def __init__(self):
            self.config = config
            self.query_calls = 0

        def encode_query(self, value):
            self.query_calls += 1
            return [1.0, 0.0]

    encoder = Encoder()

    def ranker(matches, search_query, *, snapshot, data_root, time_range):
        return rank_candidates(
            matches, search_query.semantic_query, encoder, cache, time_range,
            snapshot=snapshot, data_root=data_root, query_vector_cache=query_vectors,
        )

    query_vectors = {}
    response = search_workspace(snapshot, library, query, 20, source_root=data_root, ranker=ranker)

    assert response["semantic_status"] == "partial"
    assert response["ranking_summary"]["filtered_count"] == response["total"]
    assert response["ranking_summary"]["ranked_count"] == 1
    assert encoder.query_calls == 1
    ranked = next(item for item in response["matches"] if item["record"]["track_id"] == "t1")
    assert ranked["semantic_score"] == 1.0
    assert ranked["playlist_contexts"][0]["semantic_score"] == 1.0


def test_workspace_query_encoder_failure_is_memoized_across_shared_contexts(search_api_dataset):
    snapshot, data_root = search_api_dataset
    library = _library(
        [
            WorkspaceCamera(camera_id="logical-a", name="A", asset_ids=["shared"]),
            WorkspaceCamera(camera_id="logical-b", name="B", asset_ids=["shared"]),
        ],
        [_asset("shared", "c1", "v1", 6000)],
    )
    query = StructuredQuery(
        camera_ids=["logical-a", "logical-b"], video_ids=None, time_range=None,
        conditions=[], logic="and", semantic_query="Người mặc áo trắng",
    )
    config = EmbeddingConfig("test/model", "rev", 2, "mean", True, "none", 128)

    class FailingEncoder:
        def __init__(self):
            self.config = config
            self.query_calls = 0

        def encode_query(self, value):
            self.query_calls += 1
            raise RuntimeError("encoder unavailable")

    encoder = FailingEncoder()
    key = RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1")
    text = snapshot.records[key].description.text
    cache = EmbeddingCache(config, {key: [1.0, 0.0]}, {key: hashlib.sha256(text.encode()).hexdigest()})
    query_vectors = {}

    def ranker(matches, search_query, *, snapshot, data_root, time_range):
        return rank_candidates(
            matches, search_query.semantic_query, encoder, cache, time_range,
            snapshot=snapshot, data_root=data_root, query_vector_cache=query_vectors,
        )

    response = search_workspace(snapshot, library, query, 20, source_root=data_root, ranker=ranker)

    assert response["semantic_status"] == "unavailable"
    assert len(response["matches"]) == 3
    assert encoder.query_calls == 1
    assert all(context["semantic_score"] is None for match in response["matches"] for context in match["playlist_contexts"])


@pytest.mark.asyncio
async def test_workspace_query_route_enforces_version_and_camera_only_scope(client, workspace_app_state):
    from src.services.search.workspace_repository import WorkspaceRepository

    snapshot, data_root = workspace_app_state
    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    camera_id = catalog["cameras"][0]["camera_id"]
    body = {
        "text": "người mặc áo đỏ",
        "scope": {"camera_ids": [camera_id], "video_ids": None, "time_range": None},
        "limit": 20,
        "workspace_version": catalog["version"],
    }
    response = await client.post("/api/v1/workspace/query", json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["workspace_version"] == catalog["version"]
    assert data["snapshot_id"] == snapshot.snapshot_id
    assert data["coverage"]["selected_cameras"] == 1
    all_cameras = await client.post(
        "/api/v1/workspace/query",
        json={
            **body,
            "scope": {"camera_ids": None, "video_ids": None, "time_range": None},
            "workspace_version": catalog["version"],
        },
    )
    assert all_cameras.status_code == 200
    assert all_cameras.json()["coverage"]["selected_cameras"] == len(catalog["cameras"])

    repository = WorkspaceRepository(data_root)
    repository.create_camera("New camera", expected_version=catalog["version"], snapshot=snapshot)
    stale = await client.post("/api/v1/workspace/query", json=body)
    assert stale.status_code == 409
    assert stale.json()["detail"] == "version_conflict"

    fresh_catalog = (await client.get("/api/v1/workspace/catalog")).json()
    unknown_body = {
        **body,
        "workspace_version": fresh_catalog["version"],
        "scope": {"camera_ids": ["not-a-camera"], "video_ids": None, "time_range": None},
    }
    unknown = await client.post("/api/v1/workspace/query", json=unknown_body)
    assert unknown.status_code == 422
    video_scoped = await client.post(
        "/api/v1/workspace/query",
        json={**body, "scope": {"camera_ids": [camera_id], "video_ids": ["v1"], "time_range": None}},
    )
    assert video_scoped.status_code == 422


@pytest.mark.asyncio
async def test_new_empty_camera_query_is_not_ready_and_checks_version(client, workspace_app_state):
    catalog = (await client.get("/api/v1/workspace/catalog")).json()
    created = await client.post(
        "/api/v1/workspace/cameras",
        json={"name": "Empty", "expected_version": catalog["version"]},
    )
    assert created.status_code == 200
    data = created.json()
    camera = next(item for item in data["cameras"] if item["name"] == "Empty")
    response = await client.post(
        "/api/v1/workspace/query",
        json={
            "text": "người mặc áo trắng",
            "scope": {"camera_ids": [camera["camera_id"]], "video_ids": None, "time_range": None},
            "workspace_version": data["version"],
            "limit": 20,
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "not_ready"
    assert response.json()["coverage"]["playlist_entries"] == 0

    stale_query = await client.post(
        "/api/v1/workspace/query",
        json={
            "text": "áo trắng",
            "scope": {"camera_ids": None, "video_ids": None, "time_range": None},
            "limit": 20,
            "workspace_version": catalog["version"],
        },
    )
    assert stale_query.status_code == 409
