"""Synthetic server-like records; no uploads, VLM calls or persisted index required."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.attributes.vlm_demo import FIELDS, enforce_description_consistency
from src.models.schemas import ChatRequest
from src.models.workspace import WorkspaceAsset, WorkspaceLibrary
from src.services.search.workspace_live_snapshot import with_uploaded_records


@pytest.fixture
def legacy_server(tmp_path):
    asset = WorkspaceAsset(
        asset_id="server-owned-uuid", title="Another server video", original_path="media/source.mp4",
        playback_path="media/source.mp4", width=640, height=480, duration_ms=5000,
        source_camera_id="warehouse-east", source_video_id="recording-2026-remote",
        processing_status="indexed_mock", index_backend="qdrant",
    )
    media = tmp_path / "media"
    media.mkdir()
    (media / "source.mp4").write_bytes(b"synthetic video fixture")
    (media / "crop.jpg").write_bytes(b"synthetic evidence fixture")
    library = WorkspaceLibrary(schema_version="1.0", version=1, cameras=[], assets=[asset])
    row = {
        "camera_id": asset.source_camera_id, "video_id": asset.source_video_id,
        "run_id": "legacy-server-run", "track_id": "track-42", "start_ms": 0, "end_ms": 1000,
        "attributes": {name: {"present": None, "colors": None, "evidence_ids": []}
                       for name in FIELDS if name != "shoes"},
        "description": "Người mặc áo xanh.",
        "evidence": [{"sample_id": "legacy-sample-42", "time_ms": 500,
                      "image_path": "media/crop.jpg", "bbox_xyxy": [10, 10, 100, 200]}],
    }
    return tmp_path, library, row


def test_unrelated_server_ids_and_legacy_missing_shoes_need_no_vlm(legacy_server):
    root, library, row = legacy_server
    path = root / "attributes/workspace_attributes.auto.json"
    path.parent.mkdir()
    path.write_text(json.dumps([row]), encoding="utf-8")
    original = path.read_bytes()
    snapshot = with_uploaded_records(None, library, root)
    assert len(snapshot.records) == 1
    key, record = next(iter(snapshot.records.items()))
    assert (key.camera_id, key.video_id, key.run_id, key.track_id) == (
        "warehouse-east", "recording-2026-remote", "legacy-server-run", "track-42")
    assert record.attributes.shoes.present is None
    assert path.read_bytes() == original


def test_partial_camera_files_do_not_hide_legacy_master(legacy_server):
    root, library, row = legacy_server
    cameras = root / "attributes/cameras"
    cameras.mkdir(parents=True)
    master = cameras.parent / "workspace_attributes.auto.json"
    master.write_text(json.dumps([row]), encoding="utf-8")
    (cameras / "unrelated.json").write_text("[]", encoding="utf-8")
    (cameras / "broken.json").write_text("{broken", encoding="utf-8")
    assert len(with_uploaded_records(None, library, root).records) == 1


def test_camera_only_data_and_master_duplicates_keep_exact_keys(legacy_server):
    root, library, row = legacy_server
    cameras = root / "attributes/cameras"
    cameras.mkdir(parents=True)
    path = cameras / "warehouse.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert len(with_uploaded_records(None, library, root).records) == 1
    (cameras.parent / "workspace_attributes.auto.json").write_text(json.dumps([row]), encoding="utf-8")
    assert len(with_uploaded_records(None, library, root).records) == 1


def test_foreign_video_cannot_borrow_owned_asset_id(legacy_server):
    root, library, row = legacy_server
    row = deepcopy(row)
    row.update(asset_id=library.assets[0].asset_id, video_id="someone-elses-video")
    path = root / "attributes/workspace_attributes.auto.json"
    path.parent.mkdir()
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert not with_uploaded_records(None, library, root).records


@pytest.mark.parametrize("description,expected", [
    ("Không đội mũ, mang túi xách đỏ và đi giày trắng.", {"hat": False, "handbag": True, "shoes": True}),
    ("Không mang túi xách, đeo ba lô xanh và đi giày đen.", {"handbag": False, "backpack": True, "shoes": True}),
    ("Không mang túi xách, ba lô hay giày.", {"handbag": False, "backpack": False, "shoes": False}),
])
def test_negation_stops_at_next_action(description, expected):
    attributes = {name: {"present": True, "colors": ["red"], "evidence_ids": ["sample_001"]} for name in FIELDS}
    enforce_description_consistency(attributes, description, ["sample_001"])
    for name, value in expected.items():
        assert attributes[name]["present"] is value


def test_session_id_validation_is_preserved():
    with pytest.raises(ValidationError):
        ChatRequest(message="áo đỏ", session_id="shared-default")


@pytest.mark.asyncio
async def test_reindex_skips_missing_inputs_without_clearing_index(client, tmp_path, monkeypatch):
    from src.main import app
    from src.services.search.workspace_repository import WorkspaceRepository
    repository = WorkspaceRepository(tmp_path)
    asset = WorkspaceAsset(
        asset_id="different-server", title="Saved upload", original_path="source.mp4", playback_path="source.mp4",
        width=640, height=480, duration_ms=5000, source_camera_id="remote-camera",
        source_video_id="remote-video", processing_status="indexed_mock", index_backend="qdrant",
    )
    repository.add_asset(asset)
    calls = []
    service = SimpleNamespace(recreate_collection=lambda: pytest.fail("Existing collection was cleared"),
                              replace_video_tracks=lambda *args: calls.append(args))
    monkeypatch.setattr(app.state, "search_data_root", tmp_path, raising=False)
    monkeypatch.setattr(app.state, "workspace_repository", repository, raising=False)
    monkeypatch.setattr(app.state, "workspace_qdrant_service", service, raising=False)
    response = await client.post("/api/v1/reindex")
    assert response.status_code == 200
    assert response.json()["indexed_tracks"] == 0
    assert not calls
    assert not (tmp_path / "attributes/workspace_attributes.auto.json").exists()


@pytest.mark.asyncio
async def test_admin_diagnostics_and_reindex_remain_admin_only(client, monkeypatch):
    from src.main import app
    from src.services import access_control
    from src.services.access_control import require_admin
    monkeypatch.setattr(access_control, "require_user", lambda request: {"role": "staff"})
    original = app.dependency_overrides.pop(require_admin)
    try:
        response = await client.post("/api/v1/reindex")
        assert response.status_code == 403
        response = await client.post("/api/v1/chat/profile", json={"message": "áo đỏ"})
        assert response.status_code == 403
    finally:
        app.dependency_overrides[require_admin] = original



def test_person_retry_without_complete_tracking_keeps_existing_results(legacy_server, monkeypatch):
    from src.services.search import auto_ingest_service as ingestion
    from src.services.search.processing_progress import ProgressStore
    from src.services.search.workspace_repository import WorkspaceRepository
    root, library, _ = legacy_server
    asset = library.assets[0]
    repository = WorkspaceRepository(root)
    repository.add_asset(asset)
    progress = ProgressStore(root, asset.asset_id)
    progress.checkpoint(vehicle_attributes=[{"track_id": "keep-vehicle"}])
    before = progress.read()
    monkeypatch.setattr(ingestion, "_process_asset", lambda *args: pytest.fail("Retry started tracking"))
    with pytest.raises(ValueError, match="existing complete tracking"):
        ingestion.run_auto_ingestion(asset.asset_id, root, force_vlm=True)
    assert progress.read() == before
    assert repository.load().assets[0].processing_status == "indexed_mock"


def test_person_retry_reuses_complete_run_and_preserves_vehicle_branch(legacy_server, monkeypatch):
    from src.services.search import auto_ingest_service as ingestion
    from src.services.search.processing_progress import ProgressStore
    from src.services.search.workspace_repository import WorkspaceRepository
    root, library, _ = legacy_server
    asset = library.assets[0]
    repository = WorkspaceRepository(root)
    repository.add_asset(asset)
    progress = ProgressStore(root, asset.asset_id)
    run = root / "tracking_v3/workspace" / asset.asset_id / "server-run"
    metadata = run / "metadata"
    metadata.mkdir(parents=True)
    (metadata / "run.json").write_text(json.dumps({"status": "complete", "tracking_version": "3.0"}))
    (metadata / "videos.jsonl").write_text(json.dumps({"camera_id": asset.source_camera_id, "video_id": asset.source_video_id}) + "\n")
    for name in ("tracks.jsonl", "boxes.jsonl"):
        (metadata / name).write_text("")
    progress.checkpoint(vehicle_attributes=[{"track_id": "keep-vehicle"}])
    for stage in ("vehicle_attributes", "vehicle_evidence", "vehicle_index"):
        progress.update(stage, 100, status="completed", force=True)
    called = []
    monkeypatch.setattr(ingestion, "_process_asset", lambda *args: called.append(args))
    ingestion.run_auto_ingestion(asset.asset_id, root, force_vlm=True)
    after = progress.read()
    assert len(called) == 1
    assert after["checkpoint"]["vehicle_attributes"] == [{"track_id": "keep-vehicle"}]
    assert progress.completed("vehicle_index")
    assert progress.completed("tracking")
    assert after["checkpoint"]["tracking_root"].endswith("server-run")


def test_missing_crop_and_frame_cache_cannot_borrow_another_video_or_run(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from src.api import search_routes
    from src.data import privacy_worker

    video = tmp_path / "server-video.mp4"
    video.write_bytes(b"synthetic source; capture is mocked")
    monkeypatch.setattr(search_routes, "_find_video_path", lambda *args: video)
    monkeypatch.setattr(privacy_worker, "blurred_image", lambda path, root: path)

    class Capture:
        def __init__(self, path):
            self.time_ms = 0

        def set(self, key, value):
            self.time_ms = value

        def read(self):
            return True, np.full((40, 40, 3), int(self.time_ms), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    bbox = [5, 5, 25, 30]
    args = (tmp_path, "remote-camera", "remote-recording", "track-1", "sample-1")
    first = search_routes._get_sample_full_frame(*args, False, 0.01, bbox, run_id="old-run")
    second = search_routes._get_sample_full_frame(*args, False, 0.02, bbox, run_id="current-run")
    assert first != second
    assert cv2.imread(str(first)).mean() == pytest.approx(10, abs=1)
    assert cv2.imread(str(second)).mean() == pytest.approx(20, abs=1)

    # A different video happens to reuse the same track/sample IDs.
    unrelated = tmp_path / "foreign.jpg"
    cv2.imwrite(str(unrelated), np.full((40, 40, 3), 200, dtype=np.uint8))
    attributes = tmp_path / "attributes"
    attributes.mkdir()
    (attributes / "workspace_attributes.auto.json").write_text(json.dumps([{
        "camera_id": "foreign-camera", "video_id": "foreign-video",
        "run_id": "foreign-run", "track_id": "track-1",
        "evidence": [{"sample_id": "sample-1", "image_path": "foreign.jpg"}],
    }]), encoding="utf-8")
    crop = search_routes._get_sample_person_crop(*args, 0.02, bbox, run_id="current-run")
    image = cv2.imread(str(crop))
    assert image.shape[:2] == (25, 20)
    assert image.mean() == pytest.approx(20, abs=1)
    assert search_routes._get_sample_person_crop(*args, 0.02, None, run_id="current-run") is None


@pytest.mark.parametrize("object_type,expected", [("person", 0), ("vehicle", 1)])
def test_no_person_description_does_not_hide_existing_vehicles(legacy_server, object_type, expected):
    from src.attributes.vehicle import unknown_vehicle

    root, library, row = legacy_server
    row["description"] = "Không có người trong ảnh."
    row["object_type"] = object_type
    if object_type == "vehicle":
        row.update(object_class="car", detector_class_id=2,
                   vehicle_attributes=unknown_vehicle("car"))
    path = root / "attributes/workspace_attributes.auto.json"
    path.parent.mkdir()
    path.write_text(json.dumps([row]), encoding="utf-8")
    result = with_uploaded_records(None, library, root)
    assert len(result.records) == expected
