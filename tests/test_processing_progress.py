"""Real stage persistence, failure isolation and checkpoint-based resume."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from src.services.search import auto_ingest_service as ingestion
from src.services.search.processing_progress import BRANCH_STAGES, MAIN_STAGES, ProgressStore, resume_stages
from tests.test_tracking_workspace import upload as upload


def stage(store, key):
    return next(item for item in store.read()["stages"] if item["id"] == key)


def test_reset_vehicle_branch_preserves_person_and_tracking(tmp_path):
    store = ProgressStore(tmp_path, "asset-recolor")
    for name in ("tracking", "selection", *BRANCH_STAGES["person"], *BRANCH_STAGES["vehicle"]):
        store.update(name, 100, status="completed", force=True)
    store.checkpoint(
        tracking_root="tracking/run",
        person_attributes=[{"track_id": "person-1"}],
        person_blurred_tracks=["person-1"],
        vehicle_attributes=[{"track_id": "vehicle-1"}],
        vehicle_blurred_tracks=["vehicle-1"],
    )

    store.reset_branch("vehicle")

    assert store.completed("tracking") and store.completed("selection")
    assert all(store.completed(name) for name in BRANCH_STAGES["person"])
    assert all(stage(store, name)["status"] == "pending" for name in BRANCH_STAGES["vehicle"])
    checkpoint = store.read()["checkpoint"]
    assert checkpoint["person_attributes"] == [{"track_id": "person-1"}]
    assert checkpoint["person_blurred_tracks"] == ["person-1"]
    assert "vehicle_attributes" not in checkpoint
    assert "vehicle_blurred_tracks" not in checkpoint

    store.update("selection", 100, status="completed", force=True)
    store.reset_branch("vehicle", regenerate_selection=True)
    assert store.completed("tracking")
    assert stage(store, "selection")["status"] == "pending"
    assert all(store.completed(name) for name in BRANCH_STAGES["person"])


def model_output(*args, **kwargs):
    return {"attributes": {"upper_clothing": {"present": True, "colors": ["blue"], "evidence_ids": ["sample_001"]}}}, "Áo xanh"


def test_progress_failure_blocks_only_its_branch_and_never_claims_premature_completion(tmp_path):
    store = ProgressStore(tmp_path, "asset-123")
    store.update("privacy", 42, {"processed_frames": 42}, force=True)
    with pytest.raises(RuntimeError):
        with store.stage("person_attributes"):
            store.update("person_attributes", 100, {"processed_objects": 3}, force=True)
            assert stage(store, "person_attributes")["percent"] == 99
            raise RuntimeError("VLM unavailable token=secret-value")
    assert stage(store, "person_attributes")["status"] == "failed"
    assert "secret-value" not in stage(store, "person_attributes")["error"]["message"]
    assert stage(store, "person_index")["status"] == "blocked"
    assert stage(store, "privacy")["percent"] == 42
    assert stage(store, "privacy")["status"] == "running"


def test_resume_is_atomic_and_keeps_upstream_results(tmp_path):
    store = ProgressStore(tmp_path, "asset-123")
    store.update("tracking", 100, {"persons": 2}, status="completed", force=True)
    store.checkpoint(person_attributes=[{"track_id": "one"}])
    store.fail("person_attributes", RuntimeError("VLM offline"))
    store.reserve_resume(MAIN_STAGES)
    with pytest.raises(ValueError):
        store.reserve_resume(MAIN_STAGES)
    assert store.completed("tracking")
    assert store.read()["checkpoint"]["person_attributes"] == [{"track_id": "one"}]
    assert "checkpoint" not in store.view()


def test_independent_workers_merge_updates_without_losing_checkpoints(tmp_path):
    def write(key):
        store = ProgressStore(tmp_path, "asset-123")
        store.checkpoint(**{key: key})
        store.update(key, 100, status="completed", force=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, ("person_attributes", "privacy")))
    store = ProgressStore(tmp_path, "asset-123")
    assert store.completed("person_attributes") and store.completed("privacy")
    assert set(store.read()["checkpoint"]) == {"person_attributes", "privacy"}


def test_progress_replace_retries_transient_permission_error(tmp_path, monkeypatch):
    store = ProgressStore(tmp_path, "asset-123")
    original_replace = Path.replace
    calls = 0

    def flaky_replace(source, destination):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError(13, "destination is temporarily open")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    store.update("tracking", 25, force=True)
    assert calls == 3
    assert stage(store, "tracking")["percent"] == 25


def test_old_assets_have_no_fabricated_measurements(tmp_path):
    view = ProgressStore(tmp_path, "asset-old").view(SimpleNamespace())
    assert view["measured"] is False
    assert all(item["percent"] is None and item["status"] == "unknown" for item in view["stages"])


def test_resume_attribute_error_reuses_real_tracking_and_selected_crops(upload, monkeypatch):
    repository, asset, _, _ = upload
    indexed = []
    monkeypatch.setattr(ingestion, "_call_vlm", lambda *_: (_ for _ in ()).throw(TimeoutError("VLM timed out")))
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(replace_video_tracks=lambda *args: indexed.extend(args[2])))
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    store = ProgressStore(repository.data_root, asset.asset_id)
    assert store.completed("tracking") and store.completed("selection")
    assert stage(store, "person_attributes")["status"] == "failed" and indexed == []
    old_root = store.read()["checkpoint"]["tracking_root"]
    from src.tracking import YOLOv8_ByteTrack_v3 as tracking
    monkeypatch.setattr(tracking, "run_tracking", lambda *args, **kwargs: pytest.fail("Completed tracking ran again"))
    store.reserve_resume(MAIN_STAGES)
    monkeypatch.setattr(ingestion, "_call_vlm", model_output)
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root, resume=True)
    assert repository.load().assets[0].processing_status == "indexed_mock"
    assert store.read()["checkpoint"]["tracking_root"] == old_root
    assert store.completed("person_index") and len(indexed) == 1


def test_resume_index_error_keeps_model_outputs_and_blurred_evidence(upload, monkeypatch):
    repository, asset, _, _ = upload
    monkeypatch.setattr(ingestion, "_call_vlm", model_output)
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(
        replace_video_tracks=lambda *args: (_ for _ in ()).throw(ConnectionError("Qdrant offline"))))
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    store = ProgressStore(repository.data_root, asset.asset_id)
    assert store.completed("person_attributes") and store.completed("person_evidence")
    assert stage(store, "person_index")["status"] == "failed"
    saved = store.read()["checkpoint"]["person_attributes"]
    monkeypatch.setattr(ingestion, "_call_vlm", lambda *_: pytest.fail("VLM ran again"))
    from src.data import privacy_worker
    monkeypatch.setattr(privacy_worker, "blur_image_for_storage", lambda *_: pytest.fail("Completed evidence was blurred again"))
    indexed = []
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(replace_video_tracks=lambda *args: indexed.extend(args[2]) or len(args[2])))
    store.reserve_resume(MAIN_STAGES)
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root, resume=True)
    assert indexed == saved and store.completed("person_index")
    assert stage(store, "person_index")["metrics"]["indexed_objects"] == 1


def test_resume_preserves_each_successful_object_before_attribute_failure(upload, monkeypatch):
    import numpy as np
    from ultralytics.engine.results import Boxes

    from src.tracking import YOLOv8_ByteTrack_v3 as tracking

    repository, asset, _, _ = upload
    class Detector:
        names = tracking.CLASS_NAMES
        def __init__(self, *_):
            pass
        def predict(self, frame, **kwargs):
            data = np.array([[10, 10, 60, 120, 0.9, 0], [90, 10, 140, 120, 0.9, 0]], dtype=np.float32)
            return [SimpleNamespace(boxes=Boxes(data, frame.shape[:2]))]
    monkeypatch.setattr(tracking, "YOLO", Detector)
    calls = []
    def model(*args):
        calls.append(args)
        if len(calls) == 2:
            raise TimeoutError("Second object timed out")
        return model_output()
    monkeypatch.setattr(ingestion, "_call_vlm", model)
    indexed = []
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(replace_video_tracks=lambda *args: indexed.extend(args[2])))
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    store = ProgressStore(repository.data_root, asset.asset_id)
    assert len(store.read()["checkpoint"]["person_attributes"]) == 1
    assert stage(store, "person_attributes")["percent"] == 50
    store.reserve_resume(MAIN_STAGES)
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root, resume=True)
    assert len(calls) == 3 and len(indexed) == 2
    assert store.completed("person_attributes") and store.completed("person_index")


def mixed_detector(upload, monkeypatch):
    import numpy as np
    from ultralytics.engine.results import Boxes

    from src.tracking import YOLOv8_ByteTrack_v3 as tracking

    repository, asset, _, settings = upload
    settings.tracking_classes = [0, 2]

    class Detector:
        names = {0: "person", 2: "car"}

        def __init__(self, *_):
            pass

        def predict(self, frame, **kwargs):
            data = np.array([[10, 10, 60, 120, .9, 0], [70, 20, 180, 100, .9, 2]], dtype=np.float32)
            return [SimpleNamespace(boxes=Boxes(data, frame.shape[:2]))]

    monkeypatch.setattr(tracking, "YOLO", Detector)
    monkeypatch.setattr(ingestion, "classify_vehicle", lambda *args, **kwargs: (
        {"vehicle_attributes": {"color": {"value": ["red"], "evidence_ids": ["sample_001"]}}}, "Red car"))
    return repository, asset


def test_vehicle_is_indexed_while_vlm_is_still_waiting_and_survives_its_failure(upload, monkeypatch):
    repository, asset = mixed_detector(upload, monkeypatch)
    person_started, vehicle_indexed = Event(), Event()
    indexed = []

    def vlm(*args):
        person_started.set()
        assert vehicle_indexed.wait(15), "Vehicle waited for VLM instead of running independently"
        raise TimeoutError("VLM offline")

    def index(camera, video, entries, *, object_type):
        assert object_type == "vehicle"
        assert person_started.wait(15)
        indexed.extend(entries)
        vehicle_indexed.set()
        return len(entries)

    monkeypatch.setattr(ingestion, "_call_vlm", vlm)
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(replace_video_tracks=index))
    store = ProgressStore(repository.data_root, asset.asset_id)
    store.update("privacy", 45, force=True)
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    assert repository.load().assets[0].processing_status == "partial"
    assert len(indexed) == 1 and indexed[0]["object_type"] == "vehicle"
    assert all(store.completed(step) for step in BRANCH_STAGES["vehicle"])
    assert stage(store, "person_attributes")["status"] == "failed"
    assert stage(store, "person_index")["status"] == "blocked"
    assert stage(store, "privacy")["percent"] == 45
    published = repository.data_root / "attributes/workspace_attributes.auto.json"
    assert json.loads(published.read_text(encoding="utf-8")) == indexed
    # Vehicle cleanup must leave every person input crop available for a retry.
    checkpoint = store.read()["checkpoint"]
    root = repository.data_root / checkpoint["tracking_root"]
    person_frames = [json.loads(line) for line in (root / "metadata/frames.jsonl").read_text().splitlines()
                     if json.loads(line)["object_type"] == "person"]
    assert len(person_frames) == 3 and all((root / frame["frame_path"]).is_file() for frame in person_frames)

    completed_vehicle = [item for item in store.read()["stages"] if item["id"] in BRANCH_STAGES["vehicle"]]
    monkeypatch.setattr(ingestion, "classify_vehicle", lambda *args, **kwargs: pytest.fail("Vehicle branch ran again"))
    monkeypatch.setattr(ingestion, "_call_vlm", model_output)
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(
        replace_video_tracks=lambda camera, video, entries, **kwargs: indexed.extend(entries)))
    store.reserve_resume(resume_stages("person_attributes"))
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root, resume=True)
    assert repository.load().assets[0].processing_status == "indexed_mock"
    assert len(indexed) == 2
    assert {entry["object_type"] for entry in json.loads(published.read_text(encoding="utf-8"))} == {"person", "vehicle"}
    assert completed_vehicle == [item for item in store.read()["stages"] if item["id"] in BRANCH_STAGES["vehicle"]]


@pytest.mark.parametrize("failure", ["attributes", "evidence", "index"])
def test_vehicle_branch_failure_does_not_stop_person_pipeline(upload, monkeypatch, failure):
    repository, asset = mixed_detector(upload, monkeypatch)
    monkeypatch.setattr(ingestion, "_call_vlm", model_output)
    indexed = []

    def fail(*args, **kwargs):
        raise RuntimeError("Vehicle dependency offline")

    def index(camera, video, entries, *, object_type):
        if failure == "index" and object_type == "vehicle":
            fail()
        indexed.extend(entries)
        return len(entries)

    if failure == "attributes":
        monkeypatch.setattr(ingestion, "classify_vehicle", fail)
    elif failure == "evidence":
        from src.data import privacy_worker

        def blur(crop, root):
            if "/vehicles/" in crop.as_posix():
                fail()

        monkeypatch.setattr(privacy_worker, "blur_image_for_storage", blur)
    monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(replace_video_tracks=index))
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    store = ProgressStore(repository.data_root, asset.asset_id)
    assert all(store.completed(step) for step in BRANCH_STAGES["person"])
    assert stage(store, f"vehicle_{failure}")["status"] == "failed"
    assert len(indexed) == 1 and indexed[0]["object_type"] == "person"
    assert repository.load().assets[0].processing_status == "partial"


def test_legacy_failed_vlm_job_migrates_without_blocking_vehicle_or_privacy(tmp_path):
    store = ProgressStore(tmp_path, "asset-old")
    data = store._empty()
    data["stages"] = [{**data["stages"][0], "id": key, "status": status, "percent": 0}
                      for key, status in [("upload", "completed"), ("prepare", "completed"),
                          ("tracking", "completed"), ("selection", "completed"), ("attributes", "failed"),
                          ("evidence", "blocked"), ("index", "blocked"), ("privacy", "completed")]]
    data["stages"][4]["error"] = {"code": "HTTPError", "message": "404"}
    data["checkpoint"] = {"attributes": [{"track_id": "person-one", "object_type": "person"}],
                          "tracking_root": "tracking_v3/saved"}
    store.directory.mkdir(parents=True)
    store.path.write_text(json.dumps(data), encoding="utf-8")
    assert stage(store, "person_attributes")["status"] == "failed"
    assert all(stage(store, key)["status"] == "pending" for key in BRANCH_STAGES["vehicle"])
    assert store.completed("privacy") and store.completed("tracking")
    store.reserve_resume(resume_stages("person_attributes"))
    assert store.read()["checkpoint"]["person_attributes"][0]["track_id"] == "person-one"
