"""Upload integration: real v3 tracker, video IO and crop selection; fake providers."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from qdrant_client import QdrantClient, models
from ultralytics.engine.results import Boxes

from src.config import Settings
from src.models.workspace import WorkspaceAsset
from src.services.qdrant_service import QdrantHybridSearchService
from src.services.search import auto_ingest_service as ingestion
from src.services.search.workspace_repository import WorkspaceRepository
from src.tracking import YOLOv8_ByteTrack_v3 as pipeline
from src.tracking.workspace import track_workspace_video
from tests.test_tracking_v3 import FixedEncoder


@pytest.fixture
def upload(tmp_path, monkeypatch):
    root = tmp_path / "data"
    source = root / "index" / "search_ui" / "workspace" / "originals" / "sample.avi"
    source.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (192, 128))
    assert writer.isOpened()
    try:
        for index in range(36):
            frame = np.zeros((128, 192, 3), dtype=np.uint8)
            frame[:, :, 0] = np.arange(192, dtype=np.uint8)
            frame[:, :, 1] = 40 + index * 4
            frame[:, :, 2] = np.arange(128, dtype=np.uint8)[:, None]
            writer.write(frame)
    finally:
        writer.release()
    weights = tmp_path / "yolo.pt"
    weights.touch()
    settings = Settings(
        _env_file=None, tracking_yolo_model=weights, tracking_reid_model=tmp_path / "reid.pth", tracking_classes=[0]
    )
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    from src.data import privacy_worker

    monkeypatch.setattr(privacy_worker, "blur_image_for_storage", lambda *_: None)
    encoder = FixedEncoder()
    monkeypatch.setattr(pipeline, "OSNetAINEncoder", lambda *args, **kwargs: encoder)
    monkeypatch.setattr(pipeline, "OpenVINOOSNetAINEncoder", lambda *args, **kwargs: encoder)

    class Detector:
        names = pipeline.CLASS_NAMES

        def __init__(self, _model):
            pass

        def predict(self, frame, **kwargs):
            assert kwargs["classes"] == [0]
            data = np.array([[10, 10, 60, 120, 0.9, 0]], dtype=np.float32)
            return [SimpleNamespace(boxes=Boxes(data, frame.shape[:2]))]

    monkeypatch.setattr(pipeline, "YOLO", Detector)
    repository = WorkspaceRepository(root)
    asset = WorkspaceAsset(
        asset_id="asset-test",
        title="duplicate-name.avi",
        original_path=source.relative_to(root).as_posix(),
        playback_path=source.relative_to(root).as_posix(),
        width=192,
        height=128,
        duration_ms=3600,
        source_camera_id=None,
        source_video_id=None,
        processing_status="pending",
    )
    repository.add_asset(asset)
    return repository, asset, source, settings


def test_importable_adapter_uses_v3_and_preserves_frame_time_and_identity(upload):
    repository, asset, source, settings = upload
    result = track_workspace_video(
        source,
        repository.data_root,
        asset_id=asset.asset_id,
        camera_id="camera-a",
        video_id=asset.asset_id,
        model=settings.tracking_yolo_model,
        reid_model=settings.tracking_reid_model,
        reid_enabled=True,
        classes=[0],
    )
    assert len(result.tracks) == 1 and len(result.frames) == 3
    track = result.tracks[0]
    assert track["tracker_backend"] == "botsort_osnet_ain"
    assert track["end_time"] == 3.4
    assert track["analysis_fps"] == 5 and track["source_fps"] == 10
    assert all(frame["global_id"] == track["global_id"] for frame in result.frames)
    assert all((result.output_root / frame["frame_path"]).is_file() for frame in result.frames)
    assert all(frame["frame_path"].startswith("frames/persons/") for frame in result.frames)
    assert (result.output_root / "frames/vehicles").is_dir()
    assert (result.output_root / "tracks/vehicles").is_dir()
    assert (result.output_root / "tracks/persons").is_dir()
    assert not any((result.output_root / "tracks").rglob("*.jpg"))
    boxes = [json.loads(line) for line in result.boxes_path.read_text().splitlines()]
    assert len(boxes) == 18
    assert all(box["timestamp"] == round((box["frame_id"] - 1) / 10, 3) for box in boxes)
    assert all(box["track_id"] == track["track_id"] for box in boxes)


def test_upload_v3_reaches_vlm_and_index_without_overwriting_other_videos(upload, monkeypatch):
    repository, asset, _, _ = upload
    attributes_path = repository.data_root / "attributes" / "workspace_attributes.auto.json"
    boxes_path = repository.data_root / "tracking" / "workspace_3videos" / "boxes.jsonl"
    other = {"track_id": "existing", "video_id": "another-video"}
    ingestion._replace_json_source(attributes_path, [other], "another-video")
    ingestion._replace_json_source(boxes_path, [other], "another-video", jsonl=True)
    captured = []
    events = []

    def vlm(crops, sample_ids):
        assert len(crops) == len(sample_ids) == 3
        assert all(crop.is_file() for crop in crops)
        assert repository.load().assets[0].processing_status == "processing"
        events.append(("vlm", crops))
        return {"attributes": {"upper_clothing": {"present": True, "colors": ["white"]}}}, "Áo trắng"

    from src.data import privacy_worker

    monkeypatch.setattr(
        privacy_worker,
        "blur_image_for_storage",
        lambda crop, _root: events.append(("blur", crop)),
    )

    monkeypatch.setattr(ingestion, "_call_vlm", vlm)
    monkeypatch.setattr(
        ingestion,
        "get_qdrant_service",
        lambda: SimpleNamespace(
            replace_video_tracks=lambda camera, video, entries: captured.append((camera, video, entries)),
        ),
    )
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    current = repository.load().assets[0]
    assert current.processing_status == "indexed_mock" and current.processing_error is None
    assert current.source_video_id == asset.asset_id  # Not the duplicate filename.
    assert len(captured) == 1
    entry = captured[0][2][0]
    assert entry["tracking_version"] == "3.0" and entry["global_id"]
    assert entry["start_ms"] == 0 and entry["end_ms"] == 3400
    assert len(entry["evidence"]) == len(entry["crop_paths"]) == 1
    retained_crop = repository.data_root / entry["evidence"][0]["image_path"]
    assert retained_crop.is_file()
    assert events[0][0] == "vlm" and len(events[0][1]) == 3
    assert events[1] == ("blur", retained_crop)
    assert sum(crop.is_file() for crop in events[0][1]) == 1
    assert entry["attributes"]["upper_clothing"]["evidence_ids"] == [entry["evidence"][0]["sample_id"]]
    assert all(e["bbox_xyxy"] == [10, 10, 60, 120] for e in entry["evidence"])
    attributes = json.loads(attributes_path.read_text(encoding="utf-8"))
    boxes = [json.loads(line) for line in boxes_path.read_text().splitlines()]
    assert other in attributes and other in boxes
    assert all(box["track_id"] == entry["track_id"] for box in boxes if box["video_id"] == asset.asset_id)
    # Re-ingestion replaces source records and keeps source IDs stable.
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    attributes = json.loads(attributes_path.read_text(encoding="utf-8"))
    assert len(attributes) == 2
    assert captured[1][1] == captured[0][1]
    assert attributes[-1]["track_id"] != entry["track_id"]
    assert [event[0] for event in events] == ["vlm", "blur", "vlm", "blur"]


@pytest.mark.parametrize("failure", ["tracking", "index"])
def test_failed_job_is_persisted_and_readable_after_reload(upload, monkeypatch, failure):
    repository, asset, _, _ = upload

    def fail(*args, **kwargs):
        raise RuntimeError("missing dependency or indexing unavailable")

    if failure == "tracking":
        monkeypatch.setattr(ingestion, "track_workspace_video", fail)
    else:
        monkeypatch.setattr(ingestion, "_call_vlm", lambda *args: ({"attributes": {}}, "person"))
        monkeypatch.setattr(ingestion, "get_qdrant_service", lambda: SimpleNamespace(replace_video_tracks=fail))
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    asset = WorkspaceRepository(repository.data_root).load().assets[0]
    assert asset.processing_status == "failed" and asset.processing_error


def test_vlm_failure_stops_before_indexing_with_a_visible_error(upload, monkeypatch):
    repository, asset, _, _ = upload

    def fail(*args):
        raise TimeoutError("VLM offline")

    captured = []
    monkeypatch.setattr(ingestion, "_call_vlm", fail)
    monkeypatch.setattr(
        ingestion,
        "get_qdrant_service",
        lambda: SimpleNamespace(
            replace_video_tracks=lambda *args: captured.extend(args[2]),
        ),
    )
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    assert repository.load().assets[0].processing_status == "failed"
    assert repository.load().assets[0].processing_error == "VLM offline"
    assert captured == []


def test_qdrant_replacement_cleans_only_obsolete_source_tracks():
    service = QdrantHybridSearchService.__new__(QdrantHybridSearchService)
    service.client = QdrantClient(":memory:")
    service.collection_name = "replace-tracks"
    service.client.create_collection(
        service.collection_name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    try:
        payloads = [
            {"camera_id": "a", "video_id": "v", "track_id": "old"},
            {"camera_id": "a", "video_id": "v", "track_id": "new"},
            {"camera_id": "b", "video_id": "v", "track_id": "other-camera"},
            {"camera_id": "a", "video_id": "other", "track_id": "other-video"},
        ]
        service.client.upsert(
            service.collection_name,
            [models.PointStruct(id=i, vector=[1.0, 0.0], payload=payload) for i, payload in enumerate(payloads)],
        )
        service.index_tracks = lambda tracks: len(tracks)
        assert service.replace_video_tracks("a", "v", [payloads[1]]) == 1
        points, _ = service.client.scroll(service.collection_name)
        assert {point.payload["track_id"] for point in points} == {"new", "other-camera", "other-video"}
        service.replace_video_tracks("a", "v", [])
        points, _ = service.client.scroll(service.collection_name)
        assert {point.payload["track_id"] for point in points} == {"other-camera", "other-video"}
    finally:
        service.client.close()


@pytest.mark.parametrize("kind", ["person", "vehicle"])
def test_qdrant_branch_replacement_never_deletes_the_other_object_type(kind):
    service = QdrantHybridSearchService.__new__(QdrantHybridSearchService)
    service.client = QdrantClient(":memory:")
    service.collection_name = "branch-tracks"
    service.client.create_collection(service.collection_name,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    try:
        records = [{"camera_id": "a", "video_id": "v", "track_id": "old-person"},
                   {"camera_id": "a", "video_id": "v", "track_id": "new-person", "object_type": "person"},
                   {"camera_id": "a", "video_id": "v", "track_id": "old-vehicle", "object_type": "vehicle"},
                   {"camera_id": "a", "video_id": "v", "track_id": "new-vehicle", "object_type": "vehicle"}]
        service.client.upsert(service.collection_name,
            [models.PointStruct(id=i, vector=[1., 0.], payload=record) for i, record in enumerate(records)])
        service.index_tracks = lambda entries: len(entries)
        retained = records[1] if kind == "person" else records[3]
        service.replace_video_tracks("a", "v", [retained], object_type=kind)
        points, _ = service.client.scroll(service.collection_name)
        expected = {"new-person", "old-vehicle", "new-vehicle"} if kind == "person" else {"old-person", "new-person", "new-vehicle"}
        assert {point.payload["track_id"] for point in points} == expected
        service.replace_video_tracks("a", "v", [], object_type=kind)
        points, _ = service.client.scroll(service.collection_name)
        assert {point.payload.get("object_type", "person") for point in points} == ({"vehicle"} if kind == "person" else {"person"})
    finally:
        service.client.close()


def test_vlm_configuration_uses_settings_injected_by_docker(monkeypatch):
    settings = Settings(
        _env_file=None, vlm_endpoint_url="http://host.docker.internal:1234/v1/chat/completions", vlm_model="custom"
    )
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    assert ingestion._get_vlm_config() == (settings.vlm_endpoint_url, "custom", "openai")


@pytest.mark.parametrize("jsonl", [False, True])
def test_record_replacement_preserves_same_video_id_in_another_camera(tmp_path, jsonl):
    path = tmp_path / "records.json"
    old = {"camera_id": "a", "video_id": "legacy-title", "track_id": "old"}
    other = {"camera_id": "b", "video_id": "legacy-title", "track_id": "other"}
    new = {"camera_id": "a", "video_id": "legacy-title", "track_id": "new"}
    ingestion._replace_json_source(path, [old, other], "legacy-title", jsonl=jsonl)
    ingestion._replace_json_source(path, [new], "legacy-title", camera_id="a", jsonl=jsonl)
    raw = path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines()] if jsonl else json.loads(raw)
    assert records == [other, new]
