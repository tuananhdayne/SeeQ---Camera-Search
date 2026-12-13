"""Class-specific vehicle observations, provenance, and mixed upload integration."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
from ultralytics.engine.results import Boxes

from src.attributes.vehicle import (
    aggregate_vehicle,
    normalize_vehicle,
    unknown_vehicle,
    vehicle_prompt,
    vehicle_response_format,
)
from src.models.search import SearchRecord
from src.models.vehicle import CLASS_BY_ID, CLASS_FIELDS, COMMON_FIELDS, VEHICLE_CLASSES
from src.services.search import auto_ingest_service as ingestion
from src.tracking import YOLOv8_ByteTrack_v3 as pipeline
from tests.test_tracking_workspace import upload as upload


def observations(object_class, sample_ids):
    fields = unknown_vehicle(object_class)
    fields["object_visible"] = {"value": True, "evidence_ids": sample_ids}
    fields["color"] = {"value": ["red"], "evidence_ids": [sample_ids[0]]}
    if "plate_text" in fields:
        fields["plate_text"] = {"value": "51A-123.45", "evidence_ids": [sample_ids[-1]]}
    return {"attributes": fields}


@pytest.mark.parametrize("object_class", VEHICLE_CLASSES.values())
def test_vehicle_class_has_its_own_fields_and_evidence(object_class):
    ids = ["sample_001", "sample_002"]
    raw = observations(object_class, ids)
    normalized = normalize_vehicle(raw, object_class, ids)
    assert set(normalized["vehicle_attributes"]) == set(COMMON_FIELDS) | set(CLASS_FIELDS[object_class])
    assert normalized["vehicle_attributes"]["color"]["evidence_ids"] == [ids[0]]
    assert object_class in vehicle_prompt(object_class)
    if object_class == "bicycle":
        assert "plate_text" not in normalized["vehicle_attributes"]
    else:
        assert normalized["vehicle_attributes"]["plate_text"]["value"] == "51A-123.45"


@pytest.mark.parametrize("object_class", VEHICLE_CLASSES.values())
def test_vehicle_response_schema_limits_fields_and_sample_ids(object_class):
    fmt = vehicle_response_format(object_class, ["sample_001"])
    fields = fmt["json_schema"]["schema"]["properties"]["attributes"]["properties"]
    assert set(fields) == set(COMMON_FIELDS) | set(CLASS_FIELDS[object_class])
    references = fmt["json_schema"]["schema"]["properties"]["evidence_ids"]["properties"]
    assert references["color"]["items"]["enum"] == ["sample_001"]
    if object_class == "car":
        assert "sedan" in fields["body_style"]["enum"]


def test_vehicle_color_aliases_and_unknown_text_are_conservative():
    raw = observations("car", ["sample_001"])
    raw["attributes"]["color"]["value"] = ["silver", "grey"]
    raw["attributes"]["plate_text"] = {"value": "unclear", "evidence_ids": ["sample_001"]}
    result = normalize_vehicle(raw, "car", ["sample_001"])["vehicle_attributes"]
    assert result["color"]["value"] == ["gray"]
    assert result["plate_text"] == {"value": None, "evidence_ids": []}


def test_compact_vehicle_output_retains_per_property_evidence():
    nested = observations("car", ["sample_001", "sample_002"])["attributes"]
    raw = {
        "attributes": {name: item["value"] for name, item in nested.items()},
        "evidence_ids": {name: item["evidence_ids"] for name, item in nested.items()},
    }
    assert normalize_vehicle(raw, "car", ["sample_001", "sample_002"])["vehicle_attributes"] == nested


def test_single_image_vehicle_output_and_conflicting_crops_preserve_provenance():
    first = observations("car", ["sample_001"])["attributes"]
    second = observations("car", ["sample_002"])["attributes"]
    second["color"]["value"] = ["white"]
    second["plate_text"]["value"] = "another-plate"
    first = normalize_vehicle(
        {"attributes": {key: item["value"] for key, item in first.items()}}, "car", ["sample_001"]
    )
    second = normalize_vehicle(
        {"attributes": {key: item["value"] for key, item in second.items()}}, "car", ["sample_002"]
    )
    merged = aggregate_vehicle([first, second], "car")["vehicle_attributes"]
    assert merged["color"] == {"value": None, "evidence_ids": []}
    assert merged["plate_text"] == {"value": None, "evidence_ids": []}
    assert merged["object_visible"]["evidence_ids"] == ["sample_001", "sample_002"]


def test_vehicle_cannot_call_vlm(monkeypatch):
    monkeypatch.setattr(ingestion.urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("Vehicle called HTTP VLM"))
    with pytest.raises(ValueError, match="only available for people"):
        ingestion._call_vlm([], [], object_class="car")


@pytest.mark.parametrize(
    "error", ["foreign_evidence", "missing_evidence", "wrong_fields", "wrong_subtype", "absent_vehicle"]
)
def test_vehicle_vlm_cannot_invent_fields_or_evidence(error):
    raw = observations("car", ["sample_001"])
    if error == "foreign_evidence":
        raw["attributes"]["color"]["evidence_ids"] = ["not-sent"]
    elif error == "missing_evidence":
        raw["attributes"]["color"]["evidence_ids"] = []
    elif error == "wrong_fields":
        raw["attributes"]["hat"] = {"value": False, "evidence_ids": ["sample_001"]}
    elif error == "wrong_subtype":
        raw["attributes"]["body_style"] = {"value": "guessed-brand", "evidence_ids": ["sample_001"]}
    else:
        raw["attributes"]["object_visible"]["value"] = False
    with pytest.raises((ValueError, ValidationError)):
        normalize_vehicle(raw, "car", ["sample_001"])


@pytest.mark.parametrize("reid_enabled", [False, True])
def test_mixed_upload_tracks_all_classes_with_optional_person_reid(upload, monkeypatch, reid_enabled):
    repository, asset, _, settings = upload
    settings.tracking_classes = list(CLASS_BY_ID)
    settings.tracking_reid_enabled = reid_enabled
    encoded = []

    class Encoder:
        sha256 = "fake-model"

        def encode_boxes(self, frame, boxes, confidences):
            encoded.append(len(boxes))
            return [np.array([1, 0], dtype=np.float32) for _ in boxes]

    monkeypatch.setattr(pipeline, "OSNetAINEncoder", lambda *args, **kwargs: Encoder())
    monkeypatch.setattr(pipeline, "OpenVINOOSNetAINEncoder", lambda *args, **kwargs: Encoder())

    class Detector:
        names = CLASS_BY_ID

        def __init__(self, _model):
            pass

        def predict(self, frame, **kwargs):
            assert kwargs["classes"] == list(CLASS_BY_ID)
            data = np.array(
                [[10, 10, 60, 120, 0.9, 0], *[[70, 20, 180, 100, 0.9, cls] for cls in VEHICLE_CLASSES]],
                dtype=np.float32,
            )
            return [SimpleNamespace(boxes=Boxes(data, frame.shape[:2]))]

    monkeypatch.setattr(pipeline, "YOLO", Detector)
    called, color_calls, indexed = [], [], []

    def vlm(crops, sample_ids, *, object_class="person"):
        called.append(object_class)
        assert len(crops) == 3 and all(crop.is_file() for crop in crops)
        assert object_class == "person"
        return {
            "attributes": {"upper_clothing": {"present": True, "colors": ["white"], "evidence_ids": sample_ids}}
        }, "Áo trắng"

    def color(crops, sample_ids, *, object_class, quality_scores):
        color_calls.append(object_class)
        assert len(crops) == len(quality_scores) == 3
        fields = unknown_vehicle(object_class)
        fields["object_visible"] = {"value": True, "evidence_ids": sample_ids}
        fields["color"] = {"value": ["red"], "evidence_ids": sample_ids}
        norm = normalize_vehicle({"attributes": fields}, object_class, sample_ids)
        return norm, norm["description"]

    monkeypatch.setattr(ingestion, "_call_vlm", vlm)
    monkeypatch.setattr(ingestion, "classify_vehicle", color)
    monkeypatch.setattr(
        ingestion,
        "get_qdrant_service",
        lambda: SimpleNamespace(
            replace_video_tracks=lambda camera, video, entries: indexed.extend(entries),
        ),
    )
    ingestion.run_auto_ingestion(asset.asset_id, repository.data_root)
    assert called == ["person"]
    assert set(color_calls) == set(VEHICLE_CLASSES.values())
    assert len(indexed) == 6
    assert len(encoded) == (18 if reid_enabled else 0) and all(count == 1 for count in encoded)
    assert repository.load().assets[0].processing_status == "indexed_mock"
    for entry in indexed:
        group = "persons" if entry["object_type"] == "person" else "vehicles"
        assert all(f"/frames/{group}/" in path for path in entry["crop_paths"])
        assert all(f"/frames/{group}/" in evidence["image_path"] for evidence in entry["evidence"])
        assert all((repository.data_root / evidence["image_path"]).is_file() for evidence in entry["evidence"])
    vehicles = [entry for entry in indexed if entry["object_type"] == "vehicle"]
    assert len(vehicles) == 5 and all(entry["global_id"] is None for entry in vehicles)
    assert {entry["detector_class_id"] for entry in vehicles} == set(VEHICLE_CLASSES)
    for entry in vehicles:
        assert set(entry["vehicle_attributes"]) == set(COMMON_FIELDS) | set(CLASS_FIELDS[entry["object_class"]])
        assert all(attribute["present"] is None for attribute in entry["attributes"].values())
    path = repository.data_root / "attributes/workspace_attributes.auto.json"
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 6
    cam_files = list((repository.data_root / "attributes" / "cameras").glob("*.json"))
    assert len(cam_files) == 1
    assert len(json.loads(cam_files[0].read_text(encoding="utf-8"))) == 6


def test_vehicle_record_cannot_change_detector_class():
    with pytest.raises(ValidationError):
        SearchRecord.model_validate(
            {
                "schema_version": "1.0",
                "camera_id": "cam",
                "video_id": "video",
                "run_id": "run",
                "track_id": "track",
                "object_type": "vehicle",
                "object_class": "car",
                "detector_class_id": 7,
                "start_ms": 0,
                "end_ms": 1,
                "vehicle_attributes": unknown_vehicle("car"),
                "attributes": {
                    field: {"present": None, "colors": None, "evidence_ids": []}
                    for field in ["hat", "upper_clothing", "lower_clothing", "handbag", "backpack"]
                },
                "description": None,
                "evidence": [],
            }
        )
