"""Color evidence, abstention, CPU input contract and no-VLM vehicle routing."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.attributes import vehicle_color as color
from src.config import Settings


@pytest.fixture
def crops(tmp_path, monkeypatch):
    settings = Settings(_env_file=None)
    monkeypatch.setattr(color, "get_settings", lambda: settings)
    paths = []
    for index in range(3):
        path = tmp_path / f"crop{index}.jpg"
        assert cv2.imwrite(str(path), np.full((100, 180, 3), (0, 0, 255), dtype=np.uint8))
        paths.append(path)
    return paths, ["sample_001", "sample_002", "sample_003"], settings


def install_predictions(monkeypatch, predictions):
    iterator = iter(np.asarray(predictions, dtype=float))
    monkeypatch.setattr(color, "get_classifier", lambda *args: SimpleNamespace(predict=lambda image: next(iterator)))


def test_weighted_color_only_cites_supporting_frames(crops, monkeypatch):
    paths, ids, _ = crops
    install_predictions(monkeypatch, [
        [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01],
        [0.94, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    ])
    norm, description = color.classify_vehicle(paths, ids, object_class="car", quality_scores=[1, 1, 0.1])
    assert norm["vehicle_attributes"]["color"] == {"value": ["red"], "evidence_ids": ids[:2]}
    assert description == "Ô tô màu đỏ."
    assert all(item["value"] is None for field, item in norm["vehicle_attributes"].items()
               if field not in {"color", "object_visible"})


def test_disagreeing_frames_remain_unknown(crops, monkeypatch):
    paths, ids, _ = crops
    install_predictions(monkeypatch, [
        [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01],
        [0.94, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.94, 0.01],
    ])
    norm, _ = color.classify_vehicle(paths, ids, object_class="car", quality_scores=[1, 1, 1])
    assert norm["vehicle_attributes"]["color"] == {"value": None, "evidence_ids": []}
    assert norm["color_inference"]["status"] == "ambiguous"


@pytest.mark.parametrize(
    ("object_class", "label"),
    [("motorcycle", "Xe máy"), ("bicycle", "Xe đạp")],
)
def test_two_wheelers_run_color_model(crops, monkeypatch, object_class, label):
    paths, ids, _ = crops
    install_predictions(monkeypatch, [
        [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01],
    ])
    norm, description = color.classify_vehicle(
        paths, ids, object_class=object_class, quality_scores=[1, 1, 1]
    )
    assert norm["vehicle_attributes"]["object_visible"]["value"] is True
    assert norm["vehicle_attributes"]["color"] == {"value": ["red"], "evidence_ids": ids}
    assert norm["color_inference"]["status"] == "accepted"
    assert description == f"{label} màu đỏ."


def test_small_crops_do_not_load_color_model(crops, monkeypatch):
    paths, ids, _ = crops
    for path in paths:
        cv2.imwrite(str(path), np.ones((100, 60, 3), dtype=np.uint8))
    monkeypatch.setattr(color, "get_classifier", lambda *args: pytest.fail("Small crop loaded the model"))
    norm, _ = color.classify_vehicle(paths, ids, object_class="car", quality_scores=[1, 1, 1])
    assert norm["vehicle_attributes"]["color"]["value"] is None


def test_model_predict_uses_bgr_nchw_without_normalization():
    classifier = object.__new__(color.VehicleColorClassifier)
    import threading
    classifier.lock = threading.Lock()
    classifier.output = "color"
    classifier.model = SimpleNamespace(input=lambda index: "input")

    def infer(values):
        tensor = values["input"]
        assert tensor.shape == (1, 3, 72, 72)
        assert tensor.dtype == np.float32
        assert tensor[0, :, 0, 0].tolist() == [10, 20, 30]
        return {"color": np.array([0, 0, 0, 1, 0, 0, 0])}

    classifier.request = SimpleNamespace(infer=infer)
    assert classifier.predict(np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)).argmax() == 3


def test_old_vehicle_budget_env_alias(monkeypatch):
    monkeypatch.setenv("TRACKING_VLM_MAX_VEHICLE_TRACKS", "7")
    assert Settings(_env_file=None).vehicle_color_max_tracks == 7


def test_agent_vehicle_query_filters_exact_class_and_color():
    from qdrant_client import models

    from src.services.qdrant_service import QdrantHybridSearchService, parse_query_intent

    intent = parse_query_intent("Tìm ô tô màu đỏ")
    assert intent == {"object_classes": ["car"], "vehicle_colors": ["red"]}
    service = object.__new__(QdrantHybridSearchService)
    result = service._build_filter(filter_attributes=intent)
    assert result.must == [
        models.FieldCondition(key="object_class", match=models.MatchAny(any=["car"])),
        models.FieldCondition(key="vehicle_attributes.color.value", match=models.MatchAny(any=["red"])),
    ]


def test_artifact_folder_is_short_and_source_ids_remain_distinct():
    from src.tracking.select_frames import track_artifact_name

    source_id = "v3_" + "asset-long-source-" * 12
    assert len(track_artifact_name(source_id)) == 26
    assert track_artifact_name(source_id) != track_artifact_name(source_id + "other")
