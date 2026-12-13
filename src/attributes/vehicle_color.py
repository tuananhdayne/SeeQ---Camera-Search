"""Pinned Intel vehicle color classifier; never calls a VLM or changes YOLO class."""

import hashlib
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.attributes.vehicle import normalize_vehicle, unknown_vehicle
from src.config import get_settings

MODEL_NAME = "vehicle-attributes-recognition-barrier-0042"
MODEL_ROOT = Path(__file__).resolve().parents[2] / "data" / "models" / MODEL_NAME
MODEL_XML = MODEL_ROOT / f"{MODEL_NAME}.xml"
MODEL_BASE_URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/"
    f"{MODEL_NAME}/FP32/"
)
# SHA-384 and exact lengths from Intel's Open Model Zoo model.yml.
MODEL_FILES = {
    "xml": (65883, "918218981e6267a3449c7084cabe5c7c45bdb20b9e8be56c81c5b0cb34870c5baa690753c281533fbffcfc4fad154191"),
    "bin": (44709480, "681619d583487afc2f3d7f984f86a789d1bc531e811e4c55eb428758c8d4f1f8157567cc4afa6e20cae117266c11f024"),
}
COLORS = ("white", "gray", "yellow", "red", "green", "blue", "black")
# The network exposes a standalone seven-way color head.  Keep the detector's
# class authoritative, but allow that color head to inspect every vehicle crop
# routed by the project, including bicycles and motorcycles.
SUPPORTED_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}


def check_model_file(path: Path, extension: str) -> None:
    size, digest = MODEL_FILES[extension]
    if not path.is_file():
        raise FileNotFoundError(f"Vehicle color weights missing: {path}; run python -m src.attributes.download_vehicle_color")
    if path.stat().st_size != size or hashlib.sha384(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Vehicle color model checksum mismatch: {path}")


class VehicleColorClassifier:
    def __init__(self, model_xml: Path, threads: int):
        from openvino import Core

        model_xml = Path(model_xml)
        check_model_file(model_xml, "xml")
        check_model_file(model_xml.with_suffix(".bin"), "bin")
        self.model = Core().compile_model(
            str(model_xml), "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads}
        )
        self.output = self.model.output("color")
        self.request = self.model.create_infer_request()
        self.lock = threading.Lock()

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        # Intel's graph expects raw BGR pixels, NCHW, resized without letterboxing.
        resized = cv2.resize(bgr, (72, 72), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
        with self.lock:
            result = self.request.infer({self.model.input(0): tensor})[self.output]
            probabilities = np.asarray(result, dtype=np.float64).reshape(-1).copy()
        if probabilities.shape != (7,) or not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("Invalid vehicle color probabilities")
        if not np.isclose(probabilities.sum(), 1, atol=1e-3):
            raise ValueError("Vehicle color output is not a probability distribution")
        return probabilities


@lru_cache(maxsize=2)
def get_classifier(model_xml: str, threads: int) -> VehicleColorClassifier:
    return VehicleColorClassifier(Path(model_xml), threads)


def classify_vehicle(crop_paths: list[Path], sample_ids: list[str], *, object_class: str,
                     quality_scores: list[float]) -> tuple[dict, str]:
    """Aggregate up to three original crops; unsupported/ambiguous colors stay null."""
    if not crop_paths or len(crop_paths) != len(sample_ids) or len(crop_paths) != len(quality_scores):
        raise ValueError("Vehicle crops, evidence IDs and quality scores must have the same nonzero length")
    if len(set(sample_ids)) != len(sample_ids) or any(not sid.strip() for sid in sample_ids):
        raise ValueError("Vehicle sample IDs must be nonblank and unique")
    weights = np.asarray(quality_scores, dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid crop quality weights")
    settings = get_settings()
    attributes = unknown_vehicle(object_class)
    # Visibility is a detector observation, not an attribute inferred by this classifier.
    attributes["object_visible"] = {"value": True, "evidence_ids": sample_ids}
    diagnostics = {"model": MODEL_NAME, "status": "unsupported_class", "samples": []}
    started = time.perf_counter()
    predictions, selected_weights, selected_ids = [], [], []
    if object_class in SUPPORTED_CLASSES:
        classifier = None
        for path, sample_id, weight in zip(crop_paths[:3], sample_ids[:3], weights[:3], strict=True):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable vehicle crop: {path}")
            if image.shape[1] < 72:
                diagnostics["samples"].append({"sample_id": sample_id, "status": "too_small"})
                continue
            if classifier is None:
                classifier = get_classifier(str(settings.vehicle_color_model.resolve()), settings.vehicle_color_threads)
            inference_start = time.perf_counter()
            probabilities = classifier.predict(image)
            predictions.append(probabilities)
            selected_weights.append(max(float(weight), 1e-6))
            selected_ids.append(sample_id)
            diagnostics["samples"].append({
                "sample_id": sample_id, "status": "ok",
                "probabilities": dict(zip(COLORS, probabilities.tolist(), strict=True)),
                "inference_seconds": time.perf_counter() - inference_start,
            })
        diagnostics["status"] = "insufficient_evidence"
        if predictions:
            scores = np.average(np.stack(predictions), axis=0, weights=selected_weights)
            winner = int(scores.argmax())
            runner_up = float(np.sort(scores)[-2])
            supporting = [
                sid for sid, prediction in zip(selected_ids, predictions, strict=True)
                if int(prediction.argmax()) == winner and prediction[winner] >= settings.vehicle_color_min_confidence
            ]
            diagnostics.update(color=COLORS[winner], score=float(scores[winner]), margin=float(scores[winner] - runner_up))
            if (len(supporting) >= settings.vehicle_color_min_agreement
                    and scores[winner] >= settings.vehicle_color_min_confidence
                    and scores[winner] - runner_up >= settings.vehicle_color_min_margin):
                attributes["color"] = {"value": [COLORS[winner]], "evidence_ids": supporting}
                diagnostics["status"] = "accepted"
            else:
                diagnostics["status"] = "ambiguous"
    normalized = normalize_vehicle({"attributes": attributes}, object_class, sample_ids)
    diagnostics["total_seconds"] = time.perf_counter() - started
    normalized["color_inference"] = diagnostics
    return normalized, normalized["description"]
