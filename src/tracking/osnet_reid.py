"""OSNet-AIN person embeddings and appearance-aware, within-video association."""

from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.stracks import parse_bboxes

if __package__:
    from .download_osnet_ain import DEFAULT_WEIGHTS, MODEL_SHA256, sha256_file
else:
    from download_osnet_ain import DEFAULT_WEIGHTS, MODEL_SHA256, sha256_file


def unit_feature(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if vector.ndim != 1 or not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("ReID feature must be a finite, nonzero vector")
    return vector / norm


class OSNetAINEncoder:
    """Use real ReID weights, RGB 256x128, ImageNet normalization, L2 features."""

    def __init__(
        self, weights=DEFAULT_WEIGHTS, device="cpu", batch_size=32, min_width=24, min_height=64, min_conf=0.35
    ):
        if not weights.is_file():
            raise FileNotFoundError("OSNet-AIN weights missing. Run: python -m src.tracking.download_osnet_ain")
        if weights.resolve() == DEFAULT_WEIGHTS.resolve() and sha256_file(weights) != MODEL_SHA256:
            raise ValueError("Default OSNet-AIN weights do not match the pinned checksum")
        if __package__:
            from .vendor.osnet_ain import osnet_ain_x1_0
        else:
            from vendor.osnet_ain import osnet_ain_x1_0
        self.model = osnet_ain_x1_0(num_classes=1, pretrained=False)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        state = {key: value for key, value in state.items() if not key.startswith("classifier.")}
        incompatible = self.model.load_state_dict(state, strict=False)
        missing = [key for key in incompatible.missing_keys if not key.startswith("classifier.")]
        if missing or incompatible.unexpected_keys:
            raise ValueError(
                f"Weights are not a compatible OSNet-AIN x1.0 backbone: {missing}, {incompatible.unexpected_keys}"
            )
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        self.min_width, self.min_height, self.min_conf = min_width, min_height, min_conf
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        self.sha256 = sha256_file(weights)

    @torch.inference_mode()
    def encode_boxes(self, frame, boxes, confidences) -> list:
        features = [None] * len(boxes)
        prepared, indices = [], []
        height, width = frame.shape[:2]
        for index, (box, confidence) in enumerate(zip(boxes, confidences, strict=True)):
            if confidence < self.min_conf or not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = [
                max(0, min(limit, round(float(value))))
                for value, limit in zip(box, (width, height, width, height), strict=True)
            ]
            if x2 - x1 < self.min_width or y2 - y1 < self.min_height:
                continue
            rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            prepared.append(((resized - self.mean) / self.std).transpose(2, 0, 1))
            indices.append(index)
        for start in range(0, len(prepared), self.batch_size):
            batch = np.ascontiguousarray(np.stack(prepared[start : start + self.batch_size]), dtype=np.float32)
            output = self.infer_batch(batch)
            for index, vector in zip(indices[start : start + self.batch_size], output, strict=True):
                features[index] = unit_feature(vector)
        return features

    def infer_batch(self, batch):
        tensor = torch.from_numpy(batch).to(self.device)
        return self.model(tensor).float().cpu().numpy()

    def close(self):
        self.model = None


class OpenVINOOSNetAINEncoder(OSNetAINEncoder):
    """One FP32 compiled model per video; no global or on-disk inference cache."""

    def __init__(self, model_path, threads=2, batch_size=32, min_conf=0.35):
        import json
        from pathlib import Path

        import openvino as ov

        model_path = Path(model_path)
        metadata_path = model_path.with_suffix(".json")
        if not model_path.is_file() or not model_path.with_suffix(".bin").is_file() or not metadata_path.is_file():
            raise FileNotFoundError("OSNet OpenVINO model missing. Run python -m src.tracking.export_osnet_openvino")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("precision") != "FP32" or metadata.get("preprocessing") != "RGB_ImageNet_256x128":
            raise ValueError("Unexpected OSNet OpenVINO preprocessing or precision")
        for suffix in ("xml", "bin"):
            if sha256_file(model_path.with_suffix(f".{suffix}")) != metadata["files"][suffix]:
                raise ValueError(f"OSNet OpenVINO {suffix} checksum mismatch")
        self.sha256 = metadata["source_sha256"]
        self.batch_size, self.min_width, self.min_height, self.min_conf = batch_size, 24, 64, min_conf
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        self.core = ov.Core()
        self.compiled = self.core.compile_model(str(model_path), "CPU", {
            "PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads,
            "INFERENCE_PRECISION_HINT": "f32", "CACHE_DIR": "",
        })
        self.request = self.compiled.create_infer_request()
        self.input_port, self.output_port = self.compiled.input(0), self.compiled.output(0)

    def infer_batch(self, batch):
        if self.request is None:
            raise RuntimeError("OSNet video session is closed")
        output = self.request.infer({self.input_port: batch})[self.output_port]
        output = np.array(output, dtype=np.float32, copy=True)
        if output.shape != (len(batch), 512) or not np.isfinite(output).all():
            raise ValueError("Invalid OSNet OpenVINO embeddings")
        return output

    def close(self):
        self.request = self.input_port = self.output_port = None
        self.compiled = self.core = None


def tracker_config(buffer_frames=90) -> SimpleNamespace:
    return SimpleNamespace(
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        track_buffer=buffer_frames,
        match_thresh=0.8,
        fuse_score=True,
        gmc_method="none",
        proximity_thresh=0.1,
        appearance_thresh=0.8,
        with_reid=False,
        model="auto",
    )


class OSNetPersonTracker(BOTSORT):
    """BoT-SORT motion/lifecycle with OSNet appearance gating in primary association.

    Low-confidence rescue remains ByteTrack-style IoU. Appearance cannot recover
    an undetected object; only observed detections are exported.
    """

    def __init__(self, encoder, buffer_frames=90, min_similarity=0.7, max_motion_distance=3.0):
        super().__init__(tracker_config(buffer_frames))  # Do not build Ultralytics' default YOLO encoder.
        self.osnet = encoder
        self.min_similarity = min_similarity
        self.max_motion_distance = max_motion_distance
        self.observation_features = {}

    def update(self, results, img=None, **kwargs):
        self.observation_features = {}
        return super().update(results, img=img, **kwargs)

    def init_track(self, results, img=None):
        if len(results) == 0:
            return []
        features = self.osnet.encode_boxes(img, results.xyxy, results.conf)
        for box, feature in zip(results.xyxy, features, strict=True):
            self.observation_features[tuple(float(value) for value in box)] = feature
        return [
            BOTrack(box, score, cls, feature)
            for box, score, cls, feature in zip(parse_bboxes(results), results.conf, results.cls, features, strict=True)
        ]

    def get_dists(self, tracks, detections):
        distances = matching.iou_distance(tracks, detections)
        costs = matching.fuse_score(distances, detections)
        for i, track in enumerate(tracks):
            for j, detection in enumerate(detections):
                if track.smooth_feat is None or detection.curr_feat is None:
                    continue  # Motion-only association when a reliable crop is unavailable.
                similarity = float(np.dot(track.smooth_feat, detection.curr_feat))
                if similarity < self.min_similarity:
                    costs[i, j] = 1.0  # Appearance can veto an otherwise good IoU match.
                    continue
                left, right = track.xyxy, detection.xyxy
                centers = np.linalg.norm((left[:2] + left[2:] - right[:2] - right[2:]) / 2)
                scale = max(1.0, np.sqrt(max(np.prod(left[2:] - left[:2]), np.prod(right[2:] - right[:2]))))
                nearby = centers / scale <= self.max_motion_distance
                # Lost tracks may return without overlap, but must pass appearance and displacement gates.
                if nearby and (track.state == TrackState.Lost or distances[i, j] <= 0.9):
                    costs[i, j] = 0.6 * (1 - similarity) + 0.4 * distances[i, j]
                elif not nearby:
                    costs[i, j] = 1.0
        return costs
