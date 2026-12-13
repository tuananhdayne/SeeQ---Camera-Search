"""Importable tracking v3 adapter for person and vehicle search in the upload pipeline.

The engine and selector are shared with the standalone CLI. Cross-camera
sessions remain a separate batch workflow.
"""

import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4


@dataclass(frozen=True)
class TrackingResult:
    output_root: Path
    tracks: list[dict]
    frames: list[dict]

    @property
    def boxes_path(self) -> Path:
        return self.output_root / "metadata" / "boxes.jsonl"


@dataclass
class TrackingOptions:
    """Same person-tracker defaults as v3 CLI, with explicit model paths."""

    model: Path
    reid_model: Path
    device: str = "auto"
    threads: int = 2
    imgsz: int = 640
    conf: float = 0.1
    classes: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 5, 7])
    crop_every: int = 30
    max_frames: int | None = None
    run_id: str = field(default_factory=lambda: f"v3_{uuid4().hex[:12]}")
    reid_batch_size: int = 32
    reid_enabled: bool = False
    reid_backend: str = "openvino"
    reid_openvino_model: Path | None = None
    tracking_fps: float = 5.0
    reid_min_confidence: float = 0.35
    person_buffer: int = 90
    local_similarity: float = 0.7
    max_motion_distance: float = 3.0
    global_similarity: float = 0.85
    ambiguity_margin: float = 0.05
    min_reid_samples: int = 3
    same_camera_gap: float = 10.0
    cross_camera: bool = False
    cross_camera_gap: float = 120.0
    camera_topology: Path | None = None


def track_workspace_video(
    source: Path,
    data_root: Path,
    *,
    asset_id: str,
    camera_id: str,
    video_id: str,
    model: Path,
    reid_model: Path,
    device: str = "auto",
    threads: int = 2,
    reid_batch_size: int = 32,
    reid_enabled: bool = False,
    classes: list[int] | None = None,
    reid_backend: str = "openvino",
    reid_openvino_model: Path | None = None,
    tracking_fps: float = 5.0,
    progress=None,
) -> TrackingResult:
    """Track one uploaded video and select up to three quality crops per object.

    IDs and relative paths are preserved for VLM, Qdrant and video overlays.
    Artifacts are isolated per asset/run, so other uploads cannot overwrite them.
    Model imports are lazy; importing this adapter never initializes a model.
    """
    from src.models.vehicle import CLASS_BY_ID

    from .select_frames import prepare_v3_artifact_directories, read_jsonl
    from .select_frames_v3 import select_run
    from .YOLOv8_ByteTrack_v3 import run_tracking, write_jsonl

    selected_classes = list(classes) if classes is not None else list(CLASS_BY_ID)
    if (
        not selected_classes
        or len(selected_classes) != len(set(selected_classes))
        or not set(selected_classes).issubset(CLASS_BY_ID)
    ):
        raise ValueError("Unsupported or duplicate tracking classes")

    if not asset_id or any(c in asset_id for c in "/\\") or asset_id in {".", ".."}:
        raise ValueError("Unsafe asset_id")
    data_root, source = Path(data_root).resolve(), Path(source).resolve()
    if not source.is_relative_to(data_root):
        raise ValueError("Uploaded source must stay inside data_root")
    options = TrackingOptions(
        model=Path(model),
        reid_model=Path(reid_model),
        device=device,
        threads=threads,
        reid_batch_size=reid_batch_size,
        reid_enabled=reid_enabled,
        classes=selected_classes,
        reid_backend=reid_backend,
        reid_openvino_model=reid_openvino_model,
        tracking_fps=tracking_fps,
    )
    output = data_root / "tracking_v3" / "workspace" / asset_id / options.run_id
    if progress is not None:
        checkpoint = progress.read()["checkpoint"]
        if checkpoint.get("tracking_root") and progress.completed("tracking"):
            output = (data_root / checkpoint["tracking_root"]).resolve()
            if not output.is_relative_to(data_root / "tracking_v3/workspace" / asset_id):
                raise ValueError("Invalid tracking checkpoint path")
            run = json.loads((output / "metadata/run.json").read_text(encoding="utf-8"))
            if run["status"] != "complete":
                raise ValueError("Incomplete tracking checkpoint")
        else:
            progress.checkpoint(tracking_root=output.relative_to(data_root).as_posix())
    record = {
        "camera_id": camera_id,
        "video_id": video_id,
        "path": source.name,
        "metadata_source": "workspace_upload",
    }
    selection = SimpleNamespace(
        max_frames=3,
        min_width=48,
        person_min_height=96,
        vehicle_min_height=48,
        min_area_ratio=0.005,
        min_candidates=5,
        min_gap=12,
    )
    try:
        if progress is None:
            tracks = run_tracking([(record, source)], source.parent, output, options)
            frames = select_run(output, selection, source.parent)
        else:
            if progress.completed("tracking"):
                tracks = read_jsonl(output / "metadata/tracks.jsonl")
            else:
                with progress.stage("tracking"):
                    operation = "Loading detector and ReID" if reid_enabled else "Loading detector"
                    progress.update("tracking", None, {"operation": operation}, force=True)
                    tracks = run_tracking([(record, source)], source.parent, output, options,
                                          progress=lambda percent, metrics: progress.update("tracking", percent, metrics,
                                              force=percent is not None and percent >= 99))
                    counts = Counter(track["object_type"] for track in tracks)
                    progress.update("tracking", 99, {"persons": counts["person"], "vehicles": counts["vehicle"],
                                                      "tracks": len(tracks)}, force=True)
            if progress.completed("selection"):
                frames = read_jsonl(output / "metadata/frames.jsonl")
            else:
                with progress.stage("selection"):
                    frames = select_run(output, selection, source.parent,
                                        progress=lambda percent, metrics: progress.update("selection", percent, metrics, force=percent >= 99))
                    chosen_ids = {frame["track_id"] for frame in frames}
                    counts = Counter(track["object_type"] for track in tracks if track["track_id"] in chosen_ids)
                    progress.update("selection", 99, {"selected_crops": len(frames), "persons": counts["person"],
                                                       "vehicles": counts["vehicle"]}, force=True)
    finally:
        # The selector's single representative crop replaces the tracker's raw periodic crops.
        intermediate_crops = output / "tracks"
        if intermediate_crops.exists():
            shutil.rmtree(intermediate_crops)
        if output.is_dir():
            prepare_v3_artifact_directories(output)
    for track in tracks:
        track.pop("representative_crop", None)
    for filename, field_name in (("tracks.jsonl", "representative_crop"), ("boxes.jsonl", "crop_path")):
        metadata_path = output / "metadata" / filename
        records = read_jsonl(metadata_path)
        if any(field_name in item for item in records):
            for item in records:
                item.pop(field_name, None)
            write_jsonl(metadata_path, records)
    return TrackingResult(output, tracks, frames)
