"""Isolated v3: YOLO detections, OSNet-AIN person tracking, ByteTrack vehicles, identity linking."""

# ruff: noqa: N999 (versioned CLI filename)

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

if __package__:
    from .download_osnet_ain import DEFAULT_WEIGHTS
    from .export_osnet_openvino import DEFAULT_OPENVINO_MODEL
    from .osnet_reid import OpenVINOOSNetAINEncoder, OSNetAINEncoder, OSNetPersonTracker, tracker_config, unit_feature
    from .reid_identity import link_identities, validate_topology
    from .select_frames import prepare_v3_artifact_directories, track_artifact_name
    from .YOLOv8_ByteTrack_v2 import (
        CLASS_NAMES,
        DEFAULT_CLASSES,
        LOCAL_MODEL,
        REPO_ROOT,
        draw_object,
        load_videos,
        object_fields,
    )
else:
    from download_osnet_ain import DEFAULT_WEIGHTS
    from export_osnet_openvino import DEFAULT_OPENVINO_MODEL
    from osnet_reid import OpenVINOOSNetAINEncoder, OSNetAINEncoder, OSNetPersonTracker, tracker_config, unit_feature
    from reid_identity import link_identities, validate_topology
    from select_frames import prepare_v3_artifact_directories, track_artifact_name
    from YOLOv8_ByteTrack_v2 import (
        CLASS_NAMES,
        DEFAULT_CLASSES,
        LOCAL_MODEL,
        REPO_ROOT,
        draw_object,
        load_videos,
        object_fields,
    )


def parse_args(argv=None):
    if not __package__:
        sys.path.insert(0, str(REPO_ROOT))
    from src.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_video", nargs="?", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--model", type=Path, default=LOCAL_MODEL)
    parser.add_argument("--reid-model", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--reid-enabled", action=argparse.BooleanOptionalAction,
                        default=get_settings().tracking_reid_enabled,
                        help="Enable OSNet person ReID; defaults to TRACKING_REID_ENABLED")
    parser.add_argument("--classes", nargs="+", type=int, default=DEFAULT_CLASSES, choices=DEFAULT_CLASSES)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--crop-every", type=int, default=30)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--run-id", default=f"v3_{uuid4().hex[:12]}")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--reid-batch-size", type=int, default=32)
    parser.add_argument("--reid-backend", choices=("openvino", "pytorch"), default="openvino")
    parser.add_argument("--reid-openvino-model", type=Path, default=DEFAULT_OPENVINO_MODEL)
    parser.add_argument("--tracking-fps", type=float, default=5, help="Analysis FPS; 0 uses every source frame")
    parser.add_argument("--reid-min-confidence", type=float, default=0.35)
    parser.add_argument("--person-buffer", type=int, default=90, help="Frames to keep a lost person alive")
    parser.add_argument("--local-similarity", type=float, default=0.7)
    parser.add_argument("--max-motion-distance", type=float, default=3.0)
    parser.add_argument("--global-similarity", type=float, default=0.85)
    parser.add_argument("--ambiguity-margin", type=float, default=0.05)
    parser.add_argument("--min-reid-samples", type=int, default=3)
    parser.add_argument(
        "--same-camera-gap", type=float, default=10.0, help="Maximum gap in seconds for split tracklets"
    )
    parser.add_argument(
        "--cross-camera", action="store_true", help="Link cameras using appearance and real recording times"
    )
    parser.add_argument("--cross-camera-gap", type=float, default=120.0)
    parser.add_argument(
        "--camera-topology", type=Path, help="Optional directed transitions and overlapping camera pairs"
    )
    args = parser.parse_args(argv)
    if args.cross_camera and not args.reid_enabled:
        parser.error("--cross-camera requires --reid-enabled")
    args.classes = list(dict.fromkeys(args.classes))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("--run-id must contain safe letters, digits, underscores or hyphens")
    if not 0 < args.conf < 0.25:
        parser.error("--conf must be in (0, 0.25) to retain low-confidence ByteTrack rescue detections")
    for name in ("local_similarity", "global_similarity", "reid_min_confidence"):
        if not 0 < getattr(args, name) <= 1:
            parser.error(f"Invalid {name}")
    if not 0 <= args.ambiguity_margin < 1:
        parser.error("--ambiguity-margin must be in [0, 1)")
    if (
        min(args.imgsz, args.crop_every, args.threads, args.reid_batch_size, args.person_buffer, args.min_reid_samples)
        < 1
        or args.imgsz < 32
    ):
        parser.error("Sizes, frame counts and thread counts must be positive; imgsz must be >=32")
    for name in ("max_motion_distance", "same_camera_gap", "cross_camera_gap"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be finite and positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not math.isfinite(args.tracking_fps) or args.tracking_fps < 0:
        parser.error("--tracking-fps must be finite and nonnegative")
    return args


def validate_output_root(output_root, input_root):
    for protected in [
        input_root,
        *(REPO_ROOT / "data" / name for name in ("raw", "processed", "tracking", "tracking_v2")),
    ]:
        protected = protected.resolve()
        if output_root == protected or output_root.is_relative_to(protected) or protected.is_relative_to(output_root):
            raise ValueError(f"v3 output must be separate from {protected}")


def write_jsonl(path, records):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


class TrackerBank:
    """One detector per run; new, separate class trackers for every video."""

    def __init__(self, model, encoder, args, source_fps=None):
        self.model, self.args = model, args
        self.thread_budget_applied = False
        target = getattr(args, "tracking_fps", 0)
        ratio = min(target, source_fps) / source_fps if source_fps and target else 1.0
        self.trackers = {
            cls: OSNetPersonTracker(encoder, max(1, round(args.person_buffer * ratio)), args.local_similarity, args.max_motion_distance)
            if cls == 0 and encoder is not None
            else BYTETracker(tracker_config(max(1, round((args.person_buffer if cls == 0 else 30) * ratio))))
            for cls in args.classes
        }

    def update(self, frame):
        result = self.model.predict(
            frame,
            classes=self.args.classes,
            conf=self.args.conf,
            imgsz=self.args.imgsz,
            device=self.args.device,
            verbose=False,
        )[0]
        if not self.thread_budget_applied and self.args.device == "cpu":
            torch.set_num_threads(getattr(self.args, "threads", 2))
            self.thread_budget_applied = True
        detections = result.boxes.cpu().numpy()
        # Feed empty detections as well, so lost-track timers advance during occlusion.
        for cls, tracker in self.trackers.items():
            group = detections[detections.cls == cls]
            rows = tracker.update(group, img=frame)
            for row in rows:
                index = int(row[-1])
                feature = None
                if isinstance(tracker, OSNetPersonTracker):
                    key = tuple(float(value) for value in group.xyxy[index])
                    feature = tracker.observation_features.get(key)
                yield {
                    "class_id": cls,
                    "local_id": int(row[4]),
                    "bbox": row[:4],
                    "confidence": float(row[5]),
                    "feature": feature,
                }


def process_video(record, source, output_root, args, model, encoder, boxes_file, progress=None):
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
            raise RuntimeError(f"Invalid video: {source}")
        for key, actual in (("fps", fps), ("width", width), ("height", height)):
            if key in record and (
                not math.isfinite(float(record[key]))
                or abs(float(record[key]) - actual) > (0.02 if key == "fps" else 0)
            ):
                raise ValueError(f"Metadata {key} disagrees with video: {source}")
        bank = TrackerBank(model, encoder, args, fps)
        target_fps = min(getattr(args, "tracking_fps", 0) or fps, fps)
        video_id, camera_id = record["video_id"], record["camera_id"]
        destination = output_root / "videos" / f"{video_id}.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create video: {destination}")
        tracks, exported, last_crop, features = {}, {}, {}, defaultdict(list)
        frame_id = box_count = 0
        previous_bucket = -1
        analyzed_frames = 0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while args.max_frames is None or frame_id < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_id += 1
            if progress is not None:
                counts = Counter(track["object_type"] for track in tracks.values())
                progress(100 * (frame_id - 1) / total_frames if total_frames > 0 else None, {
                    "source_frames": total_frames, "read_frames": frame_id - 1,
                    "analyzed_frames": analyzed_frames, "analysis_fps": target_fps,
                    "width": width, "height": height, "persons": counts["person"], "vehicles": counts["vehicle"],
                })
            bucket = math.floor((frame_id - 1) * target_fps / fps + 1e-9)
            if bucket == previous_bucket:
                writer.write(frame)
                continue
            previous_bucket = bucket
            analyzed_frames += 1
            source_frame, annotated = frame.copy(), frame.copy()
            for item in bank.update(frame):
                cls, local_id = item["class_id"], item["local_id"]
                box = [
                    max(0, min(limit, round(float(value))))
                    for value, limit in zip(item["bbox"], (width, height, width, height), strict=True)
                ]
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:
                    continue
                key = (cls, local_id)
                export_id = exported.setdefault(key, len(exported) + 1)
                track_id = f"{args.run_id}_{camera_id}_{video_id}_v3_track_{export_id:06d}"
                timestamp = round((frame_id - 1) / fps, 3)
                group = "persons" if cls == 0 else "vehicles"
                crop_dir = Path("tracks") / group / track_artifact_name(track_id)
                track = tracks.setdefault(
                    track_id,
                    {
                        "tracking_version": "3.0",
                        "run_id": args.run_id,
                        "track_id": track_id,
                        "local_track_id": local_id,
                        "camera_id": camera_id,
                        "video_id": video_id,
                        **object_fields(cls),
                        "tracker_backend": "botsort_osnet_ain" if cls == 0 and encoder is not None else "bytetrack",
                        "start_frame": frame_id,
                        "end_frame": frame_id,
                        "start_time": timestamp,
                        "end_time": timestamp,
                        "recorded_at": record.get("start_time"),
                        "metadata_source": record.get("metadata_source"),
                        "start_time_is_synthetic": record.get("start_time_is_synthetic", False),
                        "crop_dir": crop_dir.as_posix(),
                        "detection_count": 0,
                        "class_changed": False,
                        "mixed_object_types": False,
                        "source_fps": fps,
                        "analysis_fps": target_fps,
                    },
                )
                track.update(end_frame=frame_id, end_time=timestamp)
                track["detection_count"] += 1
                feature = item["feature"]
                if feature is not None:
                    # Bound storage while sampling throughout the track, rather than retaining every embedding.
                    history = features[track_id]
                    if len(history) < 64:
                        history.append(feature)
                    else:
                        history[(track["detection_count"] - 1) % 64] = feature
                    track["reid_sample_count"] = track.get("reid_sample_count", 0) + 1
                box_record = {
                    "tracking_version": "3.0",
                    "run_id": args.run_id,
                    "track_id": track_id,
                    "local_track_id": local_id,
                    "camera_id": camera_id,
                    "video_id": video_id,
                    **object_fields(cls),
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "bbox": box,
                    "confidence": round(item["confidence"], 4),
                    "reid_observed": feature is not None,
                }
                if frame_id - last_crop.get(track_id, -args.crop_every) >= args.crop_every:
                    relative = crop_dir / f"frame_{frame_id:06d}.jpg"
                    crop_path = output_root / relative
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(crop_path), source_frame[y1:y2, x1:x2]):
                        raise RuntimeError(f"Cannot save crop: {crop_path}")
                    box_record["crop_path"] = relative.as_posix()
                    track.setdefault("representative_crop", relative.as_posix())
                    last_crop[track_id] = frame_id
                boxes_file.write(json.dumps(box_record, ensure_ascii=False) + "\n")
                box_count += 1
                draw_object(annotated, track_id, box, cls, item["confidence"])
            writer.write(annotated)
            if frame_id % 25 == 0:
                print(f"{video_id}: {frame_id} frames, {len(tracks)} local tracks", flush=True)
        if frame_id == 0:
            raise RuntimeError(f"No frames decoded: {source}")
        if total_frames > 0 and frame_id < total_frames and (args.max_frames is None or frame_id < args.max_frames):
            raise RuntimeError(f"Video decoding stopped at frame {frame_id}/{total_frames}")
        embeddings = {}
        for track_id, track in tracks.items():
            track.setdefault("reid_sample_count", 0)
            track["class_observations"] = {track["object_class"]: track["detection_count"]}
            if features[track_id]:
                prototype = np.mean(features[track_id], axis=0)
                if np.linalg.norm(prototype) > 1e-8:
                    embeddings[track_id] = {
                        "track_id": track_id,
                        "sample_count": track["reid_sample_count"],
                        "retained_samples": len(features[track_id]),
                        "embedding": unit_feature(prototype).tolist(),
                    }
        print(
            f"{video_id}: {frame_id} source frames, {analyzed_frames} analyzed, {box_count} boxes, {dict(Counter(t['object_class'] for t in tracks.values()))}",
            flush=True,
        )
        if progress is not None:
            counts = Counter(track["object_type"] for track in tracks.values())
            progress(99, {"source_frames": total_frames, "read_frames": frame_id,
                          "analyzed_frames": analyzed_frames, "analysis_fps": target_fps,
                          "width": width, "height": height, "persons": counts["person"], "vehicles": counts["vehicle"]})
        return list(tracks.values()), embeddings
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def run_tracking(videos, input_root, output_root, args, progress=None):
    """Run the v3 engine for explicit video records; shared by CLI and uploads.

    Each output root belongs to one run. Callers must provide safe camera/video
    IDs and options compatible with the CLI. No argv or manifest is required.
    """
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    reid_enabled = getattr(args, "reid_enabled", False)
    if args.cross_camera and not reid_enabled:
        raise ValueError("Cross-camera linking requires ReID to be enabled")
    validate_output_root(output_root, input_root)
    if not videos:
        raise ValueError("At least one video is required")
    seen_ids = set()
    for record, source in videos:
        for key in ("camera_id", "video_id"):
            value = record[key]
            if not isinstance(value, str) or not value.strip() or any(c in value for c in "/\\") or value in {".", ".."}:
                raise ValueError(f"Unsafe {key}")
        if record["video_id"] in seen_ids:
            raise ValueError("Duplicate video_id")
        seen_ids.add(record["video_id"])
        if not Path(source).resolve().is_relative_to(input_root) or not Path(source).is_file():
            raise ValueError("Video source must exist inside input_root")
    topology = (
        validate_topology(json.loads(args.camera_topology.read_text(encoding="utf-8")))
        if args.camera_topology
        else None
    )
    if not args.model.is_file():
        raise FileNotFoundError(f"YOLO weights missing: {args.model}")
    args.device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    model = YOLO(str(args.model))
    for cls in args.classes:
        if model.names.get(cls) != CLASS_NAMES[cls]:
            raise ValueError("YOLO weights must use the expected COCO class mapping")
    metadata_root = output_root / "metadata"
    metadata_root.mkdir(parents=True, exist_ok=True)
    prepare_v3_artifact_directories(output_root)
    run = {
        "tracking_version": "3.0",
        "status": "running",
        "input_root": str(input_root),
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "reid_sha256": None,
        "video_timings": [],
        "topology": topology,
    }
    run_path = metadata_root / "run.json"
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    write_jsonl(metadata_root / "videos.jsonl", [record for record, _ in videos])
    tracks, embeddings = [], {}
    boxes_path = metadata_root / "boxes.jsonl"
    try:
        with boxes_path.open("w", encoding="utf-8") as boxes_file:
            for record, source in videos:
                encoder = None
                started = time.perf_counter()
                try:
                    if reid_enabled and 0 in args.classes:
                        if getattr(args, "reid_backend", "pytorch") == "openvino":
                            encoder = OpenVINOOSNetAINEncoder(
                                getattr(args, "reid_openvino_model", None) or DEFAULT_OPENVINO_MODEL,
                                args.threads, args.reid_batch_size, min_conf=args.reid_min_confidence,
                            )
                        else:
                            encoder = OSNetAINEncoder(args.reid_model, args.device, args.reid_batch_size, min_conf=args.reid_min_confidence)
                    run["reid_sha256"] = encoder.sha256 if encoder else None
                    initialized = time.perf_counter()
                    if progress is None:
                        local_tracks, local_features = process_video(record, source, output_root, args, model, encoder, boxes_file)
                    else:
                        local_tracks, local_features = process_video(record, source, output_root, args, model, encoder, boxes_file, progress=progress)
                    run["video_timings"].append({"video_id": record["video_id"],
                        "reid_initialization_seconds": initialized - started,
                        "tracking_seconds": time.perf_counter() - initialized})
                finally:
                    close = getattr(encoder, "close", None)
                    if close is not None:
                        close()
                    encoder = None
                tracks.extend(local_tracks)
                embeddings.update(local_features)
        mapping, links, candidates = link_identities(
            tracks,
            embeddings,
            run_id=args.run_id,
            cross_camera=args.cross_camera,
            similarity_threshold=args.global_similarity,
            ambiguity_margin=args.ambiguity_margin,
            min_samples=args.min_reid_samples,
            same_camera_gap=args.same_camera_gap,
            cross_camera_gap=args.cross_camera_gap,
            topology=topology,
        )
        for track in tracks:
            track["global_id"] = mapping[track["track_id"]]
        write_jsonl(metadata_root / "tracks.jsonl", tracks)
        write_jsonl(metadata_root / "embeddings.jsonl", list(embeddings.values()))
        write_jsonl(metadata_root / "identity_links.jsonl", links)
        write_jsonl(metadata_root / "reid_candidates.jsonl", candidates)
        # Streaming rewrite avoids loading frame-by-frame metadata into memory.
        temporary = boxes_path.with_suffix(".jsonl.tmp")
        with boxes_path.open(encoding="utf-8") as original, temporary.open("w", encoding="utf-8") as target:
            for line in original:
                box = json.loads(line)
                box["global_id"] = mapping[box["track_id"]]
                target.write(json.dumps(box, ensure_ascii=False) + "\n")
        temporary.replace(boxes_path)
        run.update(status="complete", local_track_count=len(tracks), identity_link_count=len(links))
    except BaseException:
        run["status"] = "failed"
        raise
    finally:
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"Tracking v3 output: {output_root}; {len(links)} accepted identity links")
    return tracks


def main(argv=None):
    args = parse_args(argv)
    suffix = "demo" if args.demo else ""
    input_root = (args.input_root or REPO_ROOT / "data/processed" / suffix).resolve()
    output_root = (args.output_root or REPO_ROOT / "data/tracking_v3" / suffix).resolve()
    metadata = (args.metadata or input_root / "metadata/videos.jsonl").resolve()
    videos = load_videos(metadata, input_root, args.input_video)
    run_tracking(videos, input_root, output_root, args)


if __name__ == "__main__":
    main()
