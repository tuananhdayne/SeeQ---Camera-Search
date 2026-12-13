"""Background Auto-Ingestion Service for newly uploaded videos.

Runs tracking v3, quality crop selection, person VLM and local vehicle color,
and Qdrant indexing when a video asset is added to the workspace.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.attributes.vehicle_color import classify_vehicle
from src.attributes.vlm_demo import (
    COMPOSITE_PROMPT,
    chat_completion_options,
    create_composite_image,
    normalize_composite_observations,
    parse_observations,
)
from src.config import get_settings
from src.models.vehicle import CLASS_FIELDS
from src.services.qdrant_service import get_qdrant_service
from src.services.search.processing_progress import BRANCH_STAGES, ProgressStore, invoke_progress
from src.services.search.workspace_repository import WorkspaceNotFound, WorkspaceRepository
from src.tracking.workspace import track_workspace_video

logger = logging.getLogger("auto_ingest_service")
# Shared JSON files and Ultralytics tracker IDs require serial upload jobs per process.
_INGEST_LOCK = threading.RLock()
# The embedded Qdrant client and shared JSON publication are serialized briefly.
_PUBLISH_LOCK = threading.RLock()


def _get_vlm_config() -> tuple[str, str, str]:
    """Use the same Settings/env values as the rest of the application."""
    settings = get_settings()
    url = settings.vlm_endpoint_url.strip()
    model = settings.vlm_model.strip()
    api_type = settings.vlm_api_type.strip()
    if ("trycloudflare" in url or "ngrok" in url) and not (
        url.endswith("/predict") or url.endswith("/chat/completions")
    ):
        url = f"{url.rstrip('/')}/predict"
        api_type = "predict"
    if "20128" in url and model in ("gpt-6-luna", "gh/gpt-6-luna"):
        model = "cx/gpt-6-luna"
    return url, model, api_type


def _call_vlm(crop_paths: list[Path], sample_ids: list[str], *, object_class: str = "person") -> tuple[dict, str]:
    if object_class != "person":
        raise ValueError("VLM is only available for people; use classify_vehicle for vehicles")
    vlm_url, vlm_model, api_type = _get_vlm_config()
    settings = get_settings()
    enc_contact = create_composite_image(
        crop_paths,
        sample_ids,
        target_h=300,
    )
    prompt = COMPOSITE_PROMPT

    is_predict_api = api_type in ("predict", "composite") or vlm_url.rstrip("/").endswith("/predict")

    if is_predict_api:
        payload = {
            "image_url_or_base64": enc_contact,
            "prompt": prompt,
        }
    else:
        payload = {
            "model": vlm_model,
            **chat_completion_options(vlm_model, settings.vlm_reasoning_effort),
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{enc_contact}"}},
                    ],
                }
            ],
        }

    encoded = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if "ngrok" in vlm_url:
        headers["ngrok-skip-browser-warning"] = "true"
    vlm_api_key = settings.vlm_api_key or settings.openai_api_key
    if vlm_api_key:
        headers["Authorization"] = f"Bearer {vlm_api_key}"
    req = urllib.request.Request(vlm_url, data=encoded, headers=headers)
    with urllib.request.urlopen(req, timeout=settings.vlm_timeout_seconds) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    if is_predict_api:
        msg = body.get("response") or body.get("text") or str(body)
    else:
        msg = body["choices"][0]["message"]["content"]

    raw = parse_observations(msg)
    norm = normalize_composite_observations(raw, sample_ids)
    desc = raw.get("description", "Người di chuyển trong tầm quét camera.")
    return norm, desc


def _replace_json_source(
    path: Path,
    records: list[dict],
    video_id: str,
    *,
    camera_id: str | None = None,
    jsonl: bool = False,
    object_type: str | None = None,
) -> None:
    """Publish one video's records atomically, preserving other sources."""
    existing = []
    if path.is_file():
        raw = path.read_text(encoding="utf-8")
        existing = [json.loads(line) for line in raw.splitlines() if line.strip()] if jsonl else json.loads(raw)
        if not isinstance(existing, list):
            raise ValueError(f"Expected a record list: {path}")
    merged = [
        entry
        for entry in existing
        if entry.get("video_id") != video_id or (camera_id is not None and entry.get("camera_id") != camera_id)
        or (object_type is not None and entry.get("object_type", "person") != object_type)
    ] + records
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    content = (
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in merged)
        if jsonl
        else json.dumps(merged, indent=2, ensure_ascii=False)
    )
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _process_branch(repository, asset, result, frames_by_track, selected_tracks, kind, camera_id, camera_name, video_id):
    """Extract, blur and publish one object type without waiting for its sibling."""
    from src.data.privacy_worker import blur_image_for_storage

    data_root = repository.data_root
    progress = ProgressStore(data_root, asset.asset_id)
    attribute_stage, evidence_stage, index_stage = BRANCH_STAGES[kind]
    blurred_key = f"{kind}_blurred_tracks"
    # A retry reserves only its failed branch; leave other failures untouched.
    if any(item["status"] == "failed" for item in progress.read()["stages"] if item["id"] in BRANCH_STAGES[kind]):
        return
    checkpoint = progress.read()["checkpoint"]
    entries = checkpoint.get(attribute_stage, [])
    completed_attributes = {entry["track_id"]: entry for entry in entries}
    if not progress.completed(attribute_stage):
        with progress.stage(attribute_stage, {"total_objects": len(selected_tracks)}):
            progress.update(attribute_stage, 100 * len(entries) / max(len(selected_tracks), 1),
                            {"processed_objects": len(entries), "persons": sum(entry["object_type"] == "person" for entry in entries),
                             "vehicles": sum(entry["object_type"] == "vehicle" for entry in entries)}, force=True)
            for track in selected_tracks:
                if track["track_id"] in completed_attributes:
                    continue
                frames = frames_by_track[track["track_id"]]
                valid_pairs = [
                    (frame, result.output_root / frame["frame_path"])
                    for frame in frames
                    if (result.output_root / frame["frame_path"]).is_file()
                ]
                if not valid_pairs:
                    logger.warning("[%s] No existing crop files found for track %s, skipping", asset.title, track["track_id"])
                    continue
                frames, crops = zip(*valid_pairs)
                frames, crops = list(frames), list(crops)
                sample_ids = [f"sample_{i:03d}" for i in range(1, len(crops) + 1)]
                evidence = [
                    {
                        "sample_id": sample_id,
                        "time_ms": round(frame["timestamp"] * 1000),
                        "image_path": crop.relative_to(data_root).as_posix(),
                        "bbox_xyxy": frame["bbox"],
                    }
                    for sample_id, frame, crop in zip(sample_ids, frames, crops, strict=True)
                ]
                provider = "Intel vehicle color" if track["object_type"] == "vehicle" else "VLM"
                logger.info("[%s] [3/4] %s track %s", asset.title, provider, track["track_id"])
                if track["object_type"] == "vehicle":
                    norm, description = classify_vehicle(
                        crops, sample_ids, object_class=track["object_class"],
                        quality_scores=[frame["quality_score"] for frame in frames],
                    )
                else:
                    norm, description = _call_vlm(crops, sample_ids)

                # Loại bỏ đối tượng false-positive do detector nhận diện sai khi VLM xác nhận không có người
                if track["object_type"] == "person":
                    desc_lower = str(description).lower()
                    if any(k in desc_lower for k in ("không có người", "không thấy người", "không phát hiện người", "no person")):
                        logger.info("[%s] Dropping false-positive track %s: VLM detected no person", asset.title, track["track_id"])
                        continue

                best_index = max(range(len(frames)), key=lambda index: frames[index].get("quality_score", 0))
                best_sample_id = sample_ids[best_index]
                for item in norm.get("attributes", norm).values():
                    if isinstance(item, dict) and "present" in item:
                        item["evidence_ids"] = [best_sample_id] if item["present"] is not None else []
                for item in norm.get("vehicle_attributes", {}).values():
                    if isinstance(item, dict) and "value" in item:
                        item["evidence_ids"] = [best_sample_id] if item["value"] is not None else []
                evidence = [evidence[best_index]]
                entries.append(
                    {
                        "schema_version": "1.0",
                        "object_type": track["object_type"],
                        "object_class": track["object_class"],
                        "detector_class_id": track["detector_class_id"],
                        "tracking_version": "3.0",
                        "run_id": track["run_id"],
                        "global_id": track["global_id"],
                        "local_track_id": track["local_track_id"],
                        "tracker_backend": track["tracker_backend"],
                        "track_id": track["track_id"],
                        "camera_id": camera_id,
                        "camera_name": camera_name,
                        "video_id": video_id,
                        "start_ms": round(track["start_time"] * 1000),
                        "end_ms": round(track["end_time"] * 1000),
                        "description": description,
                        "attributes": (
                            norm.get("attributes", norm)
                            if track["object_type"] == "person"
                            else {
                                field: {"present": None, "colors": None, "evidence_ids": []}
                                for field in ("hat", "upper_clothing", "lower_clothing", "handbag", "backpack", "shoes")
                            }
                        ),
                        "vehicle_attributes": norm.get("vehicle_attributes", {}),
                        **({"color_inference": norm["color_inference"]} if "color_inference" in norm else {}),
                        "detection_count": track["detection_count"],
                        "crop_paths": [crops[best_index].relative_to(data_root).as_posix()],
                        "evidence": evidence,
                    }
                )
                completed_attributes[track["track_id"]] = entries[-1]
                progress.checkpoint(**{attribute_stage: entries})
                counts = {kind: sum(entry["object_type"] == kind for entry in entries) for kind in ("person", "vehicle")}
                progress.update(attribute_stage, 100 * len(entries) / max(len(selected_tracks), 1), {
                    "processed_objects": len(entries), "total_objects": len(selected_tracks),
                    "persons": counts["person"], "vehicles": counts["vehicle"],
                    "known_vehicle_colors": sum(bool(entry.get("vehicle_attributes", {}).get("color", {}).get("value")) for entry in entries if entry["object_type"] == "vehicle"),
                }, force=True)
    blurred_tracks = set(progress.read()["checkpoint"].get(blurred_key, []))
    if not progress.completed(evidence_stage):
        with progress.stage(evidence_stage, {"total_objects": len(entries)}):
            progress.update(evidence_stage, 100 * len(blurred_tracks) / max(len(entries), 1),
                            {"processed_objects": len(blurred_tracks), "evidence_images": len(blurred_tracks)}, force=True)
            for entry in entries:
                if entry["track_id"] in blurred_tracks:
                    continue
                crop = data_root / entry["crop_paths"][0]
                blur_image_for_storage(crop, data_root)
                blurred_tracks.add(entry["track_id"])
                progress.checkpoint(**{blurred_key: sorted(blurred_tracks)})
                progress.update(evidence_stage, 100 * len(blurred_tracks) / max(len(entries), 1), {"processed_objects": len(blurred_tracks), "evidence_images": len(blurred_tracks)}, force=True)
            retained_crops = {entry["crop_paths"][0] for entry in entries}
            track_ids = {track["track_id"] for track in result.tracks if track["object_type"] == kind}
            for frame in result.frames:
                if frame["track_id"] not in track_ids:
                    continue
                crop = result.output_root / frame["frame_path"]
                if crop.relative_to(data_root).as_posix() not in retained_crops:
                    crop.unlink(missing_ok=True)
    if progress.completed(index_stage):
        return
    published = data_root / "attributes" / "workspace_attributes.auto.json"
    previous = json.loads(published.read_text(encoding="utf-8")) if published.is_file() else []
    if not entries and not any(entry.get("camera_id") == camera_id and entry.get("video_id") == video_id
                               and entry.get("object_type", "person") == kind for entry in previous):
        with progress.stage(index_stage, {"total_objects": 0, "indexed_objects": 0, "empty_branch": True}):
            pass
        return
    with progress.stage(index_stage, {"total_objects": len(entries)}), _PUBLISH_LOCK:
        # 4. Save to data/attributes/cameras/<camera_name>.json
        try:
            cam_slug = re.sub(r"[^\w\-_]", "_", camera_name.lower())
            cam_file = data_root / "attributes" / "cameras" / f"{cam_slug}.json"
            cam_file.parent.mkdir(parents=True, exist_ok=True)
            _replace_json_source(cam_file, entries, video_id, camera_id=camera_id, object_type=kind)
        except Exception as exc:
            logger.warning("Could not save camera-specific file: %s", exc)

        # Drop obsolete jobs if the user deleted this asset during processing.
        if not any(item.asset_id == asset.asset_id for item in repository.load().assets):
            logger.info("Asset deleted during tracking: %s", asset.asset_id)
            return
        retained_ids = {entry["track_id"] for entry in entries}
        boxes = []
        with result.boxes_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    box = json.loads(line)
                    if box["track_id"] in retained_ids:
                        box["time_ms"] = round(box["timestamp"] * 1000)
                        if box.get("crop_path"):
                            box["crop_path"] = (result.output_root / box["crop_path"]).relative_to(data_root).as_posix()
                        boxes.append(box)
        _replace_json_source(
            data_root / "tracking" / "workspace_3videos" / "boxes.jsonl",
            boxes,
            video_id,
            camera_id=camera_id,
            jsonl=True,
            object_type=kind,
        )
        _replace_json_source(
            data_root / "attributes" / "workspace_attributes.auto.json",
            entries,
            video_id,
            camera_id=camera_id,
            object_type=kind,
        )
        logger.info("[%s] [4/4] Replacing Qdrant source tracks", asset.title)
        progress.update(index_stage, None, {"operation": "Loading search service"}, force=True)
        count = invoke_progress(get_qdrant_service().replace_video_tracks, camera_id, video_id, entries,
                                object_type=kind, progress=lambda percent, metrics: progress.update(index_stage, percent, metrics))
        if count is not None:
            progress.update(index_stage, 99, {"indexed_objects": count}, force=True)
        if not entries:
            progress.update(index_stage, 99, {"persons": 0, "vehicles": 0, "rejected_objects": 0}, force=True)
        repository.patch_asset(asset.asset_id, processing_status="partial", index_backend="qdrant")


def _process_asset(repository: WorkspaceRepository, asset) -> None:
    settings = get_settings()
    data_root = repository.data_root
    progress = ProgressStore(data_root, asset.asset_id)
    if not progress.completed("upload"):
        original = data_root / asset.original_path
        progress.update("upload", 100, {"bytes": original.stat().st_size if original.is_file() else None}, status="completed", force=True)
    if not progress.completed("prepare"):
        progress.update("prepare", 100, {"width": asset.width, "height": asset.height, "duration_ms": asset.duration_ms}, status="completed", force=True)
    if asset.privacy_status == "ready" and not progress.completed("privacy"):
        from src.data.privacy_worker import ready_video
        try:
            ready_video(data_root / asset.playback_path, data_root)
        except OSError:
            pass
        else:
            progress.update("privacy", 100, {"cached": True}, status="completed", force=True)
    library = repository.load()
    assigned = next((camera for camera in library.cameras if asset.asset_id in camera.asset_ids), None)
    # Source IDs remain stable after a playlist move. New uploads use their UUID,
    # rather than a filename shared by unrelated videos.
    camera_id = asset.source_camera_id or (assigned.camera_id if assigned else f"cam_{asset.asset_id}")
    camera_name = assigned.name if assigned else camera_id
    video_id = asset.source_video_id or asset.asset_id
    tracker_name = "YOLO + OSNet-AIN" if settings.tracking_reid_enabled else "YOLO + ByteTrack"
    logger.info("[%s] [1/4] Tracking v3 (%s)", asset.title, tracker_name)
    result = invoke_progress(track_workspace_video,
        data_root / asset.playback_path,
        data_root,
        asset_id=asset.asset_id,
        camera_id=camera_id,
        video_id=video_id,
        model=settings.tracking_yolo_model,
        reid_model=settings.tracking_reid_model,
        reid_enabled=settings.tracking_reid_enabled,
        device=settings.tracking_device,
        threads=settings.tracking_threads,
        reid_batch_size=settings.tracking_reid_batch_size,
        reid_backend=settings.tracking_reid_backend,
        reid_openvino_model=settings.tracking_reid_openvino_model,
        tracking_fps=settings.tracking_fps,
        classes=settings.tracking_classes,
        progress=progress,
    )
    frames_by_track = defaultdict(list)
    for frame in result.frames:
        frames_by_track[frame["track_id"]].append(frame)
    qualified = sorted(
        (track for track in result.tracks if frames_by_track[track["track_id"]]),
        key=lambda track: (-track["detection_count"], track["track_id"]),
    )
    person_tracks = [track for track in qualified if track["object_type"] == "person"]
    if settings.tracking_vlm_max_tracks and settings.tracking_vlm_max_tracks > 0:
        selected_tracks = person_tracks[: settings.tracking_vlm_max_tracks]
    else:
        selected_tracks = list(person_tracks)

    # Round-robin across vehicle classes prevents frequent cars starving rarer classes.
    by_class = {name: [track for track in qualified if track["object_class"] == name] for name in CLASS_FIELDS}
    vehicle_tracks = []
    max_vehicles = settings.vehicle_color_max_tracks
    if max_vehicles and max_vehicles > 0:
        while any(by_class.values()) and len(vehicle_tracks) < max_vehicles:
            for tracks in by_class.values():
                if tracks and len(vehicle_tracks) < max_vehicles:
                    vehicle_tracks.append(tracks.pop(0))
    else:
        for tracks in by_class.values():
            vehicle_tracks.extend(tracks)
    selected_tracks.extend(vehicle_tracks)
    logger.info(
        "[%s] [2/4] Selected %d people and %d vehicles with evidence",
        asset.title,
        len(selected_tracks) - len(vehicle_tracks),
        len(vehicle_tracks),
    )
    branches = {kind: [track for track in selected_tracks if track["object_type"] == kind]
                for kind in BRANCH_STAGES}
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"attributes-{asset.asset_id}") as pool:
        futures = {kind: pool.submit(_process_branch, repository, asset, result, frames_by_track, tracks,
                                    kind, camera_id, camera_name, video_id)
                   for kind, tracks in branches.items()}
        for kind, future in futures.items():
            try:
                future.result()
            except WorkspaceNotFound:
                return
            except Exception as exc:
                stages = [item for item in progress.read()["stages"] if item["id"] in BRANCH_STAGES[kind]]
                if not any(item["status"] == "failed" for item in stages):
                    active = next((item["id"] for item in stages if item["status"] != "completed"), f"{kind}_index")
                    progress.fail(active, exc)
                logger.exception("%s branch failed for %s; sibling branch continues", kind, asset.asset_id)
    data = progress.read()
    failures = [item for item in data["stages"] if item["id"] in (*BRANCH_STAGES["person"], *BRANCH_STAGES["vehicle"])
                and item["status"] == "failed"]
    has_results = any(progress.completed(f"{kind}_index") and data["checkpoint"].get(f"{kind}_attributes")
                      for kind in BRANCH_STAGES)
    repository.patch_asset(asset.asset_id,
        processing_status=("partial" if has_results else "failed") if failures else "indexed_mock",
        processing_error="; ".join(item["error"]["message"] for item in failures) or None,
        index_backend="qdrant" if has_results or not failures else None)


def run_auto_ingestion(asset_id: str, data_root: Path, *, resume: bool = False, force_vlm: bool = False,
                       force_vehicle_color: bool = False) -> None:
    """Serial in-process upload job; mark failures instead of polling forever."""
    with _INGEST_LOCK:
        repository = WorkspaceRepository(data_root)
        asset = next((item for item in repository.load().assets if item.asset_id == asset_id), None)
        if asset is None:
            logger.info("Asset no longer exists: %s", asset_id)
            return
        progress = ProgressStore(data_root, asset_id)
        if progress.read()["checkpoint"].get("main_resume_reserved"):
            progress.checkpoint(main_resume_reserved=False)
        if force_vlm and force_vehicle_color:
            raise ValueError("Choose either force_vlm or force_vehicle_color")
        if force_vehicle_color:
            if not progress.read()["checkpoint"].get("tracking_root") or not progress.completed("selection"):
                raise ValueError("Vehicle color retry requires completed tracking and selection")
            # Evidence cleanup intentionally retains only one final crop. Re-run
            # deterministic selection so Intel can again aggregate up to three
            # views with the project's normal agreement threshold.
            progress.reset_branch("vehicle", regenerate_selection=True)
        elif force_vlm:
            asset_tracking_dir = (data_root / "tracking_v3" / "workspace" / asset_id).resolve()
            checkpoint_root = progress.read()["checkpoint"].get("tracking_root")
            candidates = [data_root / checkpoint_root] if checkpoint_root else []
            if asset_tracking_dir.is_dir():
                candidates.extend(sorted(asset_tracking_dir.iterdir(), key=lambda p: p.stat().st_mtime_ns, reverse=True))
            valid_run = None
            for candidate in candidates:
                candidate = candidate.resolve()
                if not candidate.is_relative_to(asset_tracking_dir):
                    continue
                metadata = candidate / "metadata"
                if not all((metadata / name).is_file() for name in ("run.json", "tracks.jsonl", "boxes.jsonl", "videos.jsonl")):
                    continue
                try:
                    run = json.loads((metadata / "run.json").read_text(encoding="utf-8"))
                    videos = [json.loads(line) for line in (metadata / "videos.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                except (OSError, ValueError):
                    continue
                if run.get("status") != "complete" or run.get("tracking_version") != "3.0":
                    continue
                if not videos or any((v.get("camera_id"), v.get("video_id")) !=
                                     (asset.source_camera_id, asset.source_video_id) for v in videos):
                    continue
                valid_run = candidate
                break
            if valid_run is None:
                raise ValueError("Person attribute retry requires an existing complete tracking run; no tracking was restarted")
            progress.checkpoint(tracking_root=valid_run.relative_to(data_root.resolve()).as_posix())
            progress.update("tracking", 100, status="completed", force=True)
            progress.reset_branch("person", regenerate_selection=True)
        elif not resume:
            progress.reset_main()
        status = "partial" if asset.index_backend == "qdrant" and any(
            progress.completed(f"{kind}_index") for kind in BRANCH_STAGES
        ) else "processing"
        try:
            # Keep the same source scope when retrying a failed run or changing cameras.
            library = repository.load()
            assigned = next((c for c in library.cameras if asset_id in c.asset_ids), None)
            asset = asset.model_copy(
                update={
                    "source_camera_id": asset.source_camera_id
                    or (assigned.camera_id if assigned else f"cam_{asset_id}"),
                    "source_video_id": asset.source_video_id or asset_id,
                    "processing_status": status,
                    "processing_error": None,
                }
            )
            repository.patch_asset(
                asset_id,
                source_camera_id=asset.source_camera_id,
                source_video_id=asset.source_video_id,
                processing_status=status,
                processing_error=None,
            )
            _process_asset(repository, asset)
        except WorkspaceNotFound:
            logger.info("Asset deleted while ingestion was running: %s", asset_id)
        except Exception as exc:
            progress = ProgressStore(data_root, asset_id)
            stages = progress.read()["stages"]
            if not any(stage["status"] == "failed" for stage in stages if stage["id"] != "privacy"):
                active = next((stage["id"] for stage in stages if stage["status"] == "running" and stage["id"] != "privacy"), "tracking")
                progress.fail(active, exc)
            logger.exception("Auto-ingestion failed for %s", asset_id)
            target = next((item for item in repository.load().assets if item.asset_id == asset_id), None)
            if target is not None:
                repository.patch_asset(
                    target.asset_id,
                    processing_status="failed",
                    processing_error=next((stage["error"]["message"] for stage in progress.read()["stages"] if stage["status"] == "failed" and stage["id"] != "privacy"), "Processing paused"),
                )


if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    repo_root = Path(__file__).resolve().parents[3]
    default_data_root = repo_root / "data"
    repository = WorkspaceRepository(default_data_root)
    library = repository.load()

    parser = argparse.ArgumentParser(description="Auto ingestion service for workspace videos")
    parser.add_argument("target", nargs="?", default=None, help="Asset ID or title query (optional)")
    parser.add_argument("--force-vlm", action="store_true", default=False, help="Reuse existing tracking and re-run VLM attribute extraction + Qdrant indexing")
    parser.add_argument("--force-vehicle-color", action="store_true", default=False,
                        help="Keep tracking/person results and re-run only Intel vehicle color + evidence + index")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume incomplete stages")
    args = parser.parse_args()

    if args.target:
        target_query = args.target.strip()
        matched_assets = [
            a for a in library.assets if a.asset_id == target_query or target_query.lower() in a.title.lower()
        ]
        if not matched_assets:
            print(f"Không tìm thấy asset nào khớp với: '{target_query}'")
            print("Danh sách video hiện có trong catalog:")
            for a in library.assets:
                print(f" - ID: {a.asset_id} | Title: {a.title}")
            sys.exit(1)
        for a in matched_assets:
            print(f"Đang bóc tách và nạp lại dữ liệu cho: {a.title} ({a.asset_id}) "
                  f"[force_vlm={args.force_vlm}, force_vehicle_color={args.force_vehicle_color}]...")
            run_auto_ingestion(a.asset_id, default_data_root, resume=args.resume, force_vlm=args.force_vlm,
                               force_vehicle_color=args.force_vehicle_color)
    else:
        print(f"Bắt đầu chạy lại ingestion cho {len(library.assets)} video trong catalog [force_vlm={args.force_vlm}]...")
        for a in library.assets:
            print(f"-> Ingesting: {a.title} ({a.asset_id})...")
            run_auto_ingestion(a.asset_id, default_data_root, resume=args.resume, force_vlm=args.force_vlm,
                               force_vehicle_color=args.force_vehicle_color)
    print("Hoàn tất xử lý và index Qdrant!")
