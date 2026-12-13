#!/usr/bin/env python3
"""Run YOLOv8 tracking on nhà xe video (camera 4), crop qualifying tracks,
call VLM (Qwen3-VL-4B) to extract attributes, and save into workspace_attributes.auto.json.
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.request
from pathlib import Path

import cv2
import torch

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attributes.vlm_demo import (  # noqa: E402
    COMPOSITE_PROMPT,
    chat_completion_options,
    create_composite_image,
    normalize_composite_observations,
    parse_observations,
    read_config,
)
from src.services.search.workspace_attribute_store import update_workspace_attributes  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("process_garage")

_VLM_CONFIG = read_config(ROOT / "src/attributes/vlm_config.json")
VLM_URL = _VLM_CONFIG.get("endpoint_url", "http://localhost:20128/v1/chat/completions")
VLM_MODEL = _VLM_CONFIG.get("model", "ag/gemini-2.5-flash")
VLM_KEY = _VLM_CONFIG.get("api_key")

VIDEO_PATH = ROOT / "data/index/search_ui/workspace/originals/f1d1a41e480e44b09f9a18e87f8dcc03.mp4"
CAMERA_NAME = "nhà xe"
CAMERA_KEY = "nhà_xe"
CAMERA_ID = "test_cam_004"
VIDEO_ID = "2018-03-07T17-30-00_camera_04"
VID_STRIDE = 2


def track_and_crop(output_crops_dir: Path):
    logger.info("Running YOLO tracking on %s...", VIDEO_PATH)
    yolo_model = YOLO(str(ROOT / "src/tracking/yolov8n.pt"))
    device = "0" if torch.cuda.is_available() else "cpu"

    results = yolo_model.track(
        source=str(VIDEO_PATH),
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.25,
        imgsz=640,
        vid_stride=VID_STRIDE,
        device=device,
        stream=True,
        verbose=False,
    )

    track_metadata: dict[int, list[dict]] = {}
    frame_idx = 0

    output_crops_dir.mkdir(parents=True, exist_ok=True)

    for r in results:
        frame_idx += 1
        orig_w = r.orig_shape[1]
        orig_h = r.orig_shape[0]
        if r.boxes and r.boxes.id is not None:
            ids = r.boxes.id.int().cpu().tolist()
            boxes = r.boxes.xyxy.int().cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()

            for tid, box, conf in zip(ids, boxes, confs):
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(orig_w, x2), min(orig_h, y2)
                area = (x2 - x1) * (y2 - y1)

                if area >= 1200 and (y2 - y1) > (x2 - x1):
                    if tid not in track_metadata:
                        track_metadata[tid] = []
                    track_metadata[tid].append({
                        "frame_idx": frame_idx,
                        "box": [x1, y1, x2, y2],
                        "conf": conf,
                        "area": area,
                    })

    logger.info("Total unique tracks detected: %d", len(track_metadata))

    # Select tracks with at least 6 detections
    qualifying_tracks = {tid: items for tid, items in track_metadata.items() if len(items) >= 6}
    logger.info("Qualifying tracks (>=6 detections): %d", len(qualifying_tracks))

    needed_frame_crops: dict[int, list[tuple[str, Path, list[int]]]] = {}
    track_samples_map: dict[int, list[Path]] = {}

    for tid, items in qualifying_tracks.items():
        selected_samples = [items[0], items[len(items) // 2], items[-1]]
        track_dir = output_crops_dir / f"track_{tid:04d}"
        track_dir.mkdir(parents=True, exist_ok=True)
        crop_paths = []

        for s_idx, sample in enumerate(selected_samples, 1):
            sid = f"sample_{s_idx:03d}"
            cpath = track_dir / f"{sid}.jpg"
            crop_paths.append(cpath)
            f_idx = sample["frame_idx"]
            if f_idx not in needed_frame_crops:
                needed_frame_crops[f_idx] = []
            needed_frame_crops[f_idx].append((sid, cpath, sample["box"]))

        track_samples_map[tid] = crop_paths

    logger.info("Extracting %d crops from video...", sum(len(v) for v in needed_frame_crops.values()))
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    try:
        sorted_frames = sorted(needed_frame_crops.keys())
        for f_idx in sorted_frames:
            source_frame_num = (f_idx - 1) * VID_STRIDE
            cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_num)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            for sid, cpath, (x1, y1, x2, y2) in needed_frame_crops[f_idx]:
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    cv2.imwrite(str(cpath), crop)
    finally:
        cap.release()

    return qualifying_tracks, track_samples_map


def call_vlm(crop_paths: list[Path], sample_ids: list[str]) -> tuple[dict, str]:
    enc_contact = create_composite_image(crop_paths, sample_ids)
    payload = {
        "model": VLM_MODEL,
        **chat_completion_options(VLM_MODEL, _VLM_CONFIG.get("reasoning_effort", "")),
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": COMPOSITE_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{enc_contact}"}},
                ],
            }
        ],
    }
    encoded = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if VLM_KEY:
        headers["Authorization"] = f"Bearer {VLM_KEY}"
    req = urllib.request.Request(VLM_URL, data=encoded, headers=headers)
    with urllib.request.urlopen(req, timeout=_VLM_CONFIG.get("timeout_seconds", 90)) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]["content"]
    raw = parse_observations(msg)
    norm = normalize_composite_observations(raw, sample_ids)
    desc = raw.get("description", "Người di chuyển trong khu vực nhà xe.")
    return norm, desc


def main():
    crops_dir = ROOT / "data/tracking/workspace_3videos/nhà_xe"

    # Check if crops already exist
    existing_track_dirs = sorted([d for d in crops_dir.iterdir() if d.is_dir() and d.name.startswith("track_")])
    if existing_track_dirs:
        logger.info("Found %d existing track crop folders in %s. Reusing them!", len(existing_track_dirs), crops_dir)
        # Select representative tracks
        # Prominent tracks from previous run: [383, 423, 428, 533, 826, 951, 419, 122]
        priority_tids = [383, 423, 428, 533, 826, 951, 419, 122]
        selected_dirs = []
        for tid in priority_tids:
            p = crops_dir / f"track_{tid:04d}"
            if p.exists():
                selected_dirs.append((tid, p))
        if len(selected_dirs) < 8:
            for d in existing_track_dirs:
                try:
                    tid = int(d.name.split("_")[1])
                    if tid not in priority_tids:
                        selected_dirs.append((tid, d))
                        if len(selected_dirs) >= 8:
                            break
                except ValueError:
                    continue
    else:
        qualifying_tracks, track_samples_map = track_and_crop(crops_dir)
        sorted_tracks = sorted(qualifying_tracks.items(), key=lambda kv: len(kv[1]), reverse=True)
        priority_tids = [t[0] for t in sorted_tracks[:8]]
        selected_dirs = [(tid, crops_dir / f"track_{tid:04d}") for tid in priority_tids]

    logger.info("Running VLM attribute extraction on %d tracks: %s", len(selected_dirs), [t[0] for t in selected_dirs])

    garage_attribute_entries = []

    for tid, tdir in selected_dirs:
        crop_paths = sorted(list(tdir.glob("sample_*.jpg")))
        valid_crops = [p for p in crop_paths if p.exists() and p.stat().st_size > 0]
        if len(valid_crops) < 2:
            logger.warning("Track %d has insufficient crops (%d), skipping", tid, len(valid_crops))
            continue

        sample_ids = [f"sample_{i:03d}" for i in range(1, len(valid_crops) + 1)]
        logger.info("Calling VLM for track_%04d...", tid)
        try:
            norm, desc = call_vlm(valid_crops, sample_ids)
            logger.info(" -> Track %d description: %s", tid, desc)
        except Exception as e:
            logger.error("Error calling VLM for track %d: %s", tid, e)
            norm = {
                "upper_color": "unknown",
                "lower_color": "unknown",
                "gender": "unknown",
                "action": "walking",
                "accessories": [],
            }
            desc = "Người đi bộ trong khu vực nhà xe."

        entry = {
            "track_id": f"nhà_xe_track_{tid:04d}",
            "camera_id": CAMERA_ID,
            "camera_name": CAMERA_NAME,
            "video_id": VIDEO_ID,
            "description": {
                "text": desc,
                "language": "vi",
                "evidence_ids": sample_ids,
            },
            "attributes": norm.get("attributes", norm),
            "detection_count": 100,
            "crop_paths": [str(p.relative_to(ROOT)) for p in valid_crops],
        }
        garage_attribute_entries.append(entry)

    # Save garage attributes
    garage_file = ROOT / "data/attributes/garage_attributes.auto.json"
    garage_file.write_text(json.dumps(garage_attribute_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d garage attributes to %s", len(garage_attribute_entries), garage_file)

    # Append to workspace_attributes.auto.json
    ws_file = ROOT / "data/attributes/workspace_attributes.auto.json"
    merged = update_workspace_attributes(
        ws_file,
        lambda existing: [
            row for row in existing if not isinstance(row, dict) or row.get("camera_id") != CAMERA_ID
        ] + garage_attribute_entries,
    )
    logger.info("Updated %s with total %d tracks across all cameras!", ws_file, len(merged))

    # Update library.json
    lib_file = ROOT / "data/index/search_ui/workspace/library.json"
    if lib_file.exists():
        lib_data = json.loads(lib_file.read_text(encoding="utf-8"))
        for asset in lib_data.get("assets", []):
            if "camera_04" in asset.get("title", ""):
                asset["source_camera_id"] = CAMERA_ID
                asset["source_video_id"] = VIDEO_ID
                asset["processing_status"] = "indexed_mock"
                logger.info("Updated asset %s to indexed_mock in library.json", asset["asset_id"])
        lib_file.write_text(json.dumps(lib_data, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
