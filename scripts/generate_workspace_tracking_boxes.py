#!/usr/bin/env python3
"""Generate accurate tracking bounding boxes and timestamps for all workspace camera tracks.

Runs YOLOv8 + ByteTrack on the 4 workspace videos, extracts per-frame bounding boxes,
updates data/tracking/metadata/boxes.jsonl, updates sample time_ms and bbox_xyxy
in data/attributes/workspace_attributes.auto.json, and ensures accurate crop images.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_boxes")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.services.search.workspace_attribute_store import update_workspace_attributes  # noqa: E402

VIDEO_CONFIGS = [
    {
        "camera_name": "cầu thang",
        "camera_id": "test_cam_001",
        "video_id": "15396176_1920_1080_25fps",
        "path": ROOT / "data/index/search_ui/workspace/originals/996b427c45974178a3ca3a1220e51025.mp4",
        "stride": 1,
        "target_ids": [1, 4, 6, 9, 13],
        "id_prefix": "cầu thang_track_",
        "crop_cam_dir": "cầu_thang",
    },
    {
        "camera_name": "cửa trước",
        "camera_id": "test_cam_002",
        "video_id": "2018-03-07.16-50-00.16-55-00.admin.G329.r13",
        "path": ROOT / "data/index/search_ui/workspace/originals/af8571de6b8040b2a80005521c448045.mp4",
        "stride": 2,
        "target_ids": [1, 2, 5],
        "id_prefix": "cửa trước_track_",
        "crop_cam_dir": "cửa_trước",
    },
    {
        "camera_name": "cửa sau",
        "camera_id": "test_cam_003",
        "video_id": "2018-03-07.16-55-00.17-00-00.admin.G329.r13",
        "path": ROOT / "data/index/search_ui/workspace/originals/9847791f27204edc83c3fdd917ea9f7f.mp4",
        "stride": 2,
        "target_ids": [1, 3, 4, 17, 29, 33, 35, 38],
        "id_prefix": "cửa sau_track_",
        "crop_cam_dir": "cửa_sau",
    },
    {
        "camera_name": "nhà xe",
        "camera_id": "test_cam_004",
        "video_id": "2018-03-07T17-30-00_camera_04",
        "path": ROOT / "data/index/search_ui/workspace/originals/f1d1a41e480e44b09f9a18e87f8dcc03.mp4",
        "stride": 2,
        "target_ids": [122, 383, 419, 423, 428, 533, 826, 951],
        "id_prefix": "nhà_xe_track_",
        "crop_cam_dir": "nhà_xe",
    },
]


def main():
    logger.info("Starting workspace tracking and bounding box generation...")
    model_path = ROOT / "src/tracking/yolov8n.pt"
    if not model_path.exists():
        model_path = "yolov8n.pt"
    model = YOLO(str(model_path))
    device = "0" if torch.cuda.is_available() else "cpu"

    all_boxes_entries: list[dict] = []
    track_details: dict[str, dict] = {}  # canonical_track_id -> {start_ms, end_ms, detections, sample_boxes}

    for cfg in VIDEO_CONFIGS:
        cam_name = cfg["camera_name"]
        video_path = cfg["path"]
        stride = cfg["stride"]
        target_ids = set(cfg["target_ids"])
        id_prefix = cfg["id_prefix"]
        cam_id = cfg["camera_id"]
        vid_id = cfg["video_id"]

        logger.info("Processing camera '%s' with stride %d...", cam_name, stride)
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        logger.info("Video %s: %dx%d, %.2f fps, %d frames", video_path.name, width, height, fps, total_frames)

        results = model.track(
            source=str(video_path),
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.25,
            imgsz=640,
            vid_stride=stride,
            device=device,
            stream=True,
            verbose=False,
        )

        detections_by_id: dict[int, list[dict]] = {tid: [] for tid in target_ids}
        frame_counter = 0

        for r in results:
            frame_counter += 1
            source_frame_num = (frame_counter - 1) * stride
            time_ms = round(source_frame_num / fps * 1000)

            if r.boxes and r.boxes.id is not None:
                ids = r.boxes.id.int().cpu().tolist()
                boxes = r.boxes.xyxy.int().cpu().tolist()
                confs = r.boxes.conf.cpu().tolist()

                for tid, box, conf in zip(ids, boxes, confs):
                    if tid in target_ids:
                        x1, y1, x2, y2 = box
                        x1 = max(0, min(width, x1))
                        y1 = max(0, min(height, y1))
                        x2 = max(0, min(width, x2))
                        y2 = max(0, min(height, y2))
                        area = (x2 - x1) * (y2 - y1)
                        if area >= 1000:
                            detections_by_id[tid].append({
                                "frame_id": source_frame_num,
                                "time_ms": time_ms,
                                "timestamp": round(time_ms / 1000.0, 3),
                                "bbox": [x1, y1, x2, y2],
                                "confidence": round(float(conf), 3),
                            })

        for tid in target_ids:
            dets = detections_by_id[tid]
            if not dets:
                logger.warning("No detections found for %s track %d", cam_name, tid)
                continue

            canonical_id = f"{id_prefix}{tid:04d}"
            start_ms = dets[0]["time_ms"]
            end_ms = dets[-1]["time_ms"]
            logger.info("  %s: %d detections from %dms to %dms", canonical_id, len(dets), start_ms, end_ms)

            # Build boxes.jsonl entries for this track
            for d in dets:
                entry = {
                    "track_id": canonical_id,
                    "bytetrack_id": tid,
                    "camera_id": cam_id,
                    "video_id": vid_id,
                    "frame_id": d["frame_id"],
                    "timestamp": d["timestamp"],
                    "bbox": d["bbox"],
                    "confidence": d["confidence"],
                }
                all_boxes_entries.append(entry)

            # Select 3 samples: start, middle, end
            idx_start = 0
            idx_mid = len(dets) // 2
            idx_end = len(dets) - 1

            sample_dets = [dets[idx_start], dets[idx_mid], dets[idx_end]]

            track_details[canonical_id] = {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "sample_dets": sample_dets,
                "video_path": video_path,
                "cam_dir": cfg["crop_cam_dir"],
                "tid": tid,
            }

    # Extract clean crops for the samples
    logger.info("Extracting high quality crops for sample bounding boxes...")
    for canonical_id, info in track_details.items():
        vpath = info["video_path"]
        cam_dir = info["cam_dir"]
        tid = info["tid"]
        track_crop_dir = ROOT / "data/tracking/workspace_3videos" / cam_dir / f"track_{tid:04d}"
        track_crop_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(vpath))
        for s_idx, d in enumerate(info["sample_dets"], 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, d["frame_id"])
            ret, frame = cap.read()
            if ret and frame is not None:
                x1, y1, x2, y2 = d["bbox"]
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_file = track_crop_dir / f"sample_{s_idx:03d}.jpg"
                    cv2.imwrite(str(crop_file), crop)
        cap.release()

    # Update data/attributes/workspace_attributes.auto.json
    ws_file = ROOT / "data/attributes/workspace_attributes.auto.json"
    if ws_file.exists():
        updated_count = 0

        def update_records(records: list[dict]) -> list[dict]:
            nonlocal updated_count
            for r in records:
                if not isinstance(r, dict):
                    continue
                tid = r.get("track_id")
                if tid not in track_details:
                    continue
                detail = track_details[tid]
                r["start_ms"] = detail["start_ms"]
                r["end_ms"] = detail["end_ms"]

                # Update evidence items
                evidence_list = r.get("evidence", [])
                for i, sample_det in enumerate(detail["sample_dets"]):
                    sid = f"sample_{i+1:03d}"
                    matching_ev = next((ev for ev in evidence_list if ev.get("sample_id") == sid), None)
                    if matching_ev is not None:
                        matching_ev["time_ms"] = sample_det["time_ms"]
                        matching_ev["bbox_xyxy"] = sample_det["bbox"]
                    else:
                        evidence_list.append({
                            "sample_id": sid,
                            "time_ms": sample_det["time_ms"],
                            "image_path": f"tracking/workspace_3videos/{detail['cam_dir']}/track_{detail['tid']:04d}/{sid}.jpg",
                            "bbox_xyxy": sample_det["bbox"],
                        })
                r["evidence"] = evidence_list
                updated_count += 1
            return records

        records = update_workspace_attributes(ws_file, update_records)
        logger.info("Updated %d / %d records in %s", updated_count, len(records), ws_file)

    # Save all tracking boxes to data/tracking/metadata/boxes.jsonl
    boxes_file = ROOT / "data/tracking/metadata/boxes.jsonl"
    boxes_file.parent.mkdir(parents=True, exist_ok=True)

    # Read existing boxes for demo/legacy tracks if present, excluding our updated canonical IDs
    existing_lines = []
    if boxes_file.exists():
        for line in boxes_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if item.get("track_id") not in track_details:
                    existing_lines.append(line)
            except Exception:
                pass

    with open(boxes_file, "w", encoding="utf-8") as f:
        for line in existing_lines:
            f.write(line + "\n")
        for entry in all_boxes_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("Saved %d total box entries to %s", len(existing_lines) + len(all_boxes_entries), boxes_file)

    # Also save to data/tracking/workspace_3videos/boxes.jsonl
    ws_boxes_file = ROOT / "data/tracking/workspace_3videos/boxes.jsonl"
    with open(ws_boxes_file, "w", encoding="utf-8") as f:
        for entry in all_boxes_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("Saved %d box entries to %s", len(all_boxes_entries), ws_boxes_file)

    logger.info("All done successfully!")


if __name__ == "__main__":
    main()
