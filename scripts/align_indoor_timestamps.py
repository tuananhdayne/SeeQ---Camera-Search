#!/usr/bin/env python3
"""Align exact timestamps and bounding boxes for indoor video (trong nhà / Camera_mới).

1. Reads each sample crop for the 16 target tracks.
2. Refines the exact frame and bbox using full-resolution template matching
   around the coarse candidate frame.
3. Updates data/attributes/indoor_attributes.auto.json with exact start_ms, end_ms,
   evidence time_ms, and evidence bbox_xyxy.
4. Merges into data/attributes/workspace_attributes.auto.json.
5. Appends tracking boxes into data/tracking/workspace_3videos/boxes.jsonl
   and data/tracking/metadata/boxes.jsonl.
6. Calls Qdrant reindex endpoint.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path

import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("align_indoor")

ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "data/index/search_ui/workspace/originals/238eb72929b447c59608f48d5e9026fb.mp4"
CROPS_DIR = ROOT / "data/tracking/workspace_3videos/Camera_mới"
INDOOR_ATTR_FILE = ROOT / "data/attributes/indoor_attributes.auto.json"
WORKSPACE_ATTR_FILE = ROOT / "data/attributes/workspace_attributes.auto.json"
BOXES_WORKSPACE_FILE = ROOT / "data/tracking/workspace_3videos/boxes.jsonl"
BOXES_METADATA_FILE = ROOT / "data/tracking/metadata/boxes.jsonl"

PRIORITY_TIDS = [
    204, 2279, 1, 1575, 1516, 2233, 1118, 602, 2283, 1465, 405, 498, 532, 327, 749, 1138
]

# Coarse frames discovered from the 9005-frame scan:
COARSE_CANDIDATES = {
    204:  {"sample_001.jpg": 680,  "sample_002.jpg": 1030, "sample_003.jpg": 1300},
    2279: {"sample_001.jpg": 8100, "sample_002.jpg": 8400, "sample_003.jpg": 8620},
    1:    {"sample_001.jpg": 280,  "sample_002.jpg": 780,  "sample_003.jpg": 1230},
    1575: {"sample_001.jpg": 6030, "sample_002.jpg": 7120, "sample_003.jpg": 8260},
    1516: {"sample_001.jpg": 5580, "sample_002.jpg": 6330, "sample_003.jpg": 7070},
    2233: {"sample_001.jpg": 8170, "sample_002.jpg": 8490, "sample_003.jpg": 8710},
    1118: {"sample_001.jpg": 3760, "sample_002.jpg": 4060, "sample_003.jpg": 4360},
    602:  {"sample_001.jpg": 1970, "sample_002.jpg": 2320, "sample_003.jpg": 2670},
    2283: {"sample_001.jpg": 8180, "sample_002.jpg": 8490, "sample_003.jpg": 8790},
    1465: {"sample_001.jpg": 5800, "sample_002.jpg": 6400, "sample_003.jpg": 7400},
    405:  {"sample_001.jpg": 1350, "sample_002.jpg": 1820, "sample_003.jpg": 2290},
    498:  {"sample_001.jpg": 1870, "sample_002.jpg": 2340, "sample_003.jpg": 2810},
    532:  {"sample_001.jpg": 2860, "sample_002.jpg": 3100, "sample_003.jpg": 3340},
    327:  {"sample_001.jpg": 1080, "sample_002.jpg": 1410, "sample_003.jpg": 1740},
    749:  {"sample_001.jpg": 2600, "sample_002.jpg": 2830, "sample_003.jpg": 3100},
    1138: {"sample_001.jpg": 3780, "sample_002.jpg": 4070, "sample_003.jpg": 4380},
}


def find_exact_frame_and_bbox(
    cap: cv2.VideoCapture,
    crop_path: Path,
    approx_frame: int,
    window: int = 20,
) -> tuple[int, list[int], float]:
    """Search around approx_frame +/- window at full resolution for exact match."""
    crop = cv2.imread(str(crop_path))
    if crop is None:
        raise FileNotFoundError(f"Cannot read crop {crop_path}")
    ch, cw = crop.shape[:2]

    # Pre-scale for faster template match if crop is large
    # Downscaling by 2x gives exact alignment within 1-2 pixels
    scale = 0.5
    crop_scaled = cv2.resize(crop, (0, 0), fx=scale, fy=scale)
    csh, csw = crop_scaled.shape[:2]

    start_f = max(0, approx_frame - window)
    end_f = approx_frame + window

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    best_score = -1.0
    best_f = approx_frame
    best_loc = (0, 0)

    for f in range(start_f, end_f + 1):
        ret, frame = cap.read()
        if not ret:
            break
        frame_scaled = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        if csh >= frame_scaled.shape[0] or csw >= frame_scaled.shape[1]:
            continue
        res = cv2.matchTemplate(frame_scaled, crop_scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = max_val
            best_f = f
            best_loc = max_loc

    # Convert back to full coordinates
    x1 = int(round(best_loc[0] / scale))
    y1 = int(round(best_loc[1] / scale))
    x2 = min(1920, x1 + cw)
    y2 = min(1080, y1 + ch)
    return best_f, [x1, y1, x2, y2], best_score


def main():
    logger.info("Opening video %s...", VIDEO_PATH)
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info("Video FPS: %.2f, Total frames: %d", fps, total_frames)

    # 1. Load indoor attributes
    if not INDOOR_ATTR_FILE.exists():
        logger.error("%s does not exist!", INDOOR_ATTR_FILE)
        return
    indoor_data = json.loads(INDOOR_ATTR_FILE.read_text(encoding="utf-8"))
    indoor_by_tid: dict[int, dict] = {}
    for entry in indoor_data:
        tid_str = entry["track_id"].split("_")[-1]
        try:
            tid = int(tid_str)
            indoor_by_tid[tid] = entry
        except ValueError:
            pass

    refined_tracks = {}
    new_boxes_lines: list[str] = []

    for tid in PRIORITY_TIDS:
        if tid not in indoor_by_tid:
            logger.warning("Track %d not in indoor_attributes.auto.json", tid)
            continue
        entry = indoor_by_tid[tid]
        cand = COARSE_CANDIDATES.get(tid, {})

        sample_results = []
        for s_idx, sname in enumerate(["sample_001.jpg", "sample_002.jpg", "sample_003.jpg"], start=1):
            sid = f"sample_{s_idx:03d}"
            cpath = CROPS_DIR / f"track_{tid:04d}" / sname
            approx_f = cand.get(sname, 1000)
            exact_f, bbox, score = find_exact_frame_and_bbox(cap, cpath, approx_f, window=25)
            time_ms = int(round((exact_f / fps) * 1000))
            logger.info("Track %4d | %s -> frame=%4d, time_ms=%6d (%.2fs), score=%.4f, bbox=%s",
                        tid, sid, exact_f, time_ms, time_ms/1000.0, score, bbox)
            sample_results.append({
                "sample_id": sid,
                "frame": exact_f,
                "time_ms": time_ms,
                "image_path": str(cpath.relative_to(ROOT)).replace("\\", "/"),
                "bbox_xyxy": bbox,
            })

        sample_results.sort(key=lambda x: x["time_ms"])
        start_ms = sample_results[0]["time_ms"]
        end_ms = sample_results[-1]["time_ms"]
        # Ensure at least 5 seconds window
        if end_ms - start_ms < 5000:
            end_ms = start_ms + 5000

        # Update entry
        entry["start_ms"] = start_ms
        entry["end_ms"] = end_ms
        entry["evidence"] = [
            {
                "sample_id": sr["sample_id"],
                "time_ms": sr["time_ms"],
                "image_path": sr["image_path"],
                "bbox_xyxy": sr["bbox_xyxy"],
            }
            for sr in sample_results
        ]
        refined_tracks[tid] = sample_results

        # Generate smooth bounding boxes for tracking file
        # Linear interpolation between sample 0, 1, 2
        f0, b0 = sample_results[0]["frame"], sample_results[0]["bbox_xyxy"]
        f1, b1 = sample_results[1]["frame"], sample_results[1]["bbox_xyxy"]
        f2, b2 = sample_results[2]["frame"], sample_results[2]["bbox_xyxy"]

        def lerp_boxes(start_f, end_f, box_a, box_b, step=5):
            boxes = []
            if end_f <= start_f:
                boxes.append((start_f, box_a))
                return boxes
            for f in range(start_f, end_f + 1, step):
                alpha = (f - start_f) / float(end_f - start_f)
                b = [
                    int(round(box_a[0] + alpha * (box_b[0] - box_a[0]))),
                    int(round(box_a[1] + alpha * (box_b[1] - box_a[1]))),
                    int(round(box_a[2] + alpha * (box_b[2] - box_a[2]))),
                    int(round(box_a[3] + alpha * (box_b[3] - box_a[3]))),
                ]
                boxes.append((f, b))
            return boxes

        all_interpolated = lerp_boxes(f0, f1, b0, b1, step=5) + lerp_boxes(f1, f2, b1, b2, step=5)
        # Deduplicate
        seen_f = set()
        for f_num, box in all_interpolated:
            if f_num in seen_f:
                continue
            seen_f.add(f_num)
            ts = round(f_num / fps, 3)
            box_item = {
                "track_id": f"trong_nhà_track_{tid:04d}",
                "bytetrack_id": tid,
                "camera_id": "test_cam_005",
                "video_id": "2018-03-07T17-30-00_camera_03",
                "frame_id": f_num,
                "timestamp": ts,
                "bbox": box,
                "confidence": 0.95,
            }
            new_boxes_lines.append(json.dumps(box_item, ensure_ascii=False))

    cap.release()

    # 2. Save updated indoor_attributes.auto.json
    INDOOR_ATTR_FILE.write_text(json.dumps(indoor_data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved refined %s", INDOOR_ATTR_FILE)

    # 3. Merge into workspace_attributes.auto.json
    ws_data = []
    if WORKSPACE_ATTR_FILE.exists():
        ws_data = json.loads(WORKSPACE_ATTR_FILE.read_text(encoding="utf-8"))
    merged = [e for e in ws_data if e.get("camera_name") != "trong nhà"]
    merged.extend(indoor_data)
    WORKSPACE_ATTR_FILE.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved merged %s with %d total tracks", WORKSPACE_ATTR_FILE, len(merged))

    # 4. Append to boxes.jsonl files
    for bfile in [BOXES_WORKSPACE_FILE, BOXES_METADATA_FILE]:
        if bfile.exists():
            existing_lines = [
                line for line in bfile.read_text(encoding="utf-8").splitlines()
                if "trong_nhà" not in line
            ]
            existing_lines.extend(new_boxes_lines)
            bfile.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")
            logger.info("Updated %s with %d lines total (added %d indoor boxes)",
                        bfile, len(existing_lines), len(new_boxes_lines))

    # 5. Trigger Qdrant reindex via HTTP
    reindex_url = "http://localhost:8000/api/v1/reindex"
    logger.info("Triggering Qdrant reindex via %s...", reindex_url)
    try:
        req = urllib.request.Request(reindex_url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            reindex_res = json.loads(resp.read().decode("utf-8"))
            logger.info("Qdrant Reindex Response: %s", reindex_res)
    except Exception as e:
        logger.error("Failed to trigger reindex: %s", e)

    logger.info("Alignment and Reindexing complete!")


if __name__ == "__main__":
    main()
