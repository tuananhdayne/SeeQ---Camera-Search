#!/usr/bin/env python3
"""Script to extract attributes for workspace camera videos (cầu thang, cửa trước, cửa sau)
using Qwen3-VL-4B via LM Studio, and export to data/attributes/workspace_attributes.auto.json.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

# Add project root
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
logger = logging.getLogger("extract_workspace_attributes")

_VLM_CONFIG = read_config(ROOT / "src/attributes/vlm_config.json")
VLM_URL = _VLM_CONFIG.get("endpoint_url", "http://localhost:20128/v1/chat/completions")
VLM_MODEL = _VLM_CONFIG.get("model", "ag/gemini-2.5-flash")
VLM_KEY = _VLM_CONFIG.get("api_key")

CAMERA_META = {
    "cầu_thang": {
        "camera_id": "test_cam_001",
        "video_id": "15396176_1920_1080_25fps",
        "camera_name": "cầu thang",
    },
    "cửa_trước": {
        "camera_id": "test_cam_002",
        "video_id": "2018-03-07.16-50-00.16-55-00.admin.G329.r13",
        "camera_name": "cửa trước",
    },
    "cửa_sau": {
        "camera_id": "test_cam_003",
        "video_id": "2018-03-07.16-55-00.17-00-00.admin.G329.r13",
        "camera_name": "cửa sau",
    },
}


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
    desc = raw.get("description", "Người di chuyển trong tầm quét camera.")
    return norm, desc


def main():
    crops_root = ROOT / "data/tracking/workspace_3videos"
    bench_file = ROOT / "benchmarks/3videos_benchmark_results.json"

    # 1. Khởi tạo danh sách kết quả với 6 tracks đã chạy benchmark
    existing_samples = {}
    if bench_file.exists():
        try:
            b_data = json.loads(bench_file.read_text(encoding="utf-8"))
            for s in b_data.get("vlm", {}).get("samples", []):
                tid = s.get("track_id")
                if tid:
                    existing_samples[tid] = s
            logger.info("Loaded %d pre-computed VLM samples from benchmark results", len(existing_samples))
        except Exception as e:
            logger.warning("Could not load benchmark results: %e", e)

    # 2. Thu thập các track tiêu biểu cần xử lý
    target_tracks = [
        # cửa_trước
        ("cửa_trước", "track_0001", 97),
        ("cửa_trước", "track_0002", 106),
        ("cửa_trước", "track_0005", 32),
        # cửa_sau
        ("cửa_sau", "track_0004", 216),  # Áo len trắng, mũ, túi xách
        ("cửa_sau", "track_0017", 246),
        ("cửa_sau", "track_0003", 185),
        ("cửa_sau", "track_0001", 59),
        ("cửa_sau", "track_0035", 53),
        ("cửa_sau", "track_0033", 41),
        ("cửa_sau", "track_0029", 37),
        ("cửa_sau", "track_0038", 32),
        # cầu_thang
        ("cầu_thang", "track_0001", 595),
        ("cầu_thang", "track_0009", 232),
        ("cầu_thang", "track_0006", 231),
        ("cầu_thang", "track_0013", 229),
        ("cầu_thang", "track_0004", 145),
    ]

    all_records = []

    for cam_dir_name, track_subdir, det_count in target_tracks:
        track_dir = crops_root / cam_dir_name / track_subdir
        if not track_dir.is_dir():
            logger.warning("Track dir missing: %s", track_dir)
            continue

        crop_paths = sorted(track_dir.glob("sample_*.jpg"))
        if len(crop_paths) < 3:
            logger.warning("Not enough crops in %s", track_dir)
            continue

        sample_ids = [f"sample_{i:03d}" for i in range(1, len(crop_paths) + 1)]
        cam_meta = CAMERA_META[cam_dir_name]
        camera_id = cam_meta["camera_id"]
        video_id = cam_meta["video_id"]
        canonical_track_id = f"{cam_meta['camera_name']}_{track_subdir}"

        # Force fresh VLM inference with updated prompt to extract clear accessory colors
        if False and canonical_track_id in existing_samples:
            logger.info("Using cached VLM result for %s", canonical_track_id)
            cached = existing_samples[canonical_track_id]
            norm_attrs = cached.get("attributes", {}).get("attributes", cached.get("attributes", {}))
            desc_text = cached.get("description", "")
            if isinstance(desc_text, dict):
                desc_text = desc_text.get("text", "")
        else:
            logger.info("Calling VLM for %s / %s (%d detections)...", cam_dir_name, track_subdir, det_count)
            try:
                t0 = time.perf_counter()
                norm_attrs, desc_text = call_vlm(crop_paths, sample_ids)
                elapsed = time.perf_counter() - t0
                logger.info("  -> Done in %.2fs: %s", elapsed, desc_text)
            except Exception as e:
                logger.error("VLM failed for %s: %s", track_dir, e)
                continue

        desc_lower = str(desc_text).lower()
        if any(k in desc_lower for k in ("không có người", "không thấy người", "không phát hiện người", "no person")):
            logger.info("  -> Skipping track %s: VLM detected no person", canonical_track_id)
            continue

        # Lấy mốc thời gian và bounding box thực tế từ boxes.jsonl
        boxes_file = ROOT / "data/tracking/metadata/boxes.jsonl"
        track_boxes = []
        if boxes_file.exists():
            for line in boxes_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    b_entry = json.loads(line)
                    if b_entry.get("track_id") == canonical_track_id:
                        track_boxes.append(b_entry)
                except Exception:
                    pass

        track_boxes.sort(key=lambda b: (b.get("timestamp", 0), b.get("frame_id", 0)))
        if track_boxes:
            start_ms = round(track_boxes[0]["timestamp"] * 1000)
            end_ms = round(track_boxes[-1]["timestamp"] * 1000)
            n_b = len(track_boxes)
            chosen_boxes = [track_boxes[0], track_boxes[n_b // 2], track_boxes[-1]]
        else:
            start_ms = 0
            end_ms = det_count * 100
            chosen_boxes = []

        evidence_items = []
        for i, (sid, p) in enumerate(zip(sample_ids, crop_paths)):
            rel_path = str(p.relative_to(ROOT / "data"))
            if i < len(chosen_boxes):
                ev_time_ms = round(chosen_boxes[i]["timestamp"] * 1000)
                ev_bbox = chosen_boxes[i].get("bbox", [100, 100, 300, 500])
            else:
                ev_time_ms = start_ms
                ev_bbox = [100, 100, 300, 500]
            evidence_items.append({
                "sample_id": sid,
                "time_ms": ev_time_ms,
                "image_path": rel_path,
                "bbox_xyxy": ev_bbox,
            })

        record = {
            "schema_version": "1.0",
            "camera_id": camera_id,
            "camera_name": cam_meta["camera_name"],
            "video_id": video_id,
            "run_id": "run_workspace_3v",
            "track_id": canonical_track_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "attributes": norm_attrs.get("attributes", norm_attrs),
            "description": {
                "text": desc_text,
                "language": "vi",
                "evidence_ids": sample_ids,
            },
            "evidence": evidence_items,
        }
        all_records.append(record)

    out_file = ROOT / "data/attributes/workspace_attributes.auto.json"
    camera_ids = {camera["camera_id"] for camera in CAMERA_META.values()}
    merged = update_workspace_attributes(
        out_file,
        lambda existing: [
            row for row in existing if not isinstance(row, dict) or row.get("camera_id") not in camera_ids
        ] + all_records,
    )
    logger.info("Saved %d records to %s (%d total)", len(all_records), out_file, len(merged))


if __name__ == "__main__":
    main()
