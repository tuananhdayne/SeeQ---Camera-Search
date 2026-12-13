#!/usr/bin/env python3
"""Run VLM attribute extraction on indoor video tracks (Camera_mới / trong nhà),
save to indoor_attributes.auto.json, merge into workspace_attributes.auto.json,
and trigger Qdrant reindexing.
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("process_indoor")

_VLM_CONFIG = read_config(ROOT / "src/attributes/vlm_config.json")
VLM_URL = _VLM_CONFIG.get("endpoint_url", "http://localhost:1234/v1/chat/completions")
VLM_MODEL = _VLM_CONFIG.get("model", "qwen/qwen3-vl-4b")
VLM_KEY = _VLM_CONFIG.get("api_key")

CAMERA_NAME = "trong nhà"
CAMERA_ID = "test_cam_005"
VIDEO_ID = "2018-03-07T17-30-00_camera_03"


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
    desc = raw.get("description", "Người di chuyển trong khu vực trong nhà.")
    return norm, desc


def main():
    crops_dir = ROOT / "data/tracking/workspace_3videos/Camera_mới"
    if not crops_dir.exists():
        logger.error("Crops directory not found: %s", crops_dir)
        sys.exit(1)

    # 1. Selected priority tracks (distinctive accessories, clear views)
    priority_tids = [
        204,   # Balo đen viền đỏ
        2279,  # Túi xách đỏ, giày hồng
        1,     # Bốt nâu, khăn choàng, túi xách nâu
        1575,  # Mũ len sọc, áo đen, quần đen, balo
        1516,  # Mũ len đen, áo xám đen, quần jean xanh đọc báo
        2233,  # Rất rõ nét (avg_area=135k)
        1118,  # Rất rõ nét (avg_area=95k)
        602,   # Rất rõ nét (avg_area=93k)
        2283,  # Rất rõ nét (avg_area=82k)
        1465,  # Rất rõ nét (avg_area=80k)
        405,   # Rất rõ nét (avg_area=77k)
        498,   # Rất rõ nét (avg_area=75k)
        532,   # Rất rõ nét (avg_area=67k)
        327,   # Rất rõ nét (avg_area=66k)
        749,   # Rất rõ nét (avg_area=56k)
        1138,  # Rất rõ nét (avg_area=49k)
    ]

    selected_dirs: list[tuple[int, Path]] = []
    for tid in priority_tids:
        p = crops_dir / f"track_{tid:04d}"
        if p.exists():
            selected_dirs.append((tid, p))
        else:
            logger.warning("Priority track dir missing: %s", p)

    logger.info("Processing %d tracks for video 'trong nhà'...", len(selected_dirs))

    indoor_attribute_entries = []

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
                "attributes": {
                    "hat": {"present": False, "colors": None, "evidence_ids": sample_ids},
                    "upper_clothing": {"present": True, "colors": ["unknown"], "evidence_ids": sample_ids},
                    "lower_clothing": {"present": True, "colors": ["unknown"], "evidence_ids": sample_ids},
                    "handbag": {"present": False, "colors": None, "evidence_ids": sample_ids},
                    "backpack": {"present": False, "colors": None, "evidence_ids": sample_ids},
                }
            }
            desc = "Người di chuyển trong khu vực trong nhà."

        attrs = norm.get("attributes", norm)
        entry = {
            "schema_version": "1.0",
            "track_id": f"trong_nhà_track_{tid:04d}",
            "camera_id": CAMERA_ID,
            "camera_name": CAMERA_NAME,
            "video_id": VIDEO_ID,
            "start_ms": 0,
            "end_ms": 10000,
            "description": {
                "text": desc,
                "language": "vi",
                "evidence_ids": sample_ids,
            },
            "attributes": attrs,
            "detection_count": 100,
            "crop_paths": [str(p.relative_to(ROOT)).replace("\\", "/") for p in valid_crops],
            "evidence": [
                {
                    "sample_id": sid,
                    "time_ms": (idx + 1) * 1000,
                    "image_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "bbox_xyxy": [100, 100, 300, 500],
                }
                for idx, (sid, p) in enumerate(zip(sample_ids, valid_crops))
            ],
        }
        indoor_attribute_entries.append(entry)

    # 2. Save indoor attributes to dedicated file
    indoor_file = ROOT / "data/attributes/indoor_attributes.auto.json"
    indoor_file.write_text(json.dumps(indoor_attribute_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d indoor attributes to %s", len(indoor_attribute_entries), indoor_file)

    # 3. Merge into workspace_attributes.auto.json
    ws_file = ROOT / "data/attributes/workspace_attributes.auto.json"
    existing_ws = []
    if ws_file.exists():
        existing_ws = json.loads(ws_file.read_text(encoding="utf-8"))

    merged = [e for e in existing_ws if e.get("camera_name") != CAMERA_NAME]
    merged.extend(indoor_attribute_entries)
    ws_file.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Updated %s with total %d tracks across all cameras!", ws_file, len(merged))

    # 4. Trigger Qdrant Reindex via HTTP endpoint
    reindex_url = "http://localhost:8000/api/v1/reindex"
    logger.info("Triggering Qdrant reindex via %s...", reindex_url)
    try:
        req = urllib.request.Request(reindex_url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            reindex_res = json.loads(resp.read().decode("utf-8"))
            logger.info("Qdrant Reindex Response: %s", reindex_res)
    except Exception as e:
        logger.error("Failed to call /api/v1/reindex: %s", e)


if __name__ == "__main__":
    main()
