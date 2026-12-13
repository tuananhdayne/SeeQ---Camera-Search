#!/usr/bin/env python3
"""Script đồng bộ và quản lý dữ liệu thuộc tính theo camera.

Đọc tất cả các file JSON trong data/attributes/cameras/*.json,
tổng hợp vào data/attributes/workspace_attributes.auto.json
và tùy chọn re-index vào Qdrant Vector DB.

Cách dùng:
    python scripts/sync_attributes.py
    python scripts/sync_attributes.py --reindex
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sync_attributes")

ROOT = Path(__file__).resolve().parents[1]
CAMERAS_DIR = ROOT / "data" / "attributes" / "cameras"
MASTER_FILE = ROOT / "data" / "attributes" / "workspace_attributes.auto.json"


def sync_attributes(reindex: bool = False) -> int:
    """Quét thư mục cameras/ và gộp vào master file."""
    if not CAMERAS_DIR.is_dir():
        logger.error("Thư mục %s không tồn tại!", CAMERAS_DIR)
        return 0

    camera_files = sorted(CAMERAS_DIR.glob("*.json"))
    if not camera_files:
        logger.warning("Không tìm thấy file camera nào trong %s", CAMERAS_DIR)
        return 0

    all_tracks: list[dict] = []
    logger.info("Bắt đầu quét và đồng bộ thuộc tính từ %d camera:", len(camera_files))

    for cf in camera_files:
        try:
            data = json.loads(cf.read_text(encoding="utf-8"))
            tracks = data.get("tracks", data) if isinstance(data, dict) else data
            logger.info("  • %-20s: %2d tracks", cf.name, len(tracks))
            all_tracks.extend(tracks)
        except Exception as exc:
            logger.error("  ✕ Lỗi đọc file %s: %s", cf.name, exc)

    # Ghi ra master file
    MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    MASTER_FILE.write_text(
        json.dumps(all_tracks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("✅ Đã cập nhật master file: %s (Tổng cộng: %d tracks)", MASTER_FILE.name, len(all_tracks))

    if reindex:
        logger.info("Đang lập chỉ mục lại vào Qdrant Vector DB...")
        from src.services.qdrant_service import get_qdrant_service

        service = get_qdrant_service()
        service.recreate_collection()
        indexed_count = service.index_tracks(all_tracks)
        logger.info("✅ Nạp thành công %d tracks vào Qdrant!", indexed_count)

    return len(all_tracks)


def main():
    parser = argparse.ArgumentParser(description="Đồng bộ thuộc tính từ data/attributes/cameras/")
    parser.add_argument("--reindex", action="store_true", help="Re-index toàn bộ tracks vào Qdrant Vector DB")
    args = parser.parse_args()

    count = sync_attributes(reindex=args.reindex)
    print(f"\nHoàn tất! Tổng cộng {count} tracks đã được đồng bộ.")


if __name__ == "__main__":
    main()
