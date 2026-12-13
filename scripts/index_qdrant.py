#!/usr/bin/env python3
"""CLI Script to index person track attributes into Qdrant Vector DB with Hybrid Vectors (BM25 + Cosine).

Usage:
    python scripts/index_qdrant.py
    python scripts/index_qdrant.py --input data/attributes/street_attributes.auto.json
    python scripts/index_qdrant.py --query "người mặc áo thun xanh đeo balo"
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.qdrant_service import get_qdrant_service


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "tracks" in data:
            return data["tracks"]
        return [data]
    elif path.suffix in (".jsonl", ".txt"):
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index tracks into Qdrant Hybrid Search")
    default_inputs = []
    cameras_dir = Path("data/attributes/cameras")
    if cameras_dir.is_dir():
        default_inputs.extend(sorted(cameras_dir.glob("*.json")))
    for legacy_p in (Path("data/attributes/workspace_attributes.auto.json"), Path("data/attributes/demo_attributes.auto.json"), Path("data/attributes/garage_attributes.auto.json")):
        if legacy_p.is_file():
            default_inputs.append(legacy_p)

    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        nargs="*",
        default=default_inputs,
        help="Path(s) to attributes JSON or JSONL files (default: demo, garage, and cameras attributes)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        default=True,
        help="Recreate Qdrant collection from scratch before indexing (default: True)",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Run a test query immediately after indexing",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "bm25"],
        default="hybrid",
        help="Search mode for testing (default: hybrid)",
    )
    args = parser.parse_args()

    service = get_qdrant_service()
    if args.recreate:
        print(f"🔄 Đang tạo mới collection '{service.collection_name}'...")
        service.recreate_collection()

    all_records: list[dict] = []
    cam_stats: dict[str, int] = {}
    seen_track_ids: set[tuple[str, str, str, str]] = set()

    files_to_load: list[Path] = []
    for p in args.input:
        if p.is_dir():
            files_to_load.extend(sorted(p.glob("*.json")))
        else:
            files_to_load.append(p)

    for file_path in files_to_load:
        if not file_path.exists():
            print(f"⚠️ Bỏ qua file không tồn tại: {file_path}")
            continue
        print(f"📦 Đang nạp dữ liệu từ: {file_path}")
        records = load_records(file_path)
        valid_records = []
        for r in records:
            tid = r.get("track_id")
            if tid:
                key = (r.get("camera_id", ""), r.get("video_id", ""), r.get("run_id") or "run_001", tid)
                if key in seen_track_ids:
                    continue
                seen_track_ids.add(key)
            valid_records.append(r)
            cam = r.get("camera_id", "unknown")
            cam_stats[cam] = cam_stats.get(cam, 0) + 1
        print(f"   -> Đọc được {len(valid_records)} tracks từ {file_path.name}")
        all_records.extend(valid_records)

    print(f"\n📊 Tổng cộng: {len(all_records)} tracks từ {len(cam_stats)} camera: {cam_stats}")
    print(f"🚀 Bắt đầu lập chỉ mục vào Qdrant (Collection: {service.collection_name})...")
    indexed_count = service.index_tracks(all_records)
    print(f"🎉 Hoàn thành! Đã lập chỉ mục {indexed_count} bản ghi hợp lệ vào Qdrant.\n")

    test_query = args.query or "tìm cho tôi người mặc quần màu xanh đi"
    print(f"🔍 Thử nghiệm tìm kiếm ({args.mode.upper()} + RERANK): '{test_query}'")
    if args.mode == "hybrid":
        results = service.hybrid_search(test_query, limit=5, rerank=True)
    elif args.mode == "dense":
        results = service.dense_search(test_query, limit=5, rerank=True)
    else:
        results = service.bm25_search(test_query, limit=5, rerank=True)

    print(f"📊 Tìm thấy {len(results)} kết quả phù hợp:")
    for rank, item in enumerate(results, 1):
        rerank_info = f" | Rerank: {item.rerank_score:.4f}" if item.rerank_score is not None else ""
        print(f"  [{rank}] Score: {item.score:.4f}{rerank_info} | Track: {item.track_id} (Cam: {item.camera_id})")
        print(f"      Mô tả: {item.description}")
        print(f"      Thuộc tính: 🧢 hat={item.attributes.get('hat', {}).get('present')}, "
              f"👕 upper={item.attributes.get('upper_clothing', {}).get('colors')}, "
              f"👖 lower={item.attributes.get('lower_clothing', {}).get('colors')}, "
              f"🎒 backpack={item.attributes.get('backpack', {}).get('present')}")


if __name__ == "__main__":
    main()
