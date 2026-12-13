"""Search tools for LangGraph agent using Qdrant Hybrid Search (BM25 + Cosine)."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from src.services.qdrant_service import (
    get_qdrant_service,
)


def _resolve_camera_name(camera_id: str, video_id: str, track_id: str = "") -> str:
    """Ánh xạ camera_id, video_id, track_id sang tên camera thực tế do người dùng đặt trong workspace library."""
    if track_id:
        t_low = track_id.lower()
        if "cầu thang" in t_low or "cầu_thang" in t_low:
            return "Cầu thang"
        if "cửa trước" in t_low or "cửa_trước" in t_low:
            return "Cửa trước"
        if "cửa sau" in t_low or "cửa_sau" in t_low:
            return "Cửa sau"
        if "nhà xe" in t_low or "nhà_xe" in t_low:
            return "Nhà xe"
        if "trong nhà" in t_low or "trong_nhà" in t_low:
            return "Trong nhà"
        if "demo" in t_low:
            return "Đường phố"

    try:
        from src.config import get_workspace_library_path
        lib_path = get_workspace_library_path()
        if lib_path.is_file():
            data = json.loads(lib_path.read_text(encoding="utf-8"))
            cameras = data.get("cameras", [])
            assets_by_id = {a["asset_id"]: a for a in data.get("assets", [])}

            # 1. Khớp chính xác camera_id
            for cam in cameras:
                if cam.get("camera_id") == camera_id:
                    return cam.get("name", camera_id)

            # 2. Khớp qua asset trực thuộc (source_camera_id, source_video_id, asset_id hoặc video title)
            c_lower = (camera_id or "").strip().lower()
            v_lower = (video_id or "").strip().lower()
            clean_v = v_lower.replace("test_video_", "").replace(".mp4", "").strip() if v_lower else ""

            for cam in cameras:
                for aid in cam.get("asset_ids", []):
                    asset = assets_by_id.get(aid)
                    if not asset:
                        continue
                    a_id = str(aid).strip().lower()
                    a_cam = (asset.get("source_camera_id") or "").strip().lower()
                    a_vid = (asset.get("source_video_id") or "").strip().lower()
                    a_title = (asset.get("title") or "").strip().lower()

                    # So khớp chính xác ID camera
                    cam_matched = bool(c_lower and (c_lower == a_cam or c_lower == a_id))

                    # So khớp video theo ID chính xác hoặc title
                    vid_matched = bool(
                        v_lower and (v_lower == a_vid or v_lower == a_id or v_lower == a_title)
                    ) or bool(
                        clean_v and (clean_v == a_vid or clean_v == a_title or (len(clean_v) >= 4 and clean_v in a_title))
                    )

                    if cam_matched or vid_matched:
                        return cam.get("name", camera_id)

            # 3. Khớp qua tiền tố trong track_id (ví dụ: Cam04_track_..., Cam05_track_...)
            if track_id:
                t_lower = track_id.lower()
                for cam in cameras:
                    cname = cam.get("name", "")
                    if cname and (t_lower.startswith(cname.lower()) or f"_{cname.lower()}_" in f"_{t_lower}_"):
                        return cname
    except Exception:
        pass

    # Nếu không khớp bất kỳ camera nào trong catalog, tuyệt đối không gán bừa về camera đầu tiên
    if track_id and "_track_" in track_id:
        prefix = track_id.split("_track_")[0].replace("_", " ").strip()
        if prefix and prefix.lower() not in ("camera mới", "demo cam"):
            return prefix

    return camera_id.replace("_", " ").title() if camera_id else "Camera"


def resolve_workspace_camera_ids(camera_ids: list[str] | str | None) -> list[str] | None:
    """Chuyển đổi danh sách camera_id từ Workspace UI (UUID hoặc tên) sang camera_id trong Qdrant."""
    if not camera_ids:
        return None
    ids = [camera_ids] if isinstance(camera_ids, str) else list(camera_ids)
    if not ids:
        return None

    mapped: set[str] = set()
    try:
        from src.config import get_workspace_library_path
        lib_path = get_workspace_library_path()
        if lib_path.is_file():
            data = json.loads(lib_path.read_text(encoding="utf-8"))
            assets_by_id = {a.get("asset_id"): a for a in data.get("assets", [])}
            cameras = data.get("cameras", [])

            for cid in ids:
                cid_str = str(cid).strip()
                cid_lower = cid_str.lower()
                matched_cam = None

                # Tìm camera theo camera_id hoặc name trong workspace catalog
                for cam in cameras:
                    c_id = str(cam.get("camera_id", ""))
                    c_name = str(cam.get("name", ""))
                    if cid_lower == c_id.lower() or cid_lower == c_name.lower():
                        matched_cam = cam
                        break

                if matched_cam:
                    # Thu thập camera_id và tên camera trong catalog
                    mapped.add(matched_cam.get("camera_id", cid_str))
                    if matched_cam.get("name"):
                        mapped.add(matched_cam["name"])

                    # Thu thập định danh các asset (video nguồn) trực thuộc camera này
                    for aid in matched_cam.get("asset_ids", []):
                        aid_str = str(aid).strip()
                        mapped.add(aid_str)
                        # Thêm mã camera tự sinh cam_xxxx nếu video được ingest trước khi gán vào camera
                        clean_aid = aid_str.replace("asset-", "")
                        if len(clean_aid) >= 8:
                            mapped.add(f"cam_{clean_aid[:8]}")

                        asset = assets_by_id.get(aid)
                        if asset:
                            if asset.get("source_camera_id"):
                                mapped.add(asset["source_camera_id"])
                            if asset.get("source_video_id"):
                                mapped.add(asset["source_video_id"])
                            elif asset.get("title"):
                                # Chỉ dùng stem làm fallback nếu source_video_id chưa được lưu
                                mapped.add(Path(str(asset["title"])).stem)
                            if asset.get("title"):
                                mapped.add(str(asset["title"]).strip())
                else:
                    mapped.add(cid_str)
        else:
            mapped.update(ids)
    except Exception:
        mapped = set(ids)

    return list(mapped) if mapped else None


_BOXES_CACHE = None

def _get_boxes_cache() -> dict[str, list[dict]]:
    global _BOXES_CACHE
    if _BOXES_CACHE is not None:
        return _BOXES_CACHE
    cache = defaultdict(list)
    from src.config import get_data_root
    root = get_data_root()
    candidates = [
        root / "tracking" / "workspace_3videos" / "boxes.jsonl",
        root / "tracking" / "metadata" / "boxes.jsonl",
        root / "tracking" / "demo" / "metadata" / "boxes.jsonl",
    ]
    for p in candidates:
        if p.is_file():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        item = json.loads(line)
                        raw_tid = item.get("track_id", "")
                        if raw_tid:
                            cache[raw_tid].append(item)
                            norm_tid = raw_tid.strip().replace(" ", "_").lower()
                            if norm_tid != raw_tid:
                                cache[norm_tid].append(item)
            except Exception:
                pass
    _BOXES_CACHE = cache
    return cache


def _find_track_boxes(track_id: str) -> list[dict]:
    cache = _get_boxes_cache()
    if track_id in cache:
        return cache[track_id]
    norm = track_id.strip().replace(" ", "_").lower()
    if norm in cache:
        return cache[norm]

    # Giữ đúng camera scope khi fallback bằng số hiệu track
    cam_prefixes = ["cầu_thang", "cầu thang", "cửa_trước", "cửa trước", "cửa_sau", "cửa sau", "nhà_xe", "nhà xe", "trong_nhà", "trong nhà", "demo_cam"]
    track_cam = None
    for cp in cam_prefixes:
        if cp in norm:
            track_cam = cp.replace(" ", "_")
            break

    clean_digits = "".join(filter(str.isdigit, track_id))
    if clean_digits:
        target_num = clean_digits.lstrip("0")
        for k, v in cache.items():
            k_norm = k.strip().replace(" ", "_").lower()
            if track_cam and track_cam not in k_norm:
                continue
            k_digits = "".join(filter(str.isdigit, k)).lstrip("0")
            if k_digits == target_num and (clean_digits in k_norm):
                return v
    return []


def build_workspace_match(item: Any, camera_name: str | None = None) -> dict[str, Any]:
    """Chuyển đổi SearchResultItem sang cấu trúc chuẩn WorkspaceMatch cho Web UI."""
    camera_id = item.camera_id or "demo_cam_001"
    video_id = item.video_id or "demo_video1"
    run_id = getattr(item, "run_id", None) or "run_001"
    track_id = item.track_id
    if not camera_name:
        camera_name = _resolve_camera_name(camera_id, video_id, track_id)

    # 1. Trích xuất danh sách evidence & mốc thời gian thực tế
    real_boxes = _find_track_boxes(track_id)
    raw_start_ms = getattr(item, "start_ms", None)
    raw_end_ms = getattr(item, "end_ms", None)

    if real_boxes:
        box_start_ms = round(real_boxes[0].get("timestamp", 0) * 1000)
        box_end_ms = round(real_boxes[-1].get("timestamp", 0) * 1000)
        if raw_start_ms is None or raw_start_ms == 0 or (raw_end_ms is not None and raw_end_ms <= box_start_ms):
            final_start_ms = box_start_ms
            final_end_ms = box_end_ms
        else:
            final_start_ms = raw_start_ms
            final_end_ms = raw_end_ms if raw_end_ms is not None else box_end_ms
    else:
        final_start_ms = raw_start_ms or 0
        final_end_ms = raw_end_ms or 10000

    evidence_list = []
    has_valid_evidence = False
    if getattr(item, "evidence", None):
        for ev in item.evidence:
            sid = ev.get("sample_id", "sample_001")
            t_ms = ev.get("time_ms", final_start_ms)
            bbox = ev.get("bbox_xyxy")
            if bbox and bbox != [100, 100, 300, 500]:
                has_valid_evidence = True
            img_p = ev.get("image_path", "")
            evidence_list.append({
                "sample_id": sid,
                "time_ms": t_ms,
                "image_path": img_p,
                "bbox_xyxy": bbox,
            })

    # Nếu evidence thiếu hoặc dùng bbox dummy [100, 100, 300, 500], tra cứu trực tiếp từ boxes.jsonl
    if not has_valid_evidence:
        if real_boxes:
            n = len(real_boxes)
            samples = [real_boxes[0], real_boxes[n // 2], real_boxes[-1]]
            evidence_list = []
            for i, s in enumerate(samples, 1):
                evidence_list.append({
                    "sample_id": f"sample_{i:03d}",
                    "time_ms": round(s.get("timestamp", 0) * 1000),
                    "image_path": s.get("crop_path", f"frames/{track_id}/sample_{i:03d}.jpg"),
                    "bbox_xyxy": s.get("bbox"),
                })
        elif not evidence_list:
            dur = max(1000, final_end_ms - final_start_ms)
            for i in range(1, 4):
                evidence_list.append({
                    "sample_id": f"sample_{i:03d}",
                    "time_ms": int(final_start_ms + (i - 1) * (dur / 3)),
                    "image_path": f"frames/{track_id}/sample_{i:03d}.jpg",
                    "bbox_xyxy": None,
                })

    preview_sid = evidence_list[0]["sample_id"]
    preview_tms = evidence_list[0]["time_ms"]

    is_demo = "demo" in str(video_id).lower() or "demo" in str(camera_id).lower()
    frame_w = 1280 if is_demo else 1920
    frame_h = 720 if is_demo else 1080

    # 2. Xây dựng danh sách media cho preview
    sample_media = []
    for ev in evidence_list:
        sid = ev["sample_id"]
        t_ms = ev.get("time_ms", 0)
        b = ev.get("bbox_xyxy")
        b_str = f"&bbox={int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}" if b and len(b) == 4 else ""
        sample_media.append({
            "sample_id": sid,
            "url": (
                f"/api/v1/workspace/records/{camera_id}/{video_id}/{run_id}/{track_id}/samples/{sid}/media"
                if str(video_id).startswith("asset-")
                else f"/api/v1/search/cameras/{camera_id}/videos/{video_id}/runs/{run_id}/tracks/{track_id}/samples/{sid}/media?t_ms={t_ms}{b_str}"
            ),
            "metadata": {
                "image_kind": "frame",
                "frame_width": frame_w,
                "frame_height": frame_h,
            },
            "available": True,
        })

    # 3. Chuẩn hóa tên Camera hiển thị
    if not camera_name:
        camera_name = _resolve_camera_name(camera_id, video_id)
    score = getattr(item, "rerank_score", None) or getattr(item, "score", 0.0)

    # 4. Playlist context phục vụ tua lại video
    resolved_asset_id = video_id
    try:
        from src.config import get_workspace_library_path
        lib_path = get_workspace_library_path()
        if lib_path.is_file():
            lib_data = json.loads(lib_path.read_text(encoding="utf-8"))
            for a in lib_data.get("assets", []):
                aid = a.get("asset_id")
                atitle = a.get("title", "")
                if (
                    aid == video_id
                    or atitle == video_id
                    or Path(atitle).stem == video_id
                    or (video_id and atitle.lower().startswith(str(video_id).lower()))
                ):
                    resolved_asset_id = aid
                    break
    except Exception:
        pass

    playlist_contexts = [
        {
            "camera_id": camera_id,
            "camera_name": camera_name,
            "asset_id": resolved_asset_id,
            "position": 0,
            "offset_ms": 0,
            "local_time_range": {"start_ms": final_start_ms, "end_ms": final_end_ms},
            "matched_conditions": [],
            "preview_sample_id": preview_sid,
            "preview_time_ms": preview_tms,
            "video_time_ms": preview_tms,
            "semantic_score": score,
        }
    ]

    raw_attrs = getattr(item, "attributes", {}) or {}

    def _extract_attr_val(attr_name: str) -> dict[str, Any]:
        val = raw_attrs.get(attr_name, {})
        if isinstance(val, dict):
            pres = val.get("present")
            raw_c = val.get("colors")
            colors = [raw_c] if isinstance(raw_c, str) else (raw_c if isinstance(raw_c, list) else None)
            return {"present": pres, "colors": colors, "evidence_ids": [preview_sid]}
        elif isinstance(val, bool):
            return {"present": val, "colors": None, "evidence_ids": [preview_sid]}
        elif isinstance(val, str):
            return {"present": True, "colors": [val], "evidence_ids": [preview_sid]}
        return {"present": bool(val) if val is not None else None, "colors": None, "evidence_ids": [preview_sid]}

    record = {
        "schema_version": "1.0",
        "camera_id": camera_id,
        "camera_name": camera_name,
        "video_id": video_id,
        "run_id": run_id,
        "track_id": track_id,
        "object_type": getattr(item, "object_type", "person"),
        "object_class": getattr(item, "object_class", "person"),
        "detector_class_id": getattr(item, "detector_class_id", None),
        "vehicle_attributes": getattr(item, "vehicle_attributes", {}),
        "start_ms": final_start_ms,
        "end_ms": final_end_ms,
        "attributes": {
            "hat": _extract_attr_val("hat"),
            "upper_clothing": _extract_attr_val("upper_clothing"),
            "lower_clothing": _extract_attr_val("lower_clothing"),
            "handbag": _extract_attr_val("handbag"),
            "backpack": _extract_attr_val("backpack"),
            "shoes": _extract_attr_val("shoes"),
        },
        "description": {
            "text": getattr(item, "description", "") or "Đối tượng di chuyển trong tầm quét camera",
            "language": "vi",
            "evidence_ids": [preview_sid],
        },
        "evidence": evidence_list,
    }

    return {
        "record": record,
        "person_group_id": getattr(item, "global_id", None),
        "sample_media": sample_media,
        "preview_sample_id": preview_sid,
        "semantic_score": score,
        "rerank_score": getattr(item, "rerank_score", None),
        "match_group": getattr(item, "match_group", None),
        "match_ratio": getattr(item, "match_ratio", None),
        "playlist_contexts": playlist_contexts,
        "matched_conditions": [],
    }


@tool
def search_person_tracks(
    query: str,
    limit: int = 5,
    camera_id: str | None = None,
    camera_ids: list[str] | None = None,
    time_range: dict[str, Any] | None = None,
    filter_attributes: dict[str, Any] | None = None,
) -> str:
    """Tìm kiếm đối tượng người qua đặc điểm ngoại hình, trang phục, phụ kiện bằng Qdrant Hybrid Search (BM25 + Cosine).

    Args:
        query: Mô tả đặc điểm cần tìm (ví dụ: 'người mặc áo xanh đeo balo', 'áo kẻ caro quần xám', 'đội mũ bảo hiểm')
        limit: Số lượng kết quả tối đa (mặc định 5)
        camera_id: Lọc theo mã camera cụ thể (tùy chọn)
        camera_ids: Danh sách mã camera cần lọc (tùy chọn)
        time_range: Khoảng thời gian lọc (start_ms, end_ms)
        filter_attributes: Bộ lọc cấu trúc thuộc tính bóc tách từ câu hỏi (ví dụ: {'upper_clothing': 'white', 'lower_clothing': 'black', 'backpack': True, 'hat': False})

    Returns:
        JSON string chứa danh sách các track phù hợp nhất kèm mô tả, camera, thời gian, điểm số và cấu trúc matches phục vụ xem lại trên UI.
    """
    service = get_qdrant_service()
    filters = dict(filter_attributes) if filter_attributes else {}
    target_object = filters.get("object_type")
    if not target_object:
        import re
        if (
            filters.get("object_classes")
            or filters.get("vehicle_colors")
            or re.search(r"\b(?:xe|o to|ô tô|xe may|xe máy|xe tai|xe tải|bus|bicycle|oto)\b", query, re.I)
        ):
            target_object = "vehicle"
        else:
            target_object = "person"
    filters["object_type"] = target_object
    if camera_ids:
        filters["camera_ids"] = camera_ids
    elif camera_id:
        filters["camera_id"] = camera_id
    if time_range:
        filters["time_range"] = time_range

    appearance_keys = ("upper_clothing", "lower_clothing", "hat", "backpack", "handbag", "shoes", "vehicle_colors", "object_classes")
    n_appearance_attrs = sum(1 for k in appearance_keys if filters.get(k) is not None)

    from src.config import get_settings

    rerank_threshold = getattr(get_settings(), "rerank_score_threshold", 0.50)

    show_all = bool(
        (filter_attributes and filter_attributes.get("show_all_confirmed"))
        or (filters and filters.get("show_all_confirmed"))
    )

    # Nếu truy vấn chỉ có 1 thuộc tính hoặc người dùng chọn xem hết, lấy tối đa (100) để kiểm tra / hiển thị
    search_limit = 100 if (n_appearance_attrs == 1 or show_all) else limit
    results = service.prioritized_two_stage_search(
        query=query,
        limit=search_limit,
        camera_id=camera_id,
        camera_ids=camera_ids,
        filter_attributes=filters,
        rerank_threshold=rerank_threshold,
    )

    if not results:
        return json.dumps({
            "status": "no_results",
            "message": f"Không tìm thấy đối tượng nào khớp với: '{query}'",
            "tracks": [],
            "matches": [],
        }, ensure_ascii=False)

    # Đối với truy vấn có đúng 1 thuộc tính:
    # - Nếu số người khớp cứng (hard_filter) > 20: hỏi thêm thuộc tính để thu hẹp tìm kiếm,
    #   TRỪ KHI người dùng đã chọn xem hết (show_all_confirmed = True).
    # - Nếu số người khớp cứng <= 20: trả về bình thường (các kết quả hard_filter đứng đầu, hybrid theo sau).
    hard_filter_count = sum(1 for r in results if getattr(r, "match_group", None) == "hard_filter")
    if n_appearance_attrs == 1 and hard_filter_count > 20 and not show_all:
        return json.dumps({
            "status": "needs_clarification",
            "total_found": len(results),
            "n_attributes": 1,
            "message": f"Hệ thống phát hiện {hard_filter_count} đối tượng khớp chính xác đặc điểm này (vượt quá 20 người). Bạn có muốn bổ sung thêm đặc điểm để thu hẹp kết quả, hay muốn xem tất cả?",
            "tracks": [],
            "matches": [],
        }, ensure_ascii=False, indent=2)

    # Cắt theo limit (mặc định lấy 20 kết quả hàng đầu nếu chưa xác nhận xem hết)
    if not show_all and limit < 20:
        results = results[:20]

    output = []
    matches = []
    allowed_cams = set([str(c).lower().strip() for c in camera_ids]) if camera_ids else ({str(camera_id).lower().strip()} if camera_id else None)

    for item in results:
        # Lọc đúng loại đối tượng theo yêu cầu (người vs phương tiện)
        item_obj = getattr(item, "object_type", None) or "person"
        if target_object and item_obj != target_object:
            continue

        raw_attrs = getattr(item, "attributes", {}) or {}
        cid = getattr(item, "camera_id", "demo_cam_001")
        vid = getattr(item, "video_id", "demo_video1")
        resolved_name = _resolve_camera_name(cid, vid, item.track_id)

        # Nếu có lọc camera, kiểm tra nghiêm ngặt đối tượng có thuộc camera đó không
        if allowed_cams:
            item_cam_identifiers = {
                cid.lower().strip(),
                vid.lower().strip(),
                resolved_name.lower().strip(),
                str(getattr(item, "camera_name", "")).lower().strip(),
            }
            if not item_cam_identifiers.intersection(allowed_cams):
                continue

        start_s = (item.start_ms or 0) / 1000
        end_s = (item.end_ms or 0) / 1000
        m_start = f"{int(start_s // 60):02d}:{int(start_s % 60):02d}"
        m_end = f"{int(end_s // 60):02d}:{int(end_s % 60):02d}"
        time_str = f"{m_start}–{m_end} ({start_s:.1f}s–{end_s:.1f}s)"
        output.append({
            "track_id": item.track_id,
            "camera_id": cid,
            "camera_name": resolved_name,
            "video_id": vid,
            "time_range": time_str,
            "start_ms": item.start_ms,
            "end_ms": item.end_ms,
            "score": round(item.score, 4),
            "rerank_score": round(item.rerank_score, 4) if item.rerank_score is not None else None,
            "match_group": getattr(item, "match_group", None),
            "match_ratio": getattr(item, "match_ratio", None),
            "description": item.description,
            "attributes": {
                "hat": raw_attrs.get("hat", {}).get("colors") if isinstance(raw_attrs.get("hat"), dict) and raw_attrs.get("hat", {}).get("colors") else (raw_attrs.get("hat", {}).get("present") if isinstance(raw_attrs.get("hat"), dict) else raw_attrs.get("hat")),
                "upper_clothing": raw_attrs.get("upper_clothing", {}).get("colors") if isinstance(raw_attrs.get("upper_clothing"), dict) else raw_attrs.get("upper_clothing"),
                "lower_clothing": raw_attrs.get("lower_clothing", {}).get("colors") if isinstance(raw_attrs.get("lower_clothing"), dict) else raw_attrs.get("lower_clothing"),
                "backpack": raw_attrs.get("backpack", {}).get("colors") if isinstance(raw_attrs.get("backpack"), dict) and raw_attrs.get("backpack", {}).get("colors") else (raw_attrs.get("backpack", {}).get("present") if isinstance(raw_attrs.get("backpack"), dict) else raw_attrs.get("backpack")),
                "handbag": raw_attrs.get("handbag", {}).get("colors") if isinstance(raw_attrs.get("handbag"), dict) and raw_attrs.get("handbag", {}).get("colors") else (raw_attrs.get("handbag", {}).get("present") if isinstance(raw_attrs.get("handbag"), dict) else raw_attrs.get("handbag")),
                "shoes": raw_attrs.get("shoes", {}).get("colors") if isinstance(raw_attrs.get("shoes"), dict) and raw_attrs.get("shoes", {}).get("colors") else (raw_attrs.get("shoes", {}).get("present") if isinstance(raw_attrs.get("shoes"), dict) else raw_attrs.get("shoes")),
            },
        })
        matches.append(build_workspace_match(item, resolved_name))

    if not output:
        return json.dumps({
            "status": "no_results",
            "message": f"Không tìm thấy đối tượng nào khớp với: '{query}' tại khu vực camera đã chọn",
            "tracks": [],
            "matches": [],
        }, ensure_ascii=False)

    return json.dumps({
        "status": "success",
        "count": len(output),
        "tracks": output,
        "matches": matches,
    }, ensure_ascii=False, indent=2)
