#!/usr/bin/env python3
"""Interactive Terminal Chat for Person Track Retrieval using Qdrant Hybrid Search (BM25 + Cosine).

Usage:
    python scripts/chat_cli.py
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.schemas import SearchResultItem
from src.services.qdrant_service import get_qdrant_service

# ANSI Color Codes
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def print_banner() -> None:
    print(f"\n{CYAN}{BOLD}{'=' * 75}{RESET}")
    print(f"{CYAN}{BOLD} 🤖 TRỢ LÝ TÌM KIẾM ĐỐI TƯỢNG QUA VIDEO (HYBRID SEARCH + RERANK) 🔍 {RESET}")
    print(f"{CYAN}{BOLD}{'=' * 75}{RESET}")
    print(f"{DIM}Hệ thống 2 tầng: Qdrant (BM25 + Cosine RRF) -> Cross-Encoder Re-ranker.{RESET}")
    print(f"{DIM}Gõ {BOLD}'/help'{RESET}{DIM} để xem lệnh, hoặc gõ {BOLD}'exit'{RESET}{DIM} để thoát.{RESET}\n")


def print_help() -> None:
    print(f"\n{YELLOW}{BOLD}📋 DANH SÁCH LỆNH:{RESET}")
    print(f"  {BOLD}/mode <hybrid|dense|bm25>{RESET} : Đổi chế độ tìm kiếm (Mặc định: hybrid)")
    print(f"  {BOLD}/rerank <on|off>{RESET}          : Bật / Tắt mô hình Cross-Encoder Re-ranker")
    print(f"  {BOLD}/cam <demo_cam_001|test_cam_001|all>{RESET} : Lọc camera (mặc định: all - cả 2 camera)")
    print(f"  {BOLD}/limit <số lượng>{RESET}        : Số lượng kết quả hiển thị (ví dụ: /limit 5)")
    print(f"  {BOLD}/reindex{RESET}                  : Nạp lại toàn bộ dữ liệu từ 2 camera vào Qdrant")
    print(f"  {BOLD}/help{RESET}                     : Xem hướng dẫn này")
    print(f"  {BOLD}exit / quit{RESET}               : Thoát chương trình\n")


def format_attributes(attrs: dict) -> str:
    parts = []

    # Mũ
    hat = attrs.get("hat", {})
    if isinstance(hat, dict) and hat.get("present") is True:
        parts.append(f"🧢 Mũ: {GREEN}Có{RESET}")
    elif isinstance(hat, dict) and hat.get("present") is False:
        parts.append(f"🧢 Mũ: {DIM}Không{RESET}")

    # Áo
    upper = attrs.get("upper_clothing", {})
    if isinstance(upper, dict) and upper.get("colors"):
        parts.append(f"👕 Áo: {YELLOW}{', '.join(upper['colors'])}{RESET}")

    # Quần
    lower = attrs.get("lower_clothing", {})
    if isinstance(lower, dict) and lower.get("colors"):
        parts.append(f"👖 Quần: {BLUE}{', '.join(lower['colors'])}{RESET}")

    # Balo
    backpack = attrs.get("backpack", {})
    if isinstance(backpack, dict) and backpack.get("present") is True:
        parts.append(f"🎒 Balo: {GREEN}Có{RESET}")
    elif isinstance(backpack, dict) and backpack.get("present") is False:
        parts.append(f"🎒 Balo: {DIM}Không{RESET}")

    # Túi xách
    handbag = attrs.get("handbag", {})
    if isinstance(handbag, dict) and handbag.get("present") is True:
        parts.append(f"👜 Túi xách: {GREEN}Có{RESET}")

    return " | ".join(parts) if parts else "Không có thuộc tính rõ ràng"


def display_results(results: list[SearchResultItem], query: str, mode: str, is_reranked: bool = False) -> None:
    if not results:
        print(f"\n{RED}❌ Không tìm thấy đối tượng nào phù hợp với: '{query}'{RESET}\n")
        return

    rerank_tag = " + RERANK" if is_reranked else ""
    print(f"\n{GREEN}{BOLD}✨ TÌM THẤY {len(results)} KẾT QUẢ PHÙ HỢP ({mode.upper()}{rerank_tag}):{RESET}")
    print(f"{DIM}{'-' * 75}{RESET}")

    for idx, item in enumerate(results, 1):
        time_start = f"{item.start_ms / 1000:.1f}s"
        time_end = f"{item.end_ms / 1000:.1f}s"

        print(f"\n{CYAN}{BOLD}[#{idx}] Track ID:{RESET} {BOLD}{item.track_id}{RESET}")
        print(f"    📹 {BOLD}Camera:{RESET} {item.camera_id}  |  🎬 {BOLD}Video:{RESET} {item.video_id}  |  ⏱️  {BOLD}Thời gian:{RESET} {time_start} - {time_end}")

        if item.rerank_score is not None:
            print(f"    🎯 {BOLD}Rerank Score:{RESET} {GREEN}{BOLD}{item.rerank_score:.4f}{RESET}  |  {DIM}Qdrant RRF: {item.score:.4f}{RESET}")
        else:
            print(f"    ⭐ {BOLD}RRF Score:{RESET} {MAGENTA}{item.score:.4f}{RESET}")

        print(f"    🏷️  {BOLD}Thuộc tính:{RESET} {format_attributes(item.attributes)}")
        print(f"    📝 {BOLD}Mô tả VLM:{RESET} {GREEN}\"{item.description}\"{RESET}")

        if item.evidence:
            ev_list = []
            for e in item.evidence[:3]:
                img_path = e.get("image_path", "")
                fname = Path(img_path).name if img_path else e.get("sample_id", "")
                ev_list.append(f"{fname} ({e.get('time_ms', 0)/1000:.1f}s)")
            print(f"    🖼️  {BOLD}Frames dẫn chứng:{RESET} {DIM}{', '.join(ev_list)}{RESET}")

    print(f"\n{DIM}{'-' * 75}{RESET}\n")


def load_multi_camera_data() -> list[dict]:
    """Load tracks from both demo and street attributes files (2 cameras)."""
    import json
    files = [
        Path("data/attributes/demo_attributes.auto.json"),
        Path("data/attributes/street_attributes.auto.json"),
    ]
    all_records = []
    for f in files:
        if f.exists():
            records = json.loads(f.read_text(encoding="utf-8"))
            all_records.extend(records)
    return all_records


def ensure_index(service) -> None:
    """Check if Qdrant has data from both cameras, if not auto-index."""
    collection_info = service.client.get_collection(service.collection_name)
    if collection_info.points_count < 15:
        print(f"{YELLOW}⚠️ Collection '{service.collection_name}' có {collection_info.points_count} tracks (cần nạp đủ 2 camera).{RESET}")
        print(f"{YELLOW}⏳ Đang tự động nạp dữ liệu từ cả 2 Camera (demo_cam_001 & test_cam_001)...{RESET}")
        service.recreate_collection()
        records = load_multi_camera_data()
        count = service.index_tracks(records)
        print(f"{GREEN}✅ Đã nạp thành công {count} tracks hợp lệ từ cả 2 camera vào Qdrant!{RESET}\n")


def main() -> None:
    print_banner()

    print(f"{DIM}Đang khởi tạo Qdrant Hybrid Search Service...{RESET}")
    service = get_qdrant_service()
    ensure_index(service)

    mode = "hybrid"
    use_rerank = True
    limit = 5
    cam_filter = None

    print(f"{GREEN}🚀 Hệ thống đã sẵn sàng!{RESET}")
    print(f"Chế độ hiện tại: {BOLD}{mode.upper()}{RESET} (BM25 + Cosine) | Re-ranker: {BOLD}BẬT (bge-reranker-base){RESET} | Giới hạn: {BOLD}{limit}{RESET} kết quả\n")

    try:
        while True:
            try:
                mode_label = f"{mode}+rerank" if use_rerank else mode
                prompt_str = f"{BLUE}{BOLD}CamSearch [{mode_label}]{RESET} > "
                user_input = input(prompt_str).strip()
            except (KeyboardInterrupt, EOFError):
                print(f"\n{YELLOW}Tạm biệt! Hẹn gặp lại.{RESET}")
                break

            if not user_input:
                continue

            # Thoát
            if user_input.lower() in ("exit", "quit", ":q", "q"):
                print(f"\n{YELLOW}Tạm biệt! Hẹn gặp lại.{RESET}")
                break

            # Trợ giúp
            if user_input.lower() in ("/help", "help", "?"):
                print_help()
                continue

            # Bật / Tắt Re-ranker
            if user_input.startswith("/rerank"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].lower() in ("on", "true", "1", "yes"):
                    use_rerank = True
                    print(f"{GREEN}✅ Đã BẬT Reranker (Cross-Encoder: BAAI/bge-reranker-base){RESET}\n")
                elif len(parts) > 1 and parts[1].lower() in ("off", "false", "0", "no"):
                    use_rerank = False
                    print(f"{YELLOW}⚠️ Đã TẮT Reranker. Chỉ dùng thứ hạng từ Qdrant.{RESET}\n")
                else:
                    status = "BẬT" if use_rerank else "TẮT"
                    print(f"Trạng thái Reranker hiện tại: {BOLD}{status}{RESET}. Dùng /rerank on hoặc /rerank off để thay đổi.\n")
                continue

            # Đổi chế độ
            if user_input.startswith("/mode"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].lower() in ("hybrid", "dense", "bm25"):
                    mode = parts[1].lower()
                    print(f"{GREEN}✅ Đã chuyển sang chế độ: {BOLD}{mode.upper()}{RESET}\n")
                else:
                    print(f"{RED}❌ Sai cú pháp. Chọn: /mode hybrid, /mode dense, hoặc /mode bm25{RESET}\n")
                continue

            # Lọc theo camera
            if user_input.startswith("/cam"):
                parts = user_input.split()
                if len(parts) > 1:
                    if parts[1].lower() == "all":
                        cam_filter = None
                        print(f"{GREEN}✅ Đã bỏ lọc camera. Tìm trên tất cả camera.{RESET}\n")
                    else:
                        cam_filter = parts[1]
                        print(f"{GREEN}✅ Đang lọc theo Camera: {BOLD}{cam_filter}{RESET}\n")
                else:
                    print(f"Camera filter hiện tại: {cam_filter or 'Tất cả'}\n")
                continue

            # Đổi limit
            if user_input.startswith("/limit"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].isdigit():
                    limit = int(parts[1])
                    print(f"{GREEN}✅ Đã đổi giới hạn hiển thị: {limit} kết quả{RESET}\n")
                else:
                    print(f"{RED}❌ Cú pháp: /limit <số>{RESET}\n")
                continue

            # Re-index
            if user_input.startswith("/reindex"):
                print(f"{YELLOW}⏳ Đang tạo mới và nạp lại dữ liệu từ cả 2 Camera...{RESET}")
                service.recreate_collection()
                records = load_multi_camera_data()
                count = service.index_tracks(records)
                print(f"{GREEN}✅ Đã nạp thành công {count} tracks hợp lệ từ cả 2 Camera vào Qdrant!{RESET}\n")
                continue

            # Thực thi tìm kiếm
            query = user_input
            rerank_str = " + RERANK" if use_rerank else ""
            print(f"{DIM}🔍 Đang tìm kiếm: '{query}' qua {mode.upper()}{rerank_str}...{RESET}")

            try:
                if mode == "hybrid":
                    results = service.hybrid_search(
                        query=query, limit=limit, camera_id=cam_filter, rerank=use_rerank
                    )
                elif mode == "dense":
                    results = service.dense_search(
                        query=query, limit=limit, camera_id=cam_filter, rerank=use_rerank
                    )
                else:
                    results = service.bm25_search(
                        query=query, limit=limit, camera_id=cam_filter, rerank=use_rerank
                    )

                display_results(results, query, mode, is_reranked=use_rerank)
            except Exception as e:
                print(f"{RED}❌ Lỗi khi tìm kiếm: {e}{RESET}\n")
    finally:
        try:
            service.client.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
