"""Output Guardrail Validator for CamSearch Agent (Fact Grounding & Anti-Hallucination)."""

import logging
import re
from typing import Any

from src.agents.guardrails.models import GuardResult, Severity, ViolationType

logger = logging.getLogger(__name__)

TRACK_ID_REGEX = re.compile(r"\b(?:[A-Za-z0-9_-]+_track_\d+|track_\d+)\b", re.IGNORECASE)


def extract_valid_track_ids(search_results: dict[str, Any] | list[Any] | None) -> set[str]:
    """Trích xuất tập hợp các Track ID hợp lệ thực tế từ kết quả tìm kiếm của Qdrant."""
    valid_ids: set[str] = set()
    if not search_results:
        return valid_ids

    if isinstance(search_results, dict):
        tracks = search_results.get("tracks", [])
        if isinstance(tracks, list):
            for t in tracks:
                if isinstance(t, dict) and t.get("track_id"):
                    valid_ids.add(str(t["track_id"]).lower().strip())

        matches = search_results.get("matches", [])
        if isinstance(matches, list):
            for m in matches:
                if isinstance(m, dict) and m.get("track_id"):
                    valid_ids.add(str(m["track_id"]).lower().strip())
    elif isinstance(search_results, list):
        for item in search_results:
            if isinstance(item, dict) and item.get("track_id"):
                valid_ids.add(str(item["track_id"]).lower().strip())
            elif hasattr(item, "track_id"):
                valid_ids.add(str(item.track_id).lower().strip())

    return valid_ids


def verify_output_response(
    response: str,
    search_results: dict[str, Any] | list[Any] | None,
    query: str = "",
) -> tuple[str, GuardResult]:
    """Kiểm chứng tính xác thực của câu trả lời từ LLM (Output Guardrail).

    Đảm bảo:
    1. Không bịa đặt Track ID ngoài danh sách kết quả tìm kiếm thực tế.
    2. Nếu không tìm thấy kết quả (0 tracks), không được bịa ra phát hiện đối tượng.
    """
    if not response or not response.strip():
        return response, GuardResult(passed=True, message="Phản hồi rỗng")

    valid_ids = extract_valid_track_ids(search_results)
    is_empty_results = len(valid_ids) == 0

    # 1. Kiểm tra trường hợp kết quả rỗng nhưng LLM bịa ra kết quả
    if is_empty_results:
        # Kiểm tra xem phản hồi có tự nhận là đã tìm thấy hoặc in danh sách Track ID không
        hallucination_indicators = ["phát hiện đối tượng", "tìm thấy đối tượng", "track_id", "khớp với yêu cầu:"]
        resp_lower = response.lower()
        if any(ind in resp_lower for ind in hallucination_indicators) and "không phát hiện" not in resp_lower and "không tìm thấy" not in resp_lower:
            logger.warning("Guardrail Output Alert: LLM hallucinated finding objects on empty search results")
            safe_fallback = (
                "Chào bạn, tôi là AI điều phối giám sát camera (SEEQ Agent).\n\n"
                f"Hệ thống đã rà soát toàn bộ các camera giám sát nhưng hiện tại **KHÔNG** phát hiện đối tượng nào khớp với yêu cầu: '{query}'."
            )
            return safe_fallback, GuardResult(
                passed=False,
                violation_type=ViolationType.FACTUAL_HALLUCINATION,
                severity=Severity.HIGH,
                message="LLM bịa đặt kết quả khi tìm kiếm rỗng, đã tự động chuyển sang thông báo chính xác.",
            )

    # 2. Kiểm tra các Track ID được LLM nhắc tới trong câu trả lời
    mentioned_ids = set(m.lower().strip() for m in TRACK_ID_REGEX.findall(response))
    hallucinated_ids = mentioned_ids - valid_ids

    if hallucinated_ids and valid_ids:
        logger.warning("Guardrail Output Alert: LLM mentioned hallucinated Track IDs: %s", hallucinated_ids)
        # Tự động lọc bỏ hoặc thay thế track ID bịa đặt
        cleaned_response = response
        for hid in hallucinated_ids:
            # Thay thế Track ID bịa đặt bằng ghi chú an toàn
            cleaned_response = re.sub(
                rf"`?{re.escape(hid)}`?",
                "[Track không xác thực]",
                cleaned_response,
                flags=re.IGNORECASE,
            )

        return cleaned_response, GuardResult(
            passed=False,
            violation_type=ViolationType.FACTUAL_HALLUCINATION,
            severity=Severity.MEDIUM,
            message=f"Phát hiện và hiệu chỉnh Track ID không có thật: {list(hallucinated_ids)}",
            details={"hallucinated_ids": list(hallucinated_ids)},
        )

    return response, GuardResult(
        passed=True,
        violation_type=ViolationType.NONE,
        severity=Severity.LOW,
        message="Phản hồi đã qua kiểm chứng xác thực",
    )
