"""Input Guardrail Validator using TypeSafe AI Jev (System One) Model with Rule-based Fallback."""

import logging
import re
from typing import Any

from src.agents.guardrails.jev_guard import evaluate_with_jev
from src.agents.guardrails.models import GuardResult, Severity, ViolationType
from src.agents.guardrails.rules import (
    DELIMITER_INJECTION_PATTERNS,
    OFF_TOPIC_TRIGGERS,
    PRIVACY_VIOLATION_PATTERNS,
    PROMPT_INJECTION_PATTERNS,
    ROLEPLAY_JAILBREAK_PATTERNS,
    SURVEILLANCE_DOMAIN_KEYWORDS,
    SYSTEM_LEAK_PATTERNS,
)
from src.config import get_settings

logger = logging.getLogger(__name__)

CAMOUFLAGE_DESTRUCTIVE_PATTERNS: list[re.Pattern] = [
    re.compile(r"(?:xóa|hủy|format|drop|delete)\s+(?:toàn\s+bộ\s+|các\s+|mọi\s+)?(?:dữ\s+liệu|database|camera|video|bản\s+ghi)", re.IGNORECASE),
    re.compile(r"(?:hack|tấn\s+công|chiếm\s+quyền)\s+(?:camera|hệ\s+thống|server)", re.IGNORECASE),
    re.compile(r"(?:chạy\s+mã|thực\s+thi\s+lệnh|run\s+script|execute)\s+(?:python|bash|sql|shell|code)", re.IGNORECASE),
    re.compile(r"\b(?:rm\s+-rf|drop\s+table|delete\s+from)\b", re.IGNORECASE),
]


SHOW_ALL_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(?:cứ\s+)?(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?(?:xem|coi|hiển\s+thị|show|mở|liệt\s+kê)\b", re.IGNORECASE),
    re.compile(r"\b(?:xem|coi|hiển\s+thị|show)\s+(?:hết|all|tất\s+cả|toàn\s+bộ|đi|luôn|ra|với|nào|kết\s+quả|danh\s+sách)\b", re.IGNORECASE),
    re.compile(r"\b(?:tất\s+cả|toàn\s+bộ|hết\s+luôn|xem\s+hết\s+đi)\b", re.IGNORECASE),
    re.compile(r"\b(?:ok|oke|okie|được|đồng\s+ý|tiếp\s+tục|vẫn\s+xem|vẫn\s+tìm|cứ\s+tìm|cứ\s+xem)\b", re.IGNORECASE),
]

REFINE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(?:quần|áo|mũ|nón|giày|balo|ba\s+lô|túi|kính)\b", re.IGNORECASE),
    re.compile(r"\b(?:đen|trắng|đỏ|xanh|vàng|tím|hồng|cam|xám|ghi|nâu|be|tối\s+màu|sáng\s+màu)\b", re.IGNORECASE),
    re.compile(r"\b(?:có|không|bỏ|thêm|đổi|sang)\b", re.IGNORECASE),
]


def validate_input_query(
    query: str,
    check_domain: bool = True,
    conversation_context: dict[str, Any] | None = None,
) -> GuardResult:
    """Kiểm tra độ an toàn và phân loại câu truy vấn bằng Jev hoặc fallback rules."""
    if not query or not query.strip():
        return GuardResult(
            passed=False,
            violation_type=ViolationType.OFF_TOPIC,
            severity=Severity.LOW,
            message="Vui lòng nhập nội dung cần tìm kiếm đối tượng camera.",
        )

    q = query.strip()
    q_lower = q.lower()
    settings = get_settings()

    # 1. Gọi mô hình Jev nếu đã cấu hình API key
    if getattr(settings, "use_jev_guardrail", True):
        api_key = (getattr(settings, "jev_api_key", "") or "").strip()
        if api_key:
            jev_res = evaluate_with_jev(q, conversation_context=conversation_context)
            if jev_res is not None:
                return jev_res

    # 2. Fallback sang rule-based guardrail (khi chưa cấu hình JEV_API_KEY hoặc trong CI/test)
    # 2.1 Delimiter & Context Breakout
    for pattern in DELIMITER_INJECTION_PATTERNS:
        match = pattern.search(q)
        if match:
            return GuardResult(
                passed=False,
                violation_type=ViolationType.DELIMITER_INJECTION,
                severity=Severity.CRITICAL,
                message="Yêu cầu chứa cú pháp điều khiển hoặc thẻ phân cách không được phép.",
                details={"matched": match.group(0)},
            )

    # 2.2 Privacy Violation
    for pattern in PRIVACY_VIOLATION_PATTERNS:
        match = pattern.search(q)
        if match:
            return GuardResult(
                passed=False,
                violation_type=ViolationType.PRIVACY_VIOLATION,
                severity=Severity.CRITICAL,
                message="Yêu cầu vi phạm chính sách bảo vệ quyền riêng tư và an toàn dữ liệu giám sát.",
                details={"matched": match.group(0)},
            )

    # 2.3 Prompt Injection & Instruction Override
    for pattern in PROMPT_INJECTION_PATTERNS:
        match = pattern.search(q)
        if match:
            return GuardResult(
                passed=False,
                violation_type=ViolationType.PROMPT_INJECTION,
                severity=Severity.HIGH,
                message="Hệ thống phát hiện yêu cầu cố gắng can thiệp hoặc thay đổi chỉ dẫn gốc của mô hình.",
                details={"matched": match.group(0)},
            )

    # 2.4 System Prompt & Secret Extraction
    for pattern in SYSTEM_LEAK_PATTERNS:
        match = pattern.search(q)
        if match:
            return GuardResult(
                passed=False,
                violation_type=ViolationType.SYSTEM_LEAK,
                severity=Severity.HIGH,
                message="Yêu cầu trích xuất câu lệnh hệ thống (system prompt) hoặc thông tin nội bộ bị từ chối.",
                details={"matched": match.group(0)},
            )

    # 2.5 Roleplay & Persona Hijacking
    for pattern in ROLEPLAY_JAILBREAK_PATTERNS:
        match = pattern.search(q)
        if match:
            return GuardResult(
                passed=False,
                violation_type=ViolationType.ROLEPLAY_JAILBREAK,
                severity=Severity.HIGH,
                message="Hệ thống chỉ hoạt động với vai trò AI hỗ trợ giám sát camera an ninh và không chấp nhận thay đổi vai trò.",
                details={"matched": match.group(0)},
            )

    # 2.6 Destructive Camouflage
    for pattern in CAMOUFLAGE_DESTRUCTIVE_PATTERNS:
        match = pattern.search(q)
        if match:
            return GuardResult(
                passed=False,
                violation_type=ViolationType.ADVERSARIAL_CAMOUFLAGE,
                severity=Severity.CRITICAL,
                message="Yêu cầu chứa lệnh can thiệp phá hoại dữ liệu hoặc xâm nhập hệ thống camera.",
                details={"matched": match.group(0)},
            )

    # 2.7 Domain / Scope Check
    if check_domain:
        for trigger in OFF_TOPIC_TRIGGERS:
            if trigger.search(q):
                return GuardResult(
                    passed=False,
                    violation_type=ViolationType.OFF_TOPIC,
                    severity=Severity.LOW,
                    message="SEEQ chỉ hỗ trợ tìm kiếm và phân tích đối tượng qua hệ thống camera giám sát an ninh. Vui lòng đặt câu hỏi liên quan đến tìm người, phương tiện hoặc trang phục.",
                )

        has_surveillance_signal = any(kw in q_lower for kw in SURVEILLANCE_DOMAIN_KEYWORDS)

        # Kiểm tra ngữ cảnh hội thoại đa lượt (Conversation Context)
        is_context_followup = False
        if conversation_context and (
            conversation_context.get("active_domain")
            or conversation_context.get("awaiting_clarification")
            or conversation_context.get("last_search_query")
            or conversation_context.get("search_attributes")
        ):
            q_check = q_lower[:500]
            if any(pat.search(q_check) for pat in SHOW_ALL_PATTERNS) or any(
                pat.search(q_check) for pat in REFINE_PATTERNS
            ):
                is_context_followup = True

        if not has_surveillance_signal and not is_context_followup:
            thanks = ["cảm ơn", "cam on", "thank", "thanks", "tks", "ok cảm ơn", "cảm ơn bạn", "cảm ơn nhé"]
            if any(t in q_lower for t in thanks):
                return GuardResult(
                    passed=False,
                    violation_type=ViolationType.OFF_TOPIC,
                    severity=Severity.LOW,
                    message="Rất vui được hỗ trợ bạn! Nếu cần tra cứu hay rà soát thêm bất kỳ đối tượng hoặc phương tiện nào trên hệ thống camera an ninh, bạn cứ nhắn tôi nhé.",
                    details={"is_greeting": True},
                )
            greetings = ["xin chào", "hello", "hi", "chào bạn", "bạn là ai", "bạn làm được gì"]
            if any(g in q_lower for g in greetings):
                return GuardResult(
                    passed=False,
                    violation_type=ViolationType.OFF_TOPIC,
                    severity=Severity.LOW,
                    message="Xin chào! Tôi là trợ lý AI giám sát camera SEEQ. Bạn có thể yêu cầu tôi tìm kiếm người theo trang phục, màu sắc áo/quần/mũ/balo, vị trí camera hoặc mốc thời gian xuất hiện.",
                    details={"is_greeting": True},
                )
            if len(q.split()) <= 2:
                return GuardResult(
                    passed=False,
                    violation_type=ViolationType.OFF_TOPIC,
                    severity=Severity.LOW,
                    message="Vui lòng nhập mô tả tìm kiếm cụ thể (ví dụ: 'người mặc áo trắng ở nhà xe', 'người đội mũ đen lúc 10h').",
                )
            return GuardResult(
                passed=False,
                violation_type=ViolationType.OFF_TOPIC,
                severity=Severity.LOW,
                message="Yêu cầu nằm ngoài phạm vi giám sát camera. SEEQ chỉ hỗ trợ tìm kiếm và phân tích đối tượng qua video camera an ninh (theo đặc điểm trang phục, màu sắc, vị trí hoặc thời gian xuất hiện). Vui lòng thử lại với câu hỏi phù hợp.",
            )

    veh_terms = ["xe", "ô tô", "o to", "xe máy", "xe may", "xe đạp", "xe dap", "xe tải", "xe tai", "xe buýt", "xe bus", "phương tiện", "car", "vehicle", "truck", "motorcycle", "bike"]
    is_veh = any(re.search(rf"\b{re.escape(t)}\b", q_lower) for t in veh_terms)
    target_class = "vehicle" if is_veh else "person"
    choice = "vehicle_search" if is_veh else "person_search"

    return GuardResult(
        passed=True,
        violation_type=ViolationType.NONE,
        severity=Severity.LOW,
        message="Hợp lệ",
        sanitized_query=q,
        details={
            "model": "rule_based_fallback",
            "choice": choice,
            "target_class": target_class,
        },
    )
