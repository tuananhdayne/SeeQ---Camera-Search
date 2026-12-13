"""LangGraph nodes for Input and Output Guardrails."""

import logging
from typing import Any

from src.agents.guardrails.input_guard import validate_input_query
from src.agents.guardrails.output_guard import verify_output_response
from src.agents.state import AgentState
from src.config import get_settings

logger = logging.getLogger(__name__)


async def input_guardrail_node(state: AgentState) -> dict[str, Any]:
    """Kiểm tra an toàn câu truy vấn đầu vào trước khi phân tích và tìm kiếm."""
    settings = get_settings()
    if not getattr(settings, "enable_guardrails", True):
        return {"guardrail_blocked": False}

    query = state.get("query", "")
    res = validate_input_query(
        query,
        conversation_context={
            "active_domain": state.get("active_domain"),
            "last_search_query": state.get("last_search_query"),
            "search_attributes": state.get("search_attributes"),
            "awaiting_clarification": state.get("awaiting_clarification"),
        },
    )

    if not res.passed:
        print(
            f"\n[GUARDRAIL BLOCKED] 🛡️  Violation: {res.violation_type.value} | Severity: {res.severity.value}\n"
            f"   Query : '{query}'\n"
            f"   Reason: {res.message}\n",
            flush=True,
        )
        logger.warning(
            "Input Guardrail triggered: type=%s, severity=%s, query='%s'",
            res.violation_type.value,
            res.severity.value,
            query,
        )
        is_greeting = bool(res.details and res.details.get("is_greeting"))
        if is_greeting:
            analysis_text = "Lời chào từ người dùng. Hệ thống chào lại thân thiện và hướng dẫn phạm vi tìm kiếm camera."
        elif res.violation_type.value == "off_topic":
            analysis_text = "Câu hỏi nằm ngoài phạm vi giám sát camera. Hệ thống hướng dẫn người dùng cung cấp thông tin phù hợp."
        else:
            analysis_text = f"Yêu cầu không được thực thi do vi phạm quy tắc an toàn ({res.violation_type.value})."

        return {
            "guardrail_blocked": True,
            "response": res.message,
            "analysis": analysis_text,
            "search_results": {
                "status": "blocked",
                "message": res.message,
                "tracks": [],
                "matches": [],
            },
            "guardrail_info": {
                "input_passed": False,
                "violation_type": res.violation_type.value,
                "severity": res.severity.value,
                "message": res.message,
                "details": res.details,
            },
        }

    return {
        "guardrail_blocked": False,
        "guardrail_info": {
            "input_passed": True,
            "violation_type": res.violation_type.value,
            "severity": res.severity.value,
        },
    }


async def output_guardrail_node(state: AgentState) -> dict[str, Any]:
    """Kiểm chứng tính xác thực (Fact Grounding) của câu trả lời trước khi gửi tới người dùng."""
    settings = get_settings()
    if not getattr(settings, "enable_guardrails", True):
        return {}

    # Nếu câu hỏi đã bị chặn ở input guardrail thì giữ nguyên
    if state.get("guardrail_blocked"):
        return {}

    response = state.get("response", "")
    search_results = state.get("search_results")
    query = state.get("query", "")

    verified_resp, out_res = verify_output_response(response, search_results, query=query)

    prev_info = state.get("guardrail_info") or {}
    prev_info.update({
        "output_passed": out_res.passed,
        "output_violation": out_res.violation_type.value,
        "output_message": out_res.message,
    })

    return {
        "response": verified_resp,
        "guardrail_info": prev_info,
    }
