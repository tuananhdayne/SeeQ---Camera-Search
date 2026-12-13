from __future__ import annotations

from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    """State schema cho LangGraph agent đa lượt (Multi-turn Conversational State).

    Mỗi node đọc và ghi vào state này.
    total=False cho phép tất cả fields là optional.
    """

    # Quản lý hội thoại đa lượt
    query: str
    current_message: str
    active_domain: Literal["person", "vehicle"] | None
    last_search_query: str | None
    search_attributes: dict[str, Any]
    awaiting_clarification: bool
    total_results: int
    show_all_confirmed: bool
    turn_intent: Literal["NEW_SEARCH", "ADD", "UPDATE", "REMOVE", "SHOW_ALL"] | None

    # Các thông tin nội bộ của Graph
    context: str
    analysis: str
    search_results: dict[str, Any] | list[Any]
    response: str
    error: str
    metadata: dict[str, Any]
    guardrail_blocked: bool
    guardrail_info: dict[str, Any]
