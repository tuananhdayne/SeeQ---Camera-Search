"""Interpret one workspace query while keeping the user's selected scope authoritative."""

import asyncio
import json
import re
from dataclasses import dataclass
from threading import BoundedSemaphore

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from src.agents.search_parser import _COLOR_PATTERNS, _FIELDS, _GRAMMAR_WORDS, _normalize, interpret
from src.models.search import Condition, SearchScope, TimeRange
from src.models.workspace import WorkspaceScope, WorkspaceStructuredQuery

_CLOCK = r"(\d{1,5}):([0-5]\d)"
_CLOCK_RANGE = re.compile(rf"(?:\btừ\s+|\bfrom\s+|\bbetween\s+)?{_CLOCK}\s*(?:đến|tới|to|and|[-–—])\s*{_CLOCK}", re.IGNORECASE)
_FIRST_SECONDS = re.compile(r"\b(?:trong\s+)?(\d{1,5})\s*giây\s*đầu\b", re.IGNORECASE)
_FIRST_MINUTES = re.compile(r"\b(?:trong\s+)?(\d{1,5})\s*phút\s*đầu\b", re.IGNORECASE)
_WALL_CLOCK = re.compile(r"\b(?:hôm\s+qua|hôm\s+nay|ngày\s+\d|today|yesterday|\d{4}-\d{2}-\d{2}|\d{1,2}\s*giờ(?:\s+sáng|\s+chiều|\s+tối)?)\b", re.IGNORECASE)
_LLM_SLOTS = BoundedSemaphore(2)
_REQUEST_WORDS = {"nguoi", "tim", "kiem", "hay", "giup", "toi", "minh", "muon", "can", "cho"}


@dataclass(frozen=True)
class QueryIntent:
    query: WorkspaceStructuredQuery | None
    clarification: str | None = None


class _LLMIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantic_query: str | None = None
    clarification: str | None = None


def _clock_ms(minutes: str, seconds: str) -> int:
    return (int(minutes) * 60 + int(seconds)) * 1000


def _extract_timeline_time(text: str) -> tuple[str, TimeRange | None, str | None]:
    if _WALL_CLOCK.search(text):
        return text, None, "Hiện chỉ tìm theo mốc MM:SS của video. Vui lòng chọn khoảng thời gian trên timeline."
    matches = list(_CLOCK_RANGE.finditer(text))
    if len(matches) > 1:
        return text, None, "Vui lòng dùng một khoảng thời gian MM:SS cho mỗi lần tìm."
    if matches:
        match = matches[0]
        start = _clock_ms(match[1], match[2])
        end = _clock_ms(match[3], match[4])
        if start > end:
            return text, None, "Mốc bắt đầu cần trước mốc kết thúc."
        remaining = (text[:match.start()] + " " + text[match.end():]).strip(" ,.;:-–—")
        return remaining, TimeRange(start_ms=start, end_ms=end), None
    for pattern, multiplier in ((_FIRST_SECONDS, 1000), (_FIRST_MINUTES, 60_000)):
        match = pattern.search(text)
        if match:
            end = int(match[1]) * multiplier
            remaining = (text[:match.start()] + " " + text[match.end():]).strip(" ,.;:-–—")
            return remaining, TimeRange(start_ms=0, end_ms=end), None
    if re.search(_CLOCK, text):
        return text, None, "Vui lòng nêu khoảng thời gian, ví dụ: từ 00:10 đến 00:35."
    return text, None, None


def _intersect_time(selected: TimeRange | None, described: TimeRange | None) -> TimeRange | None:
    if selected is None:
        return described
    if described is None:
        return selected
    start = max(selected.start_ms, described.start_ms)
    end = min(selected.end_ms, described.end_ms)
    if start > end:
        raise ValueError("Thời gian trong câu hỏi không giao với bộ lọc thời gian đã chọn.")
    return TimeRange(start_ms=start, end_ms=end)


def _explicit_conditions(text: str) -> list[Condition] | None:
    """Recover literal attributes from mixed queries without trusting an LLM guess."""
    normalized = _normalize(text)
    fields = sorted(
        (match.start(), match.end(), field)
        for field, pattern in _FIELDS
        for match in re.finditer(pattern, normalized)
    )
    colors = sorted(
        (match.start(), color)
        for color, pattern in _COLOR_PATTERNS
        for match in pattern.finditer(normalized)
    )
    if not fields:
        return None if colors else []
    if len({field for _, _, field in fields}) != len(fields):
        return None
    conditions = []
    for index, (start, end, field) in enumerate(fields):
        next_start = fields[index + 1][0] if index + 1 < len(fields) else len(normalized)
        prefix = normalized[fields[index - 1][1] if index else 0:start]
        nearby_colors = [color for position, color in colors if end <= position < next_start]
        if len(nearby_colors) > 1 or (field not in {"upper_clothing", "lower_clothing"} and nearby_colors):
            return None
        negated = bool(re.search(r"\bkhong\s+(?:(?:co|mang|deo|doi|mac)\s+)?$", prefix))
        if ("khong" in prefix.split() and not negated) or (negated and nearby_colors):
            return None
        if field in {"upper_clothing", "lower_clothing"} and not nearby_colors:
            # A clothing item without a color can still be an explicit presence condition.
            conditions.append(Condition(field=field, present=not negated, colors_any=None, colors_all=None))
        else:
            conditions.append(Condition(
                field=field, present=not negated,
                colors_any=nearby_colors or None, colors_all=None,
            ))
    if any(position < fields[0][0] for position, _ in colors):
        return None
    return conditions


def _soft_words(text: str) -> set[str]:
    remaining = _normalize(text)
    for _, pattern in _FIELDS:
        remaining = re.sub(pattern, " ", remaining)
    for _, pattern in _COLOR_PATTERNS:
        remaining = pattern.sub(" ", remaining)
    words = re.findall(r"[^\W_]+", remaining)
    return {word for word in words if word not in _GRAMMAR_WORDS | _REQUEST_WORDS}


def _fallback_semantic_query(text: str) -> str | None:
    """Keep descriptive words while removing conditions already handled structurally."""
    remaining = _normalize(text)
    for _, pattern in _FIELDS:
        remaining = re.sub(pattern, " ", remaining)
    for _, pattern in _COLOR_PATTERNS:
        remaining = pattern.sub(" ", remaining)
    words = [
        word for word in re.findall(r"[^\W_]+", remaining)
        if word not in _GRAMMAR_WORDS | _REQUEST_WORDS
    ]
    # Reuse normalized words to select original tokens, preserving Vietnamese accents.
    semantic_words = []
    next_word = iter(words)
    expected = next(next_word, None)
    for match in re.finditer(r"[^\W_]+", text):
        if _normalize(match.group()) == expected:
            semantic_words.append(match.group())
            expected = next(next_word, None)
    return " ".join(semantic_words) or None


def _has_soft_description(text: str) -> bool:
    return bool(_soft_words(text))


async def _llm_intent(text: str) -> _LLMIntent:
    from src.services.llm import get_llm

    system = (
        "Bạn xác định phần mô tả ngữ nghĩa trong câu tìm người trên video camera. "
        "Trả về duy nhất JSON object với đúng hai khóa semantic_query, clarification. "
        "Bỏ các điều kiện màu áo/quần, mũ, balo, túi xách và mốc MM:SS khỏi semantic_query; "
        "giữ các hành động, dáng vẻ và mô tả khác được người dùng nêu rõ. "
        "Không thêm camera/video ID hoặc suy đoán thông tin. "
        "Nếu không còn mô tả ngữ nghĩa, semantic_query là null. "
        'Ví dụ: "người áo đỏ chạy nhanh" -> '
        '{"semantic_query":"người chạy nhanh","clarification":null}.'
    )
    if not _LLM_SLOTS.acquire(blocking=False):
        raise RuntimeError("Query interpreter is busy")
    try:
        result = await asyncio.wait_for(
            get_llm().ainvoke([SystemMessage(content=system), HumanMessage(content=text)]), timeout=5.0
        )
    finally:
        _LLM_SLOTS.release()
    content = result.content
    if isinstance(content, list):
        content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    if not isinstance(content, str):
        raise ValueError("LLM returned no text")
    clean = content.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.IGNORECASE).strip()
    return _LLMIntent.model_validate(json.loads(clean))


async def interpret_workspace_query(
    text: str, scope: WorkspaceScope, available_camera_ids: list[str]
) -> QueryIntent:
    remaining, parsed_time, time_error = _extract_timeline_time(text)
    if time_error:
        return QueryIntent(None, time_error)
    remaining = remaining.strip()
    if not remaining:
        return QueryIntent(None, "Hãy thêm đặc điểm người cần tìm vào câu hỏi.")

    parser_scope = SearchScope(camera_ids=available_camera_ids, video_ids=None, time_range=None)
    offline = interpret(remaining, parser_scope)
    if offline.status == "needs_clarification" and offline.clarification and offline.clarification.reason in {
        "ambiguous_color", "unsupported_operator", "unsupported_or_across_fields"
    }:
        return QueryIntent(None, offline.clarification.question)
    normalized = _normalize(remaining)
    if offline.status != "ok" and re.search(r"\b(?:hoac|or)\b", normalized):
        return QueryIntent(None, "Truy vấn có 'hoặc' chưa được hỗ trợ chính xác. Hãy tìm từng điều kiện riêng.")
    if offline.status != "ok" and re.search(r"\bkhong\b", normalized) and _has_soft_description(remaining):
        return QueryIntent(None, "Vui lòng tách điều kiện phủ định về hành động khỏi câu tìm kiếm.")

    conditions: list[Condition] = []
    semantic_query: str | None = None
    if offline.status == "ok" and offline.interpreted_query is not None:
        conditions = offline.interpreted_query.conditions
    else:
        explicit = _explicit_conditions(remaining)
        if explicit is None:
            return QueryIntent(None, "Vui lòng nêu rõ thuộc tính, màu sắc và điều kiện cần tìm.")
        conditions = explicit
        if not explicit or not _has_soft_description(remaining):
            semantic_query = remaining if not explicit else None
        else:
            try:
                parsed = await _llm_intent(remaining)
                if parsed.clarification:
                    return QueryIntent(None, parsed.clarification.strip())
                # The model may describe soft intent; it cannot add or remove
                # mandatory appearance constraints extracted from the user's words.
                proposal = parsed.semantic_query.strip() if parsed.semantic_query else ""
                proposal_words = set(re.findall(r"[^\W_]+", _normalize(proposal)))
                semantic_query = proposal if proposal and _soft_words(remaining).issubset(proposal_words) else remaining
            except Exception:
                # Keep verified hard conditions and rank only the remaining description.
                semantic_query = _fallback_semantic_query(remaining)

    if not conditions and semantic_query is None:
        semantic_query = remaining
    try:
        effective_time = _intersect_time(scope.time_range, parsed_time)
    except ValueError as exc:
        return QueryIntent(None, str(exc))
    try:
        query = WorkspaceStructuredQuery(
            camera_ids=scope.camera_ids,
            video_ids=None,
            time_range=effective_time,
            conditions=conditions,
            logic="and",
            semantic_query=semantic_query,
        )
    except (ValueError, TypeError):
        return QueryIntent(None, "Không thể kết hợp các điều kiện trong câu hỏi. Vui lòng diễn đạt lại.")
    return QueryIntent(query)
