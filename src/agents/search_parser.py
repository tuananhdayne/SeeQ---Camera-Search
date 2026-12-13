"""Conservative, offline Vietnamese attribute query parser for the demo."""

import json
import re
import time
import unicodedata

from src.agents.search_messages import SEARCH_ADVISORY_SCHEMA
from src.models.search import (
    Clarification,
    Condition,
    Diagnostic,
    InterpretationResult,
    SearchScope,
    StructuredQuery,
)

PROVIDER_TIMEOUT_SECONDS = 2.0


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    plain = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return " ".join(plain.replace("đ", "d").split())


_FIELDS = (
    ("upper_clothing", r"\bao\b"),
    ("lower_clothing", r"\bquan\b"),
    ("hat", r"\b(?:mu|non)\b"),
    ("handbag", r"\btui\s+xach\b"),
    ("backpack", r"\b(?:balo|ba\s+lo)\b"),
    ("shoes", r"\b(?:giay|dep)\b"),
)

_COLOR_ALIASES = (
    ("gray", ("gray", "grey", "xam")),
    ("orange", ("orange", "cam")),
    ("yellow", ("yellow", "vang")),
    ("purple", ("purple", "tim")),
    ("brown", ("brown", "nau")),
    ("beige", ("beige", "be")),
    ("black", ("black", "den")),
    ("dark", ("dark", "toi mau", "toi")),
    ("white", ("white", "trang")),
    ("red", ("red", "do")),
    ("pink", ("pink", "hong")),
    ("blue", ("blue", "xanh duong", "xanh lam")),
    ("green", ("green", "xanh la")),
)
_COLOR_PATTERNS = tuple(
    (
        color,
        re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)) + r")(?!\w)"
        ),
    )
    for color, aliases in _COLOR_ALIASES
)
_GRAMMAR_WORDS = {"co", "ca", "khong", "va", "hoac", "la", "mau", "mac", "doi", "dang", "deo", "mang", "di"}


def _clarification(
    text: str,
    reason: str = "unsupported_or_ambiguous",
    question: str | None = None,
) -> InterpretationResult:
    term = text.strip()
    return InterpretationResult(
        status="needs_clarification",
        interpreted_query=None,
        clarification=Clarification(
            reason=reason,
            question=question or "Vui lòng mô tả rõ loại thuộc tính và màu sắc cần tìm.",
            unsupported_terms=[term],
        ),
        unsupported_terms=[term],
        diagnostics=[],
    )


def _provider_advisory(
    text: str,
    scope: SearchScope,
    provider,
    offline_result: InterpretationResult,
) -> InterpretationResult:
    """Consult an injected advisory only after offline coverage is incomplete.

    Provider contract: ``provider(text, scope, schema_instructions,
    timeout_seconds)`` returns an InterpretationResult, its exact JSON object,
    or JSON text. The adapter must enforce the supplied transport deadline.
    Elapsed time is also checked after return; a synchronous Python call cannot
    forcibly interrupt an adapter that ignores its deadline.

    A provider's ``ok`` proposal is not proof that all clauses were covered.
    It is therefore rejected and the original offline clarification retained.
    Only a schema-valid clarification can add useful unresolved terms.
    """
    started = time.monotonic()
    failure_code = None
    try:
        provider_scope = scope.model_copy(deep=True)
        raw = provider(text, provider_scope, SEARCH_ADVISORY_SCHEMA, PROVIDER_TIMEOUT_SECONDS)
        if time.monotonic() - started > PROVIDER_TIMEOUT_SECONDS:
            raise TimeoutError
        if isinstance(raw, str):
            raw = json.loads(raw)
        advisory = InterpretationResult.model_validate(raw)
        if advisory.status != "needs_clarification" or advisory.clarification is None:
            raise ValueError
        if advisory.interpreted_query is not None:
            raise ValueError
        if advisory.clarification.unsupported_terms != advisory.unsupported_terms:
            raise ValueError
        # Preserve the complete original unresolved clause even if the provider
        # returns an empty or narrower list of terms.
        terms = list(dict.fromkeys([*offline_result.unsupported_terms, *advisory.unsupported_terms]))
        clarification = advisory.clarification.model_copy(update={"unsupported_terms": terms})
        return InterpretationResult(
            status="needs_clarification",
            interpreted_query=None,
            clarification=clarification,
            unsupported_terms=terms,
            diagnostics=offline_result.diagnostics,
        )
    except TimeoutError:
        failure_code = "provider_timeout"
    except Exception:
        failure_code = "provider_invalid_response"

    diagnostic = Diagnostic(
        code=failure_code,
        record_key=None,
        field=None,
        message=(
            "Query advisory timed out; please clarify the unsupported clause."
            if failure_code == "provider_timeout"
            else "Query advisory could not be validated; please clarify the unsupported clause."
        ),
    )
    return offline_result.model_copy(update={"diagnostics": [*offline_result.diagnostics, diagnostic]})


def _interpret_vehicle(text: str, normalized: str, scope: SearchScope):
    cleaned = re.sub(r"^(?:tim(?: kiem)?(?:\s+(?:cho\s+toi|giup\s+toi))?|cho\s+toi\s+(?:xem|tim)?|hien\s+thi)\s+", "", normalized)
    cleaned = re.sub(r"^(?:tat ca|cac|nhung|mot|chiec|con)\s+", "", cleaned)
    patterns = (
        ("bicycle", r"(?:xe dap|bicycle)"),
        ("motorcycle", r"(?:xe may|mo to|motorcycle)"),
        ("bus", r"(?:xe buyt|xe bus|xe khach|bus)"),
        ("truck", r"(?:xe tai|truck)"),
        ("car", r"(?:xe o to|o to|car)"),
    )
    classes, remainder = None, ""
    for object_class, pattern in patterns:
        match = re.match(r"^(?:" + pattern + r")\b", cleaned)
        if match:
            classes, remainder = [object_class], cleaned[match.end() :].strip()
            break
    if classes is None:
        match = re.match(r"^(?:phuong tien|xe)\b", cleaned)
        if match:
            classes = ["bicycle", "car", "motorcycle", "bus", "truck"]
            remainder = cleaned[match.end() :].strip()
    if classes is None:
        return None
    remainder = re.sub(r"^mau\s+", "", remainder)
    colors = None
    if remainder:
        colors = [color for color, pattern in _COLOR_PATTERNS if pattern.fullmatch(remainder)]
        if not colors:
            if remainder == "xanh":
                return _clarification(text, "ambiguous_color", "Bạn muốn tìm phương tiện màu xanh dương hay xanh lá?")
            return _clarification(
                text, "unsupported_vehicle_query", "Hãy ghi loại xe và màu, ví dụ: ô tô màu đỏ hoặc xe tải trắng."
            )
    return InterpretationResult(
        status="ok",
        interpreted_query=StructuredQuery(
            camera_ids=scope.camera_ids,
            video_ids=scope.video_ids,
            time_range=scope.time_range,
            conditions=[],
            logic="and",
            semantic_query=None,
            object_classes=classes,
            vehicle_colors=colors,
        ),
        clarification=None,
        unsupported_terms=[],
        diagnostics=[],
    )


def interpret(text: str, scope: SearchScope, provider=None) -> InterpretationResult:
    """Parse only fully understood attribute clauses; never broaden a query.

    ``provider`` is an optional synchronous advisory called only when this
    deterministic parser cannot cover the whole request. It receives only the
    query text, selected scope, schema instructions, and timeout budget.
    """
    if not text or not text.strip():
        return InterpretationResult(
            status="error",
            interpreted_query=None,
            clarification=None,
            unsupported_terms=[],
            diagnostics=[
                Diagnostic(code="empty_query", record_key=None, field=None, message="Query text is required.")
            ],
        )

    normalized = _normalize(text)
    vehicle = _interpret_vehicle(text, normalized, scope)
    if vehicle is not None:
        return vehicle
    # These exact, leading request wrappers do not describe an attribute.
    # Strip only this anchored wording: "tim" elsewhere can mean purple.
    normalized = re.sub(r"^tim(?:\s+kiem)?\s+nguoi(?:\s+(?:mac|deo|mang|doi))?\s+", "", normalized, count=1)
    if re.search(r"[|/&+*=<>]", normalized):
        result = _clarification(text, "unsupported_operator")
        return _provider_advisory(text, scope, provider, result) if provider is not None else result
    field_matches = []
    for field, pattern in _FIELDS:
        field_matches.extend((match.start(), match.end(), field) for match in re.finditer(pattern, normalized))
    field_matches.sort()
    if not field_matches:
        matched_colors = []
        for color, pattern in _COLOR_PATTERNS:
            for match in pattern.finditer(normalized):
                matched_colors.append((match.start(), match.end(), color))
        if matched_colors:
            matched_colors.sort()
            temp_chars = list(normalized)
            for s, e, _ in matched_colors:
                temp_chars[s:e] = " " * (e - s)
            words = re.findall(r"[^\W_]+", "".join(temp_chars), flags=re.UNICODE)
            if all(w in _GRAMMAR_WORDS for w in words):
                if re.search(r"\bxanh\b", "".join(temp_chars)):
                    result = _clarification(
                        text,
                        "ambiguous_color",
                        "Bạn muốn tìm màu xanh dương hay xanh lá? Hãy ghi rõ màu trong câu tìm kiếm.",
                    )
                    return _provider_advisory(text, scope, provider, result) if provider is not None else result
                field_matches = [(0, 0, "upper_clothing")]
        elif re.search(r"\bxanh\b", normalized):
            temp_chars = re.sub(r"\bxanh\b", " ", normalized)
            words = re.findall(r"[^\W_]+", temp_chars, flags=re.UNICODE)
            if all(w in _GRAMMAR_WORDS for w in words):
                result = _clarification(
                    text,
                    "ambiguous_color",
                    "Bạn muốn tìm màu xanh dương hay xanh lá? Hãy ghi rõ màu trong câu tìm kiếm.",
                )
                return _provider_advisory(text, scope, provider, result) if provider is not None else result
    if not field_matches or len({field for _, _, field in field_matches}) != len(field_matches):
        result = _clarification(text)
        return _provider_advisory(text, scope, provider, result) if provider is not None else result

    if len(field_matches) > 1 and re.search(r"\bhoac\b", normalized):
        result = _clarification(text, "unsupported_or_across_fields")
        return _provider_advisory(text, scope, provider, result) if provider is not None else result

    # Remove recognized field and color spans, then reject every unexplained word.
    residue = list(normalized)
    for start, end, _ in field_matches:
        residue[start:end] = " " * (end - start)
    color_spans = []
    for color, pattern in _COLOR_PATTERNS:
        color_spans.extend((match.start(), match.end(), color) for match in pattern.finditer(normalized))
    color_spans.sort()
    nonoverlap = []
    last_end = -1
    for start, end, color in color_spans:
        if start >= last_end:
            nonoverlap.append((start, end, color))
            last_end = end
    for start, end, _ in nonoverlap:
        residue[start:end] = " " * (end - start)
    # Every recognized color must belong to a field clause; leading colors
    # otherwise disappear silently (for example, "trắng áo đen").
    if field_matches != [(0, 0, "upper_clothing")] and any(
        not any(
            field_end
            <= color_start
            < (field_matches[index + 1][0] if index + 1 < len(field_matches) else len(normalized))
            for index, (_, field_end, _) in enumerate(field_matches)
        )
        for color_start, _, _ in nonoverlap
    ):
        result = _clarification(text)
        return _provider_advisory(text, scope, provider, result) if provider is not None else result
    remaining_words = re.findall(r"[^\W_]+", "".join(residue), flags=re.UNICODE)
    bare_xanh_spans = [match.start() for match in re.finditer(r"\bxanh\b", "".join(residue))]
    if bare_xanh_spans and all(word in _GRAMMAR_WORDS | {"xanh"} for word in remaining_words):

        def field_clause_index(position):
            for index, (_, field_end, _) in enumerate(field_matches):
                clause_end = field_matches[index + 1][0] if index + 1 < len(field_matches) else len(normalized)
                if field_end <= position < clause_end:
                    return index
            return None

        bare_clause_indexes = [field_clause_index(start) for start in bare_xanh_spans]
        has_other_color_in_clause = any(
            field_clause_index(color_start) == clause_index
            for color_start, _, _ in nonoverlap
            for clause_index in bare_clause_indexes
            if clause_index is not None
        )
        if all(index is not None for index in bare_clause_indexes) and not has_other_color_in_clause:
            result = _clarification(
                text,
                "ambiguous_color",
                "B\u1ea1n mu\u1ed1n t\u00ecm m\u00e0u xanh d\u01b0\u01a1ng hay xanh l\u00e1? H\u00e3y ghi r\u00f5 m\u00e0u trong c\u00e2u t\u00ecm ki\u1ebfm.",
            )
            return _provider_advisory(text, scope, provider, result) if provider is not None else result
    if any(word not in _GRAMMAR_WORDS for word in remaining_words):
        result = _clarification(text)
        return _provider_advisory(text, scope, provider, result) if provider is not None else result

    conditions = []
    for index, (start, end, field) in enumerate(field_matches):
        clause_end = field_matches[index + 1][0] if index + 1 < len(field_matches) else len(normalized)
        clause = normalized[end:clause_end]
        prefix_start = field_matches[index - 1][1] if index else 0
        field_prefix = normalized[prefix_start:start]
        colors = [
            color
            for color_start, _, color in nonoverlap
            if (end <= color_start < clause_end) or (field_matches == [(0, 0, "upper_clothing")])
        ]
        if len(colors) != len(set(colors)):
            result = _clarification(text)
            return _provider_advisory(text, scope, provider, result) if provider is not None else result
        if re.search(r"\bxanh\b(?!\s+(?:la|duong|lam))", clause):
            result = _clarification(text)
            return _provider_advisory(text, scope, provider, result) if provider is not None else result
        # Vietnamese negation usually precedes the object ("không có balo").
        # Bind it to the next field so it cannot negate the preceding clause.
        negated = bool(re.search(r"\bkhong\b", field_prefix))
        negation_for_next = index + 1 < len(field_matches) and bool(
            re.search(r"\bkhong\s+(?:co|mang|deo|mac|di)\b", clause)
        )
        if negated and colors:
            result = _clarification(text)
            return _provider_advisory(text, scope, provider, result) if provider is not None else result
        if re.search(r"\bkhong\b", clause) and not negation_for_next and (colors or index == len(field_matches) - 1):
            # Negated colors and postposed negation need richer query operators.
            result = _clarification(text)
            return _provider_advisory(text, scope, provider, result) if provider is not None else result

        colors_any = None
        colors_all = None
        if colors:
            if re.search(r"\bhoac\b", clause):
                colors_any = colors
            elif len(colors) > 1 and re.search(r"\bca\b", clause) and re.search(r"\bva\b", clause):
                colors_all = colors
            elif len(colors) > 1:
                result = _clarification(text)
                return _provider_advisory(text, scope, provider, result) if provider is not None else result
            else:
                colors_any = colors
        conditions.append(
            Condition(
                field=field,
                present=False if negated else True,
                colors_any=colors_any,
                colors_all=colors_all,
            )
        )

    try:
        query = StructuredQuery(
            camera_ids=scope.camera_ids,
            video_ids=scope.video_ids,
            time_range=scope.time_range,
            conditions=conditions,
            logic="and",
            semantic_query=None,
        )
    except (TypeError, ValueError):
        result = _clarification(text)
        return _provider_advisory(text, scope, provider, result) if provider is not None else result
    return InterpretationResult(
        status="ok",
        interpreted_query=query,
        clarification=None,
        unsupported_terms=[],
        diagnostics=[],
    )
