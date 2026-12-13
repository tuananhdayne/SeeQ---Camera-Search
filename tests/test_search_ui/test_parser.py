from src.agents.search_parser import interpret
from src.models.search import SearchScope

SCOPE = SearchScope.model_validate(
    {"camera_ids": ["cam-1"], "video_ids": ["vid-1"], "time_range": None}
)


def _conditions(text):
    result = interpret(text, SCOPE)
    assert result.status == "ok"
    assert result.clarification is None
    assert result.interpreted_query.semantic_query is None
    return {condition.field: condition for condition in result.interpreted_query.conditions}


def test_golden_attribute_clauses_keep_fields_and_presence_separate():
    conditions = _conditions("áo trắng không có balo")

    assert conditions["upper_clothing"].model_dump() == {
        "field": "upper_clothing", "present": True, "colors_any": ["white"], "colors_all": None
    }
    assert conditions["backpack"].model_dump() == {
        "field": "backpack", "present": False, "colors_any": None, "colors_all": None
    }
    assert "backpack" not in _conditions("túi xách nâu")
    assert _conditions("túi xách nâu")["handbag"].colors_any == ["brown"]
    assert _conditions("áo be")["upper_clothing"].colors_any == ["beige"]
    assert _conditions("mũ")["hat"].present is True
    assert _conditions("mũ")["hat"].colors_any is None


def test_color_or_and_semantics_are_explicit_within_one_field():
    either = _conditions("áo đỏ hoặc trắng")["upper_clothing"]
    both = _conditions("áo có cả đỏ và trắng")["upper_clothing"]

    assert either.colors_any == ["red", "white"]
    assert either.colors_all is None
    assert both.colors_all == ["red", "white"]
    assert both.colors_any is None


def test_ambiguous_or_unsupported_and_blank_input_never_broaden_query():
    for text in (
        "áo xanh",
        "mang túi",
        "áo đỏ hoặc mũ",
        "áo không đỏ",
        "người đang làm việc",
        "áo trắng liên tục trong 5 phút",
    ):
        result = interpret(text, SCOPE)
        assert result.status == "needs_clarification"
        assert result.interpreted_query is None
        assert result.unsupported_terms
        assert result.clarification.unsupported_terms == result.unsupported_terms

    blank = interpret("   ", SCOPE)
    assert blank.status == "error"
    assert blank.interpreted_query is None


def test_bare_xanh_with_a_recognized_field_gets_a_specific_color_question():
    question = (
        "B\u1ea1n mu\u1ed1n t\u00ecm m\u00e0u xanh d\u01b0\u01a1ng hay xanh l\u00e1? "
        "H\u00e3y ghi r\u00f5 m\u00e0u trong c\u00e2u t\u00ecm ki\u1ebfm."
    )

    for text in (
        "T\u00ecm ng\u01b0\u1eddi m\u1eb7c \u00e1o xanh",
        "\u00e1o xanh",
        "T\u00ecm ng\u01b0\u1eddi m\u1eb7c qu\u1ea7n xanh",
        "\u00e1o xanh kh\u00f4ng c\u00f3 balo",
    ):
        result = interpret(text, SCOPE)

        assert result.status == "needs_clarification"
        assert result.interpreted_query is None
        assert result.clarification.reason == "ambiguous_color"
        assert result.clarification.question == question
        assert result.unsupported_terms == [text]
        assert result.clarification.unsupported_terms == [text]

    assert _conditions("\u00e1o xanh d\u01b0\u01a1ng")["upper_clothing"].colors_any == ["blue"]
    assert _conditions("\u00e1o xanh l\u00e1")["upper_clothing"].colors_any == ["green"]

    # An additional unresolved action remains a generic unsupported clause.
    unsupported = interpret("T\u00ecm ng\u01b0\u1eddi m\u1eb7c \u00e1o xanh \u0111ang ch\u1ea1y", SCOPE)
    assert unsupported.clarification.reason == "unsupported_or_ambiguous"
    assert unsupported.clarification.unsupported_terms == ["T\u00ecm ng\u01b0\u1eddi m\u1eb7c \u00e1o xanh \u0111ang ch\u1ea1y"]


def test_misplaced_colors_and_operator_symbols_clarify_instead_of_changing_meaning():
    for text in (
        "không có áo đỏ",
        "trắng áo đen",
        "áo trắng | balo đỏ",
        "áo trắng / balo đỏ",
        "áo trắng 其他",
    ):
        result = interpret(text, SCOPE)
        assert result.status == "needs_clarification"
        assert result.interpreted_query is None


def test_explicit_leading_search_person_wrapper_is_removed_before_attribute_parse():
    for text in (
        "Tìm người mặc áo trắng",
        "TÌM KIẾM NGƯỜI MẶC áo trắng",
        "Tìm người áo tím",
        "Tìm người mặc áo trắng không có balo",
    ):
        result = interpret(text, SCOPE)
        assert result.status == "ok"
    assert _conditions("Tìm người mặc áo trắng")["upper_clothing"].colors_any == ["white"]
    assert _conditions("Tìm người áo tím")["upper_clothing"].colors_any == ["purple"]
    assert _conditions("Tìm người mặc áo trắng không có balo")["backpack"].present is False


def test_only_supported_anchored_search_person_wrapper_is_stripped():
    for text in ("không tìm người áo trắng", "tìm người áo trắng đang chạy"):
        result = interpret(text, SCOPE)
        assert result.status == "needs_clarification"
        assert result.interpreted_query is None


def test_scope_is_preserved_and_provider_is_not_used_for_offline_parse():
    def forbidden_provider(*_args, **_kwargs):
        raise AssertionError("offline parser must not call a provider")

    result = interpret("quần đen", SCOPE, provider=forbidden_provider)

    assert result.status == "ok"
    assert result.interpreted_query.camera_ids == ["cam-1"]
    assert result.interpreted_query.video_ids == ["vid-1"]
    assert result.interpreted_query.conditions[0].field == "lower_clothing"


def test_provider_is_skipped_for_offline_complete_parse():
    def forbidden_provider(*_args, **_kwargs):
        raise AssertionError("offline-complete query must not call provider")

    result = interpret("áo trắng", SCOPE, provider=forbidden_provider)
    assert result.status == "ok"


def test_provider_advisory_cannot_claim_unsupported_clause_is_complete():
    import json

    calls = []

    def provider(text, scope, schema_instructions, timeout_seconds):
        calls.append((text, scope, schema_instructions, timeout_seconds))
        return json.dumps(
            {
                "status": "ok",
                "interpreted_query": {
                    "camera_ids": ["cam-1"],
                    "video_ids": ["vid-1"],
                    "time_range": None,
                    "conditions": [],
                    "logic": "and",
                    "semantic_query": "person working",
                },
                "clarification": None,
                "unsupported_terms": [],
                "diagnostics": [],
            }
        )

    result = interpret("người đang làm việc", SCOPE, provider=provider)
    assert len(calls) == 1
    assert calls[0][0] == "người đang làm việc"
    assert calls[0][1] == SCOPE
    assert calls[0][2]
    assert calls[0][3] > 0
    assert result.status == "needs_clarification"
    assert result.interpreted_query is None
    assert result.unsupported_terms == ["người đang làm việc"]


def test_provider_timeout_invalid_json_and_schema_errors_are_sanitized():
    providers = [
        lambda *_args: (_ for _ in ()).throw(TimeoutError("secret timeout detail")),
        lambda *_args: "{not json",
        lambda *_args: {"status": "needs_clarification", "unexpected": "secret"},
        lambda *_args: {"status": "ok", "interpreted_query": None},
    ]
    for provider in providers:
        result = interpret("người đang làm việc", SCOPE, provider=provider)
        assert result.status in {"needs_clarification", "error"}
        assert result.interpreted_query is None
        assert "secret" not in str(result.model_dump())


def test_provider_returning_after_deadline_is_rejected(monkeypatch):
    from types import SimpleNamespace

    import src.agents.search_parser as parser

    ticks = iter((10.0, 12.1))
    monkeypatch.setattr(parser, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    result = interpret(
        "người đang làm việc",
        SCOPE,
        provider=lambda *_args: {
            "status": "needs_clarification",
            "interpreted_query": None,
            "clarification": {
                "reason": "unsupported",
                "question": "Please clarify.",
                "unsupported_terms": ["người đang làm việc"],
            },
            "unsupported_terms": ["người đang làm việc"],
            "diagnostics": [],
        },
    )
    assert result.status == "needs_clarification"
    assert result.diagnostics[0].code == "provider_timeout"


def test_provider_receives_detached_scope_and_conflicting_terms_are_rejected():
    def mutating_provider(_text, provider_scope, _instructions, _timeout):
        provider_scope.camera_ids.append("injected-camera")
        return {
            "status": "needs_clarification",
            "interpreted_query": None,
            "clarification": {
                "reason": "unsupported",
                "question": "Please clarify.",
                "unsupported_terms": ["different term"],
            },
            "unsupported_terms": ["another term"],
            "diagnostics": [],
        }

    result = interpret("người đang làm việc", SCOPE, provider=mutating_provider)
    assert SCOPE.camera_ids == ["cam-1"]
    assert result.status == "needs_clarification"
    assert result.unsupported_terms == ["người đang làm việc"]
    assert result.diagnostics[0].code == "provider_invalid_response"


def test_provider_scope_changes_and_added_assertions_are_rejected():
    import json

    queries = [
        {
            "camera_ids": ["other-camera"],
            "video_ids": ["vid-1"],
            "time_range": None,
            "conditions": [],
            "logic": "and",
            "semantic_query": None,
        },
        {
            "camera_ids": ["cam-1"],
            "video_ids": ["vid-1"],
            "time_range": None,
            "conditions": [
                {
                    "field": "backpack",
                    "present": True,
                    "colors_any": None,
                    "colors_all": None,
                }
            ],
            "logic": "and",
            "semantic_query": None,
        },
    ]
    for query in queries:
        payload = {
            "status": "ok",
            "interpreted_query": query,
            "clarification": None,
            "unsupported_terms": [],
            "diagnostics": [],
        }
        result = interpret(
            "người đang làm việc",
            SCOPE,
            provider=lambda *_args, p=payload: json.dumps(p),
        )
        assert result.status == "needs_clarification"
        assert result.interpreted_query is None
        assert result.unsupported_terms == ["người đang làm việc"]


def test_standalone_color_queries_infer_upper_clothing_or_clarify():
    res = interpret("màu xanh dương", SCOPE)
    assert res.status == "ok"
    assert res.interpreted_query.conditions[0].field == "upper_clothing"
    assert res.interpreted_query.conditions[0].colors_any == ["blue"]

    res_green = interpret("xanh lá", SCOPE)
    assert res_green.status == "ok"
    assert res_green.interpreted_query.conditions[0].field == "upper_clothing"
    assert res_green.interpreted_query.conditions[0].colors_any == ["green"]

    res_ambiguous = interpret("màu xanh", SCOPE)
    assert res_ambiguous.status == "needs_clarification"
    assert res_ambiguous.clarification.reason == "ambiguous_color"

