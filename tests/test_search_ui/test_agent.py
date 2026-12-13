from src.agents.search_graph import build_search_graph
from src.models.search import SearchResponse, SearchScope, StructuredQuery

SCOPE = SearchScope.model_validate(
    {"camera_ids": ["cam-1"], "video_ids": ["vid-1"], "time_range": None}
)
QUERY = StructuredQuery.model_validate(
    {
        "camera_ids": ["cam-1"],
        "video_ids": ["vid-1"],
        "time_range": None,
        "conditions": [],
        "logic": "and",
        "semantic_query": "pedestrian",
    }
)


def _response(query, status="ok"):
    return SearchResponse(
        status=status,
        interpreted_query=query,
        matches=[],
        diagnostics=[],
        total=0,
        truncated=False,
        snapshot_id="s1",
        semantic_status="disabled",
        dataset_mode="mock",
    )


def test_text_graph_parses_once_validates_and_searches_with_limit():
    from src.models.search import InterpretationResult

    parses = []
    searches = []

    def interpreter(text, scope):
        parses.append((text, scope))
        return InterpretationResult(
            status="ok",
            interpreted_query=QUERY,
            clarification=None,
            unsupported_terms=[],
            diagnostics=[],
        )

    def search_service(query, limit):
        searches.append((query, limit))
        return _response(query)

    output = build_search_graph(interpreter, search_service).invoke(
        {"text": "find person", "scope": SCOPE, "limit": 7}
    )
    assert parses == [("find person", SCOPE)]
    assert searches == [(QUERY, 7)]
    assert output["response"].status == "ok"


def test_edited_query_bypasses_interpreter_and_uses_validated_default_limit():
    searches = []

    def interpreter(*_args):
        raise AssertionError("edited query must not be reparsed")

    def search_service(query, limit):
        searches.append((query, limit))
        return _response(query)

    output = build_search_graph(interpreter, search_service).invoke(
        {"interpreted_query": QUERY}
    )
    assert searches == [(QUERY, 20)]
    assert output["response"].interpreted_query == QUERY


def test_clarification_and_invalid_inputs_never_call_search():
    from src.models.search import Clarification, InterpretationResult

    searches = []

    def interpreter(text, _scope):
        return InterpretationResult(
            status="needs_clarification",
            interpreted_query=None,
            clarification=Clarification(
                reason="unsupported",
                question="Clarify",
                unsupported_terms=[text],
            ),
            unsupported_terms=[text],
            diagnostics=[],
        )

    def search_service(*args):
        searches.append(args)
        return _response(QUERY)

    graph = build_search_graph(interpreter, search_service)
    clarified = graph.invoke({"text": "ambiguous request", "scope": SCOPE})
    assert clarified["response"].status == "needs_clarification"
    assert clarified["interpretation"].unsupported_terms == ["ambiguous request"]

    for payload in (
        {"interpreted_query": QUERY, "limit": 0},
        {"text": "hello"},
        {"text": "hello", "scope": SCOPE, "limit": True},
    ):
        assert graph.invoke(payload)["response"].status == "error"
    assert searches == []


def test_graph_rejects_mismatched_scope_and_inconsistent_envelopes():
    from src.models.search import Clarification, InterpretationResult

    searches = []

    def search_service(*args):
        searches.append(args)
        return _response(QUERY)

    mismatched = StructuredQuery.model_validate(
        {
            "camera_ids": ["other"],
            "video_ids": ["vid-1"],
            "time_range": None,
            "conditions": [],
            "logic": "and",
            "semantic_query": None,
        }
    )
    graph = build_search_graph(
        lambda *_: InterpretationResult(
            status="ok",
            interpreted_query=mismatched,
            clarification=None,
            unsupported_terms=[],
            diagnostics=[],
        ),
        search_service,
    )
    result = graph.invoke({"text": "x", "scope": SCOPE})
    assert result["response"].status == "error"

    inconsistent = build_search_graph(
        lambda *_: InterpretationResult(
            status="needs_clarification",
            interpreted_query=None,
            clarification=Clarification(
                reason="unsupported", question="Clarify", unsupported_terms=["other"]
            ),
            unsupported_terms=["x"],
            diagnostics=[],
        ),
        search_service,
    ).invoke({"text": "x", "scope": SCOPE})
    assert inconsistent["response"].status == "error"

    caller_scope = {"camera_ids": ["cam-1"], "video_ids": ["vid-1"], "time_range": None}

    def mutating_interpreter(_text, interpreter_scope):
        interpreter_scope.camera_ids.append("injected-camera")
        return InterpretationResult(
            status="ok",
            interpreted_query=QUERY,
            clarification=None,
            unsupported_terms=[],
            diagnostics=[],
        )

    mutated = build_search_graph(mutating_interpreter, search_service).invoke(
        {"text": "x", "scope": caller_scope}
    )
    assert mutated["response"].status == "error"
    assert caller_scope["camera_ids"] == ["cam-1"]

    edited_scope_mismatch = build_search_graph(lambda *_: None, search_service).invoke(
        {"interpreted_query": QUERY, "scope": {"camera_ids": ["other"], "video_ids": ["vid-1"], "time_range": None}}
    )
    assert edited_scope_mismatch["response"].status == "error"

    injected_response = _response(QUERY).model_copy(update={"snapshot_id": "caller-injected"})
    injected_internal_state = build_search_graph(lambda *_: None, search_service).invoke(
        {"interpreted_query": QUERY, "query": QUERY, "response": injected_response}
    )
    assert injected_internal_state["response"].status == "ok"
    assert injected_internal_state["response"].snapshot_id == "s1"
    assert searches == [(QUERY, 20)]
