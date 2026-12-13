"""Standalone query-to-search graph for the search UI.

Contracts
---------
``interpreter(text, scope)`` is called once for the text path and returns an
``InterpretationResult`` (or its exact mapping). Edited input uses the
``interpreted_query`` field and bypasses the interpreter. ``search_service``
is called positionally as ``search_service(query, limit)`` and returns a
``SearchResponse`` (or its exact mapping). Both paths validate queries and the
1..50 limit through the existing DTOs before search.

The graph has no module-level compiled instance and performs no provider,
network, or dataset setup at import time. Provider deadlines belong to the
injected synchronous adapter; the parser checks elapsed time on return but
cannot interrupt an adapter that blocks past its stated deadline.
"""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.models.search import (
    Diagnostic,
    InterpretationResult,
    InterpretRequest,
    SearchRequest,
    SearchResponse,
    SearchScope,
    StructuredQuery,
)


class SearchGraphState(TypedDict, total=False):
    text: str
    scope: SearchScope | dict[str, Any]
    interpreted_query: StructuredQuery | dict[str, Any]
    limit: int
    input_kind: str
    interpretation: InterpretationResult
    query: StructuredQuery
    response: SearchResponse


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(code=code, record_key=None, field=None, message=message)


def _response(
    status: str,
    *,
    query: StructuredQuery | None = None,
    diagnostics: list[Diagnostic] | None = None,
) -> SearchResponse:
    return SearchResponse(
        status=status,
        interpreted_query=query,
        matches=[],
        diagnostics=diagnostics or [],
        total=0,
        truncated=False,
        snapshot_id=None,
        semantic_status="disabled",
        dataset_mode="mock",
    )


def _same_scope(query: StructuredQuery, scope: SearchScope) -> bool:
    return (
        query.camera_ids == scope.camera_ids
        and query.video_ids == scope.video_ids
        and query.time_range == scope.time_range
    )


def _valid_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 50:
        raise ValueError("limit must be an integer from 1 through 50")
    return value


def _validate_interpretation(raw: Any) -> InterpretationResult:
    result = InterpretationResult.model_validate(raw)
    if result.status == "ok":
        if result.interpreted_query is None or result.clarification is not None or result.unsupported_terms:
            raise ValueError("inconsistent interpretation envelope")
    elif result.status == "needs_clarification":
        if result.interpreted_query is not None or result.clarification is None:
            raise ValueError("inconsistent interpretation envelope")
        if result.clarification.unsupported_terms != result.unsupported_terms:
            raise ValueError("inconsistent clarification terms")
    elif result.interpreted_query is not None or result.clarification is not None:
        raise ValueError("inconsistent interpretation envelope")
    return result


def build_search_graph(interpreter, search_service):
    """Build a parse -> validate -> search -> respond LangGraph pipeline.

    Input is either ``{text, scope, limit?}`` or
    ``{interpreted_query, limit?}``. The second form is the UI's edited-query
    path and never reparses. Output contains ``response`` and, for text input,
    the validated ``interpretation`` envelope. Clarifications and all
    validation/provider failures make zero search calls.
    """

    def parse_input(state: SearchGraphState) -> dict[str, Any]:
        # Clear graph-owned fields so caller-supplied state cannot skip nodes.
        clean = {"response": None, "query": None, "interpretation": None}
        if "interpreted_query" in state:
            try:
                return {**clean, "input_kind": "edited", "limit": _valid_limit(state.get("limit", 20))}
            except Exception:
                return {
                    **clean,
                    "input_kind": "invalid",
                    "response": _response("error", diagnostics=[_diagnostic("invalid_limit", "The result limit is invalid.")]),
                }
        try:
            limit = _valid_limit(state.get("limit", 20))
            request = InterpretRequest.model_validate(
                {"text": state.get("text"), "scope": state.get("scope")}
            )
            original_scope = request.scope.model_copy(deep=True)
            interpreter_scope = request.scope.model_copy(deep=True)
            result = _validate_interpretation(interpreter(request.text, interpreter_scope))
            if interpreter_scope != original_scope:
                raise ValueError("interpreter mutated the selected scope")
            parsed_query = result.interpreted_query if result.status == "ok" else None
            return {
                **clean,
                "input_kind": "text",
                "interpretation": result,
                "scope": original_scope,
                "interpreted_query": parsed_query,
                "limit": limit,
            }
        except Exception:
            return {
                **clean,
                "input_kind": "invalid",
                "response": _response(
                    "error",
                    diagnostics=[_diagnostic("interpretation_error", "The query could not be interpreted safely.")],
                ),
            }

    def after_parse(state: SearchGraphState) -> str:
        if state.get("input_kind") == "invalid":
            return "respond"
        if state.get("input_kind") == "text":
            result = state.get("interpretation")
            if result is None or result.status != "ok":
                return "respond"
        return "validate"

    def validate_input(state: SearchGraphState) -> dict[str, Any]:
        try:
            request = SearchRequest.model_validate(
                {"query": state.get("interpreted_query"), "limit": state.get("limit", 20)}
            )
            if state.get("input_kind") == "text":
                result = state.get("interpretation")
                scope = state.get("scope")
                if result is None or result.interpreted_query != request.query:
                    raise ValueError("interpretation query mismatch")
                if not isinstance(scope, SearchScope) or not _same_scope(request.query, scope):
                    raise ValueError("scope mismatch")
            elif state.get("scope") is not None:
                scope = SearchScope.model_validate(state["scope"])
                if not _same_scope(request.query, scope):
                    raise ValueError("scope mismatch")
            return {"query": request.query, "limit": request.limit}
        except Exception:
            return {
                "response": _response(
                    "error",
                    diagnostics=[_diagnostic("invalid_query", "The search query or scope is invalid.")],
                )
            }

    def after_validate(state: SearchGraphState) -> str:
        return "search" if state.get("query") is not None and state.get("response") is None else "respond"

    def perform_search(state: SearchGraphState) -> dict[str, Any]:
        query = state["query"]
        try:
            response = SearchResponse.model_validate(search_service(query, state["limit"]))
            if response.interpreted_query != query:
                raise ValueError("search response query mismatch")
            return {"response": response}
        except Exception:
            return {
                "response": _response(
                    "error",
                    query=query,
                    diagnostics=[_diagnostic("search_error", "Search could not complete safely.")],
                )
            }

    def respond(state: SearchGraphState) -> dict[str, Any]:
        if state.get("response") is not None:
            return {}
        result = state.get("interpretation")
        if result is not None:
            if result.status == "needs_clarification":
                return {
                    "response": _response("needs_clarification", diagnostics=result.diagnostics)
                }
            if result.status == "error":
                return {"response": _response("error", diagnostics=result.diagnostics)}
        return {
            "response": _response(
                "error",
                diagnostics=[_diagnostic("invalid_input", "The search request is invalid.")],
            )
        }

    graph = StateGraph(SearchGraphState)
    graph.add_node("parse", parse_input)
    graph.add_node("validate", validate_input)
    graph.add_node("search", perform_search)
    graph.add_node("respond", respond)
    graph.add_edge(START, "parse")
    graph.add_conditional_edges("parse", after_parse, {"validate": "validate", "respond": "respond"})
    graph.add_conditional_edges("validate", after_validate, {"search": "search", "respond": "respond"})
    graph.add_edge("search", "respond")
    graph.add_edge("respond", END)
    return graph.compile()
