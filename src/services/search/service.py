"""Structured search orchestration for the offline demo."""

from src.models.search import Diagnostic, SearchMatch, SearchResponse, StructuredQuery
from src.services.search.json_repository import DatasetSnapshot
from src.services.search.structured import StructuredMatch, filter_records


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(code=code, record_key=None, field=None, message=message)


def search_records(
    snapshot: DatasetSnapshot,
    query: StructuredQuery,
    limit: int = 20,
    ranker=None,
    *,
    data_root=None,
) -> SearchResponse:
    """Filter every candidate first, then optionally rank and apply the limit.

    Ranking receives only structured matches, so excluded records can never affect
    candidate ordering. A missing or failing ranker preserves structured results.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")
    matches: list[StructuredMatch] = filter_records(snapshot, query)
    diagnostics = list(snapshot.diagnostics)
    semantic_status = "disabled"
    ordered_matches: list[SearchMatch]
    if query.semantic_query is not None:
        semantic_status = "unavailable"
        if ranker is None:
            diagnostics.append(_diagnostic("semantic_unavailable", "Semantic ranking is disabled; structured matches are shown."))
            ordered_matches = [
                SearchMatch(
                    record=match.record,
                    matched_conditions=match.matched_conditions,
                    preview_sample_id=match.preview_sample_id,
                    semantic_score=None,
                    sample_media=[],
                )
                for match in matches
            ]
        else:
            try:
                ranking = ranker(matches, query, snapshot=snapshot, data_root=data_root, time_range=query.time_range)
                semantic_status = ranking.status
                diagnostics.extend(ranking.diagnostics)
                ordered_matches = ranking.ranked + ranking.unranked
            except Exception:
                diagnostics.append(_diagnostic("semantic_unavailable", "Semantic ranking failed; structured matches are shown."))
                ordered_matches = []
            if not ordered_matches:
                ordered_matches = [
                    SearchMatch(
                        record=match.record,
                        matched_conditions=match.matched_conditions,
                        preview_sample_id=match.preview_sample_id,
                        semantic_score=None,
                        sample_media=[],
                    )
                    for match in matches
                ]
    else:
        ordered_matches = [
            SearchMatch(
                record=match.record,
                matched_conditions=match.matched_conditions,
                preview_sample_id=match.preview_sample_id,
                semantic_score=None,
                sample_media=[],
            )
            for match in matches
        ]
    total = len(matches)
    result_matches = ordered_matches[:limit]
    return SearchResponse(
        status="ok",
        interpreted_query=query,
        matches=result_matches,
        diagnostics=diagnostics,
        total=total,
        truncated=total > len(result_matches),
        snapshot_id=snapshot.snapshot_id,
        semantic_status=semantic_status,
        dataset_mode=snapshot.dataset_mode,
    )
