import pytest
from pydantic import ValidationError

from src.models.search import (
    Clarification,
    Condition,
    InterpretationResult,
    InterpretRequest,
    MatchedCondition,
    SampleMedia,
    SampleMediaMetadata,
    SearchRequest,
    SearchResponse,
    SearchScope,
    StructuredQuery,
    TimeRange,
    VideoMetadata,
)


def _condition(**overrides):
    return {
        "field": "upper_clothing",
        "present": True,
        "colors_any": ["red"],
        "colors_all": None,
        **overrides,
    }


def _query(**overrides):
    return {
        "camera_ids": ["c1"],
        "video_ids": ["v1"],
        "time_range": {"start_ms": 0, "end_ms": 4000},
        "conditions": [_condition()],
        "logic": "and",
        "semantic_query": None,
        **overrides,
    }


def _record():
    unknown = {"present": None, "colors": None, "evidence_ids": []}
    explicit_absent = {"present": False, "colors": None, "evidence_ids": ["s1"]}
    return {
        "schema_version": "1.0",
        "camera_id": "c1",
        "video_id": "v1",
        "run_id": "r1",
        "track_id": "t1",
        "start_ms": 0,
        "end_ms": 4000,
        "attributes": {
            "hat": unknown,
            "upper_clothing": {"present": True, "colors": ["red"], "evidence_ids": ["s1"]},
            "lower_clothing": unknown,
            "handbag": unknown,
            "backpack": explicit_absent,
        },
        "description": None,
        "evidence": [
            {"sample_id": "s1", "time_ms": 1000, "image_path": "samples/s1.jpg", "bbox_xyxy": [10, 20, 100, 200]}
        ],
    }


def _response(**overrides):
    return {
        "status": "ok",
        "interpreted_query": _query(),
        "matches": [
            {
                "record": _record(),
                "matched_conditions": [{"condition_index": 0, "evidence_ids": ["s1"]}],
                "preview_sample_id": "s1",
                "semantic_score": None,
                "sample_media": [
                    {
                        "sample_id": "s1",
                        "url": "/media/c1/v1/r1/t1/s1",
                        "metadata": {"image_kind": "frame", "frame_width": 640, "frame_height": 480},
                        "available": True,
                    }
                ],
            }
        ],
        "diagnostics": [],
        "total": 1,
        "truncated": False,
        "snapshot_id": "snap-1",
        "semantic_status": "disabled",
        "dataset_mode": "mock",
        **overrides,
    }


@pytest.mark.parametrize(
    "payload",
    [
        _condition(colors_all=["red"]),
        _condition(colors_any=["red"], colors_all=["blue"]),
    ],
)
def test_colors_any_all_mutually_exclusive(payload):
    with pytest.raises(ValidationError):
        Condition.model_validate(payload)


@pytest.mark.parametrize("payload", [_condition(present=False), _condition(present=None)])
def test_color_requires_present_true(payload):
    with pytest.raises(ValidationError):
        Condition.model_validate(payload)


def test_null_query_is_unconstrained():
    condition = Condition.model_validate(
        {"field": "hat", "present": None, "colors_any": None, "colors_all": None}
    )

    assert condition.present is None
    assert condition.colors_any is None
    assert condition.colors_all is None
    assert StructuredQuery.model_validate(_query(conditions=[condition.model_dump()])).conditions == [condition]


@pytest.mark.parametrize("present", [1, "true"])
def test_condition_presence_requires_json_boolean(present):
    with pytest.raises(ValidationError):
        Condition.model_validate(_condition(present=present))


def test_duplicate_condition_field_rejected():
    with pytest.raises(ValidationError):
        StructuredQuery.model_validate(_query(conditions=[_condition(), {**_condition(), "colors_any": None}]))


def test_or_logic_rejected():
    with pytest.raises(ValidationError):
        StructuredQuery.model_validate(_query(logic="or"))


def test_scope_accepts_either_dimension_and_intersection():
    assert SearchScope.model_validate({"camera_ids": None, "video_ids": ["v1"], "time_range": None})
    assert SearchScope.model_validate({"camera_ids": ["c1"], "video_ids": None, "time_range": None})
    assert SearchScope.model_validate({"camera_ids": ["c1"], "video_ids": ["v1"], "time_range": None})


@pytest.mark.parametrize(
    "payload",
    [
        {"camera_ids": None, "video_ids": None, "time_range": None},
        {"camera_ids": [], "video_ids": ["v1"], "time_range": None},
        {"camera_ids": ["c1"], "video_ids": [], "time_range": None},
        {"camera_ids": ["c1", "c1"], "video_ids": None, "time_range": None},
        {"camera_ids": None, "video_ids": ["v1", "v1"], "time_range": None},
        {"camera_ids": [" "], "video_ids": None, "time_range": None},
    ],
)
def test_scope_requires_nonempty_unique_nonblank_dimension(payload):
    with pytest.raises(ValidationError):
        SearchScope.model_validate(payload)


def test_time_range_uses_inclusive_nonnegative_integer_offsets():
    assert TimeRange.model_validate({"start_ms": 0, "end_ms": 0}).end_ms == 0
    assert TimeRange.model_validate({"start_ms": 20, "end_ms": 20}).start_ms == 20
    for payload in (
        {"start_ms": -1, "end_ms": 10},
        {"start_ms": 11, "end_ms": 10},
        {"start_ms": True, "end_ms": 10},
        {"start_ms": 0, "end_ms": "10"},
    ):
        with pytest.raises(ValidationError):
            TimeRange.model_validate(payload)


def test_semantic_query_rejects_whitespace():
    with pytest.raises(ValidationError):
        StructuredQuery.model_validate(_query(semantic_query=" \t "))


def test_search_request_defaults_limit_and_enforces_strict_bounds():
    request = SearchRequest.model_validate({"query": _query()})
    assert request.limit == 20
    for limit in (0, 51, True, "20"):
        with pytest.raises(ValidationError):
            SearchRequest.model_validate({"query": _query(), "limit": limit})
    assert SearchRequest.model_validate({"query": _query(), "limit": 1}).limit == 1
    assert SearchRequest.model_validate({"query": _query(), "limit": 50}).limit == 50


def test_interpret_request_and_clarification_use_c2_shape():
    request = InterpretRequest.model_validate(
        {"text": "áo đỏ", "scope": {"camera_ids": ["c1"], "video_ids": None, "time_range": None}}
    )
    clarification = Clarification.model_validate(
        {"reason": "ambiguous", "question": "Túi nào?", "unsupported_terms": ["túi"]}
    )
    result = InterpretationResult.model_validate(
        {
            "status": "needs_clarification",
            "interpreted_query": None,
            "clarification": clarification.model_dump(),
            "unsupported_terms": ["túi"],
            "diagnostics": [],
        }
    )

    assert request.text == "áo đỏ"
    assert result.clarification.question == "Túi nào?"


def test_response_preserves_nested_record_evidence_and_scoped_media():
    response = SearchResponse.model_validate(_response())

    match = response.matches[0]
    assert match.record.camera_id == "c1"
    assert match.record.video_id == "v1"
    assert match.record.run_id == "r1"
    assert match.record.track_id == "t1"
    assert match.record.evidence[0].sample_id == "s1"
    assert match.matched_conditions == [MatchedCondition(condition_index=0, evidence_ids=["s1"])]
    assert match.sample_media == [
        SampleMedia(
            sample_id="s1",
            url="/media/c1/v1/r1/t1/s1",
            metadata=SampleMediaMetadata(image_kind="frame", frame_width=640, frame_height=480),
            available=True,
        )
    ]
    assert match.semantic_score is None
    assert "probability" not in match.model_dump()


@pytest.mark.parametrize("score", [-1.0, 0.25, 1, 1.0, None])
def test_semantic_score_accepts_only_finite_cosine_range(score):
    response = _response()
    response["matches"][0]["semantic_score"] = score
    assert SearchResponse.model_validate(response).matches[0].semantic_score == score


@pytest.mark.parametrize("score", [-1.01, 1.01, float("nan"), float("inf")])
def test_semantic_score_rejects_values_outside_finite_cosine_range(score):
    response = _response()
    response["matches"][0]["semantic_score"] = score
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(response)


@pytest.mark.parametrize("score", [True, "0.5"])
def test_semantic_score_rejects_boolean_and_string(score):
    response = _response()
    response["matches"][0]["semantic_score"] = score
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(response)


@pytest.mark.parametrize("status", ["ok", "needs_clarification", "not_ready", "error"])
def test_search_response_accepts_only_documented_status_values(status):
    assert SearchResponse.model_validate(_response(status=status)).status == status


def test_response_boolean_is_strict_and_status_fields_reject_unknown_values():
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(_response(truncated=1))
    payload = _response()
    payload["matches"][0]["sample_media"][0]["available"] = 1
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(payload)
    for payload in (
        _response(status="partial"),
        _response(semantic_status="not_ready"),
        _response(dataset_mode="fixture"),
    ):
        with pytest.raises(ValidationError):
            SearchResponse.model_validate(payload)


@pytest.mark.parametrize("total", [True, "1"])
def test_search_response_total_requires_integer(total):
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(_response(total=total))


@pytest.mark.parametrize(
    "metadata",
    [
        {"image_kind": "frame", "frame_width": 0, "frame_height": 480},
        {"image_kind": "frame", "frame_width": True, "frame_height": 480},
        {"image_kind": "frame", "frame_width": "640", "frame_height": 480},
        {"image_kind": "crop", "frame_width": 640, "frame_height": -1},
    ],
)
def test_sample_media_frame_dimensions_require_positive_integers(metadata):
    response = _response()
    response["matches"][0]["sample_media"][0]["metadata"] = metadata
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(response)


def test_response_preview_and_matched_evidence_must_exist_in_record():
    payload = _response()
    payload["matches"][0]["preview_sample_id"] = "missing"
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(payload)

    payload = _response()
    payload["matches"][0]["matched_conditions"][0]["evidence_ids"] = ["missing"]
    with pytest.raises(ValidationError):
        SearchResponse.model_validate(payload)


def test_json_arrays_and_iso_dates_remain_accepted_in_nested_models():
    payload = _response()
    payload["matches"][0]["record"]["evidence"][0]["bbox_xyxy"] = [10, 20, 100, 200]
    parsed = SearchResponse.model_validate(payload)
    metadata = VideoMetadata.model_validate(
        {
            "camera_id": "c1",
            "video_id": "v1",
            "video_path": "videos/v1.mp4",
            "width": 640,
            "height": 480,
            "duration_ms": 6000,
            "recorded_at": "2026-01-02T03:04:05+07:00",
        }
    )

    assert parsed.matches[0].record.evidence[0].bbox_xyxy == (10.0, 20.0, 100.0, 200.0)
    assert metadata.recorded_at.isoformat() == "2026-01-02T03:04:05+07:00"
