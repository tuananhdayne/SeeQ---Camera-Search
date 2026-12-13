import json
from pathlib import Path

import pytest

from src.models.search import Condition, RecordKey, SearchRecord, StructuredQuery, TimeRange, VideoMetadata
from src.services.search.json_repository import DatasetSnapshot
from src.services.search.structured import StructuredMatch, filter_records

FIXTURE_ROOT = Path(__file__).parents[2] / "data" / "index" / "search_ui" / "fixtures"


@pytest.fixture
def snapshot():
    videos = [
        VideoMetadata.model_validate(json.loads(line))
        for line in (FIXTURE_ROOT / "videos.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    raw_records = [
        json.loads(line)
        for line in (FIXTURE_ROOT / "records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    records = {
        RecordKey.model_validate({name: raw[name] for name in ("camera_id", "video_id", "run_id", "track_id")}): SearchRecord.model_validate(raw)
        for raw in raw_records
    }
    return DatasetSnapshot(
        snapshot_id="fixture",
        records=records,
        videos={(video.camera_id, video.video_id): video for video in videos},
        active_runs={("c1", "v1"): "r1", ("c1", "v2"): "r1", ("c2", "v1"): "r1"},
        semantic_eligible=set(),
        sample_media={},
        diagnostics=[],
        dataset_mode="mock",
    )


def query(*, cameras=None, video_ids=None, time_range=None, conditions=()):
    return StructuredQuery(
        camera_ids=cameras,
        video_ids=video_ids,
        time_range=time_range,
        conditions=list(conditions),
        logic="and",
        semantic_query=None,
    )


def condition(field, *, present=None, colors_any=None, colors_all=None):
    return Condition(field=field, present=present, colors_any=colors_any, colors_all=colors_all)


def keys(matches):
    return [(m.record.camera_id, m.record.video_id, m.record.run_id, m.record.track_id) for m in matches]


def test_false_excludes_unknown(snapshot):
    matches = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], conditions=[condition("backpack", present=False)]))
    assert keys(matches) == [("c1", "v1", "r1", "t1")]


def test_inactive_run_excluded(snapshot):
    matches = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"]))
    assert all(match.record.run_id == "r1" for match in matches)
    assert ("c1", "v1", "r2", "t1") not in keys(matches)


def test_color_any_vs_all(snapshot):
    scope = dict(cameras=["c1"], video_ids=["v2"])
    assert keys(filter_records(snapshot, query(**scope, conditions=[condition("upper_clothing", present=True, colors_any=["red", "white"])]))) == [("c1", "v2", "r1", "t1")]
    assert keys(filter_records(snapshot, query(**scope, conditions=[condition("upper_clothing", present=True, colors_all=["red", "blue"])]))) == [("c1", "v2", "r1", "t1")]
    assert filter_records(snapshot, query(**scope, conditions=[condition("upper_clothing", present=True, colors_all=["red", "white"])])) == []


def test_scope_is_intersection(snapshot):
    matches = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1", "v2"]))
    assert {key[:2] for key in keys(matches)} == {("c1", "v1"), ("c1", "v2")}
    assert all(key[0] == "c1" for key in keys(matches))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cameras": ["unknown"]},
        {"cameras": ["c1"], "video_ids": ["unknown"]},
        {"cameras": ["c2"], "video_ids": ["v2"]},
    ],
)
def test_invalid_scope_not_broadened(snapshot, kwargs):
    with pytest.raises(ValueError, match="invalid_scope"):
        filter_records(snapshot, query(**kwargs))


def test_duplicate_track_does_not_join(snapshot):
    # The red upper clothing belongs to F, while the brown handbag belongs to A.
    matches = filter_records(
        snapshot,
        query(
            cameras=["c1"],
            video_ids=["v1"],
            conditions=[
                condition("upper_clothing", present=True, colors_any=["red"]),
                condition("handbag", present=True, colors_any=["brown"]),
            ],
        ),
    )
    assert matches == []


def test_null_condition_noop(snapshot):
    matches = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], conditions=[condition("backpack")]))
    assert keys(matches) == [("c1", "v1", "r1", "t1"), ("c1", "v1", "r1", "t2"), ("c1", "v1", "r1", "t3")]
    assert all(match.matched_conditions == [] for match in matches)


def test_no_results_is_empty(snapshot):
    assert filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], conditions=[condition("upper_clothing", present=True, colors_any=["purple"])])) == []


def test_condition_evidence_must_be_in_range(snapshot):
    handbag = condition("handbag", present=True, colors_any=["brown"])
    assert filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], time_range=TimeRange(start_ms=0, end_ms=2000), conditions=[handbag])) == []
    at_s2 = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], time_range=TimeRange(start_ms=3000, end_ms=3000), conditions=[handbag]))
    assert keys(at_s2) == [("c1", "v1", "r1", "t1")]
    assert at_s2[0].matched_conditions[0].evidence_ids == ["s2"]

    together = filter_records(
        snapshot,
        query(
            cameras=["c1"],
            video_ids=["v1"],
            time_range=TimeRange(start_ms=0, end_ms=4000),
            conditions=[condition("upper_clothing", present=True, colors_any=["white"]), handbag],
        ),
    )
    assert keys(together) == [("c1", "v1", "r1", "t1")]
    assert [item.evidence_ids for item in together[0].matched_conditions] == [["s1"], ["s2"]]
    assert together[0].preview_sample_id == "s1"


def test_conditions_can_be_supported_by_distinct_samples(snapshot):
    matches = filter_records(
        snapshot,
        query(
            cameras=["c1"],
            video_ids=["v1"],
            time_range=TimeRange(start_ms=0, end_ms=4000),
            conditions=[condition("upper_clothing", present=True, colors_any=["white"]), condition("handbag", present=True, colors_any=["brown"])],
        ),
    )
    assert keys(matches) == [("c1", "v1", "r1", "t1")]
    assert matches[0].matched_conditions[0].evidence_ids == ["s1"]
    assert matches[0].matched_conditions[1].evidence_ids == ["s2"]
    assert matches[0].preview_sample_id == "s1"


def test_preview_uses_condition_evidence_when_present(snapshot):
    matches = filter_records(
        snapshot,
        query(
            cameras=["c1"],
            video_ids=["v1"],
            conditions=[condition("handbag", present=True, colors_any=["brown"])],
        ),
    )
    assert keys(matches) == [("c1", "v1", "r1", "t1")]
    assert matches[0].matched_conditions[0].evidence_ids == ["s2"]
    assert matches[0].preview_sample_id == "s2"


def test_uploaded_track_prefers_in_range_preview_when_evidence_is_elsewhere(snapshot):
    key = RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1")
    snapshot.records[key] = snapshot.records[key].model_copy(update={"presence_intervals": [(0, 4000)]})
    matches = filter_records(
        snapshot,
        query(
            cameras=["c1"], video_ids=["v1"], time_range=TimeRange(start_ms=1000, end_ms=1000),
            conditions=[condition("handbag", present=True, colors_any=["brown"])],
        ),
    )
    assert keys(matches) == [("c1", "v1", "r1", "t1")]
    assert matches[0].matched_conditions[0].evidence_ids == ["s2"]
    assert matches[0].preview_sample_id == "s1"


def test_preview_and_sort_stable(snapshot):
    matches = filter_records(snapshot, query(cameras=["c1", "c2"]))
    assert keys(matches) == [
        ("c1", "v1", "r1", "t1"),
        ("c1", "v1", "r1", "t2"),
        ("c1", "v1", "r1", "t3"),
        ("c1", "v2", "r1", "t1"),
        ("c2", "v1", "r1", "t1"),
    ]
    assert all(match.preview_sample_id == "s1" for match in matches)
    assert all(isinstance(match, StructuredMatch) for match in matches)


def test_time_range_is_inclusive_and_empty_conditions_need_preview_evidence(snapshot):
    at_s1 = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], time_range=TimeRange(start_ms=1000, end_ms=1000)))
    assert keys(at_s1) == [("c1", "v1", "r1", "t1"), ("c1", "v1", "r1", "t2"), ("c1", "v1", "r1", "t3")]
    assert all(match.preview_sample_id == "s1" for match in at_s1)
    no_samples = filter_records(snapshot, query(cameras=["c1"], video_ids=["v1"], time_range=TimeRange(start_ms=2000, end_ms=2999)))
    assert no_samples == []
