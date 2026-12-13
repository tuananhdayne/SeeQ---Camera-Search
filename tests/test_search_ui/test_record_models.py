from datetime import datetime

import pytest
from pydantic import ValidationError

from src.models.search import (
    Attributes,
    AttributeValue,
    Description,
    RecordKey,
    SearchRecord,
    VideoMetadata,
)


def _attributes(**overrides):
    fields = {
        "hat": {"present": None, "colors": None, "evidence_ids": []},
        "upper_clothing": {"present": None, "colors": None, "evidence_ids": []},
        "lower_clothing": {"present": None, "colors": None, "evidence_ids": []},
        "handbag": {"present": None, "colors": None, "evidence_ids": []},
        "backpack": {"present": None, "colors": None, "evidence_ids": []},
    }
    fields.update(overrides)
    return fields


def _record(**overrides):
    value = {
        "schema_version": "1.0",
        "camera_id": "c1",
        "video_id": "v1",
        "run_id": "r1",
        "track_id": "t1",
        "start_ms": 0,
        "end_ms": 4000,
        "attributes": _attributes(),
        "description": None,
        "evidence": [
            {
                "sample_id": "s1",
                "time_ms": 1000,
                "image_path": "samples/s1.jpg",
                "bbox_xyxy": [10, 20, 100, 200],
            }
        ],
    }
    value.update(overrides)
    return value


def test_attributes_require_all_five_fields():
    fields = _attributes()
    del fields["backpack"]

    with pytest.raises(ValidationError):
        Attributes.model_validate(fields)


def test_unknown_and_absent_are_distinct():
    unknown = AttributeValue.model_validate(
        {"present": None, "colors": None, "evidence_ids": []}
    )
    absent = AttributeValue.model_validate(
        {"present": False, "colors": None, "evidence_ids": ["s1"]}
    )

    assert unknown.present is None
    assert absent.present is False
    assert unknown != absent


def test_absent_cannot_have_colors():
    with pytest.raises(ValidationError):
        AttributeValue.model_validate(
            {"present": False, "colors": ["red"], "evidence_ids": ["s1"]}
        )


def test_present_unknown_color_is_valid():
    value = AttributeValue.model_validate(
        {"present": True, "colors": None, "evidence_ids": ["s1"]}
    )

    assert value.present is True
    assert value.colors is None


@pytest.mark.parametrize("colors", [[], ["red", "red"], ["teal"]])
def test_colors_reject_empty_duplicates_and_unknown_values(colors):
    with pytest.raises(ValidationError):
        AttributeValue.model_validate(
            {"present": True, "colors": colors, "evidence_ids": ["s1"]}
        )


@pytest.mark.parametrize(
    "color",
    [
        "black",
        "white",
        "gray",
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "pink",
        "brown",
        "beige",
    ],
)
def test_exact_supported_color_values_are_accepted(color):
    value = AttributeValue.model_validate(
        {"present": True, "colors": [color], "evidence_ids": ["s1"]}
    )

    assert value.colors == [color]


@pytest.mark.parametrize(
    "present,evidence_ids",
    [(True, []), (False, [])],
)
def test_explicit_presence_requires_reference(present, evidence_ids):
    with pytest.raises(ValidationError):
        AttributeValue.model_validate(
            {"present": present, "colors": None, "evidence_ids": evidence_ids}
        )


@pytest.mark.parametrize("present", [1, "true", "false"])
def test_presence_rejects_non_boolean_values(present):
    with pytest.raises(ValidationError):
        AttributeValue.model_validate(
            {"present": present, "colors": None, "evidence_ids": ["s1"]}
        )


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        SearchRecord.model_validate({**_record(), "unexpected": "value"})


def test_record_key_includes_camera_video_run_and_track():
    first = RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1")
    same_video_other_camera = RecordKey(
        camera_id="c2", video_id="v1", run_id="r1", track_id="t1"
    )
    other_run = RecordKey(camera_id="c1", video_id="v1", run_id="r2", track_id="t1")

    assert len({first, same_video_other_camera, other_run}) == 3
    assert first.camera_id == "c1"


@pytest.mark.parametrize("field,value", [("start_ms", True), ("start_ms", "0")])
def test_record_milliseconds_reject_bool_and_string(field, value):
    with pytest.raises(ValidationError):
        SearchRecord.model_validate(_record(**{field: value}))


def test_record_ids_reject_numeric_values_instead_of_coercing_them():
    with pytest.raises(ValidationError):
        SearchRecord.model_validate(_record(camera_id=123))


def test_record_times_must_be_nonnegative_and_ordered():
    for overrides in ({"start_ms": -1}, {"start_ms": 2000, "end_ms": 1000}):
        with pytest.raises(ValidationError):
            SearchRecord.model_validate(_record(**overrides))


@pytest.mark.parametrize(
    "bbox",
    [
        [10, 20, 10, 30],
        [10, 20, 30, 20],
        [10, 20, float("nan"), 30],
        [10, 20, float("inf"), 30],
        [10, 20, True, 30],
    ],
)
def test_bbox_requires_finite_coordinates_and_positive_area(bbox):
    with pytest.raises(ValidationError):
        SearchRecord.model_validate(_record(evidence=[{**_record()["evidence"][0], "bbox_xyxy": bbox}]))


def test_record_json_shape_accepts_bbox_list_and_round_trips_null_and_false():
    raw = _record(
        attributes=_attributes(
            backpack={"present": False, "colors": None, "evidence_ids": ["s1"]}
        )
    )

    record = SearchRecord.model_validate(raw)
    serialized = record.model_dump(mode="json")
    restored = SearchRecord.model_validate(serialized)

    assert isinstance(raw["evidence"][0]["bbox_xyxy"], list)
    assert restored.attributes.backpack.present is False
    assert restored.attributes.hat.present is None


def test_metadata_accepts_iso_datetime_string_and_null():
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
    unknown_time = VideoMetadata.model_validate(
        {
            "camera_id": "c1",
            "video_id": "v2",
            "video_path": "videos/v2.mp4",
            "width": 640,
            "height": 480,
            "duration_ms": 6000,
            "recorded_at": None,
        }
    )

    assert isinstance(metadata.recorded_at, datetime)
    assert unknown_time.recorded_at is None


def test_metadata_rejects_naive_datetime_and_invalid_dimensions():
    base = {
        "camera_id": "c1",
        "video_id": "v1",
        "video_path": "videos/v1.mp4",
        "width": 640,
        "height": 480,
        "duration_ms": 6000,
        "recorded_at": None,
    }
    for overrides in (
        {"recorded_at": datetime(2026, 1, 2, 3, 4, 5)},
        {"width": 0},
        {"height": -1},
        {"duration_ms": -1},
        {"duration_ms": True},
    ):
        with pytest.raises(ValidationError):
            VideoMetadata.model_validate({**base, **overrides})


@pytest.mark.parametrize("recorded_at", [0, 1_700_000_000, True])
def test_metadata_rejects_epoch_and_boolean_recorded_at(recorded_at):
    with pytest.raises(ValidationError):
        VideoMetadata.model_validate(
            {
                "camera_id": "c1",
                "video_id": "v1",
                "video_path": "videos/v1.mp4",
                "width": 640,
                "height": 480,
                "duration_ms": 6000,
                "recorded_at": recorded_at,
            }
        )


def test_description_requires_nonblank_text_and_evidence_reference():
    for payload in (
        {"text": "  ", "language": "vi", "evidence_ids": ["s1"]},
        {"text": "Mô tả", "language": "vi", "evidence_ids": []},
    ):
        with pytest.raises(ValidationError):
            Description.model_validate(payload)


def test_evidence_time_must_be_inside_track_interval():
    with pytest.raises(ValidationError):
        SearchRecord.model_validate(
            _record(evidence=[{**_record()["evidence"][0], "time_ms": 4001}])
        )
