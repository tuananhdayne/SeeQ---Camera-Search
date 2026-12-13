import math
from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from src.models.vehicle import (
    BOOLEAN_FIELDS,
    CHOICES,
    CLASS_BY_ID,
    CLASS_FIELDS,
    COMMON_FIELDS,
    ObjectClass,
    VehicleValue,
)

Color = Literal[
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
    "dark",
]
AttributeField = Literal["hat", "upper_clothing", "lower_clothing", "handbag", "backpack", "shoes"]


class _DTO(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _validate_identifier(value: str) -> str:
    return _nonblank(value)


class RecordKey(_DTO):
    camera_id: str
    video_id: str
    run_id: str
    track_id: str

    @field_validator("camera_id", "video_id", "run_id", "track_id")
    @classmethod
    def identifiers_are_nonblank(cls, value: str) -> str:
        return _validate_identifier(value)


class AttributeValue(_DTO):
    present: bool | None = Field(strict=True)
    colors: list[Color] | None
    evidence_ids: list[str]

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_nonblank(cls, values: list[str]) -> list[str]:
        return [_validate_identifier(value) for value in values]

    @field_validator("colors")
    @classmethod
    def colors_are_nonempty_and_unique(cls, values: list[Color] | None) -> list[Color] | None:
        if values is not None and (not values or len(values) != len(set(values))):
            raise ValueError("colors must be null or a nonempty unique list")
        return values

    @model_validator(mode="after")
    def presence_and_evidence_are_consistent(self):
        if self.present is not True and self.colors is not None:
            raise ValueError("colors require present=true")
        if self.present is not None and not self.evidence_ids:
            raise ValueError("explicit presence requires evidence")
        return self


class Attributes(_DTO):
    hat: AttributeValue
    upper_clothing: AttributeValue
    lower_clothing: AttributeValue
    handbag: AttributeValue
    backpack: AttributeValue
    shoes: AttributeValue = Field(default_factory=lambda: AttributeValue(present=None, colors=None, evidence_ids=[]))


class Description(_DTO):
    text: str
    language: Literal["vi"]
    evidence_ids: list[str]

    @field_validator("text")
    @classmethod
    def text_is_nonblank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_nonempty_and_nonblank(cls, values: list[str]) -> list[str]:
        if not values:
            raise ValueError("description requires evidence")
        return [_validate_identifier(value) for value in values]


class Evidence(_DTO):
    sample_id: str
    time_ms: int = Field(strict=True, ge=0)
    image_path: str
    bbox_xyxy: tuple[float, float, float, float]

    @field_validator("sample_id", "image_path")
    @classmethod
    def values_are_nonblank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("bbox_xyxy", mode="before")
    @classmethod
    def coordinates_are_json_numbers(cls, value):
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("bbox_xyxy must contain four coordinates")
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            raise ValueError("bbox coordinates must be numbers")
        return value

    @field_validator("bbox_xyxy")
    @classmethod
    def bbox_is_finite_and_has_area(cls, value: tuple[float, float, float, float]):
        if not all(math.isfinite(coordinate) for coordinate in value):
            raise ValueError("bbox coordinates must be finite")
        x1, y1, x2, y2 = value
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have positive area")
        return value


class SearchRecord(_DTO):
    schema_version: Literal["1.0"]
    camera_id: str
    video_id: str
    run_id: str
    track_id: str
    object_type: Literal["person", "vehicle"] = "person"
    object_class: ObjectClass = "person"
    detector_class_id: int | None = Field(default=None, strict=True, ge=0)
    vehicle_attributes: dict[str, VehicleValue] = Field(default_factory=dict)
    start_ms: int = Field(strict=True, ge=0)
    end_ms: int = Field(strict=True, ge=0)
    presence_intervals: list[tuple[StrictInt, StrictInt]] | None = None
    attributes: Attributes
    description: Description | None
    evidence: list[Evidence]

    @field_validator("camera_id", "video_id", "run_id", "track_id")
    @classmethod
    def identifiers_are_nonblank(cls, value: str) -> str:
        return _validate_identifier(value)

    @model_validator(mode="after")
    def interval_and_references_are_valid(self):
        if (self.object_class == "person") != (self.object_type == "person"):
            raise ValueError("Object type and detector class disagree")
        if self.detector_class_id is not None and CLASS_BY_ID.get(self.detector_class_id) != self.object_class:
            raise ValueError("COCO detector class ID disagrees with object class")
        if self.object_type == "vehicle":
            if set(self.vehicle_attributes) != set(COMMON_FIELDS) | set(CLASS_FIELDS[self.object_class]):
                raise ValueError("Vehicle properties must match the detector class")
            for name, item in self.vehicle_attributes.items():
                value = item.value
                if value is None:
                    continue
                if name in BOOLEAN_FIELDS and not isinstance(value, bool):
                    raise ValueError("Vehicle flags must be boolean")
                if name in CHOICES and (not isinstance(value, str) or value not in CHOICES[name]):
                    raise ValueError("Invalid vehicle subtype")
                if name == "color" and (not isinstance(value, list) or not set(value).issubset(get_args(Color))):
                    raise ValueError("Invalid vehicle colors")
                if (
                    name not in BOOLEAN_FIELDS
                    and name not in CHOICES
                    and name != "color"
                    and not isinstance(value, str)
                ):
                    raise ValueError("Vehicle text must be a string")
        elif self.vehicle_attributes:
            raise ValueError("Person tracks cannot carry vehicle properties")
        if self.start_ms > self.end_ms:
            raise ValueError("start_ms must be less than or equal to end_ms")
        if self.presence_intervals is not None:
            previous_end = -1
            for start, end in self.presence_intervals:
                if start < self.start_ms or end > self.end_ms or start > end or start <= previous_end:
                    raise ValueError("presence intervals must be ordered and inside the track interval")
                previous_end = end
        sample_ids = [sample.sample_id for sample in self.evidence]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("evidence sample_id values must be unique within a record")
        sample_id_set = set(sample_ids)
        referenced_ids = [
            evidence_id
            for attribute in (
                self.attributes.hat,
                self.attributes.upper_clothing,
                self.attributes.lower_clothing,
                self.attributes.handbag,
                self.attributes.backpack,
            )
            for evidence_id in attribute.evidence_ids
        ]
        if self.description is not None:
            referenced_ids.extend(self.description.evidence_ids)
        referenced_ids.extend(sample_id for item in self.vehicle_attributes.values() for sample_id in item.evidence_ids)
        if any(reference not in sample_id_set for reference in referenced_ids):
            raise ValueError("all evidence references must exist within the record")
        if any(not self.start_ms <= sample.time_ms <= self.end_ms for sample in self.evidence):
            raise ValueError("evidence time_ms must be inside the track interval")
        return self


class VideoMetadata(_DTO):
    camera_id: str
    video_id: str
    video_path: str
    width: int = Field(strict=True, gt=0)
    height: int = Field(strict=True, gt=0)
    duration_ms: int = Field(strict=True, ge=0)
    recorded_at: datetime | None

    @field_validator("camera_id", "video_id", "video_path")
    @classmethod
    def values_are_nonblank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("recorded_at", mode="before")
    @classmethod
    def recorded_at_uses_datetime_or_iso_text(cls, value):
        if value is not None and not isinstance(value, (datetime, str)):
            raise ValueError("recorded_at must be an ISO datetime string or null")
        return value

    @field_validator("recorded_at")
    @classmethod
    def datetime_must_be_offset_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("recorded_at must include a timezone offset")
        return value


class Diagnostic(_DTO):
    code: str
    record_key: RecordKey | None
    field: str | None
    message: str


def _validate_scope_ids(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    identifiers = [_validate_identifier(value) for value in values]
    if not identifiers or len(identifiers) != len(set(identifiers)):
        raise ValueError("scope ID lists must be nonempty and unique")
    return identifiers


class TimeRange(_DTO):
    start_ms: int = Field(strict=True, ge=0)
    end_ms: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def interval_is_ordered(self):
        if self.start_ms > self.end_ms:
            raise ValueError("start_ms must be less than or equal to end_ms")
        return self


class SearchScope(_DTO):
    camera_ids: list[str] | None
    video_ids: list[str] | None
    time_range: TimeRange | None

    @field_validator("camera_ids", "video_ids")
    @classmethod
    def scope_ids_are_nonempty_unique_and_nonblank(cls, values: list[str] | None):
        return _validate_scope_ids(values)

    @model_validator(mode="after")
    def at_least_one_scope_dimension_is_selected(self):
        if self.camera_ids is None and self.video_ids is None:
            raise ValueError("at least one of camera_ids or video_ids is required")
        return self


class Condition(_DTO):
    field: AttributeField
    present: bool | None = Field(strict=True)
    colors_any: list[Color] | None
    colors_all: list[Color] | None

    @field_validator("colors_any", "colors_all")
    @classmethod
    def colors_are_nonempty_and_unique(cls, values: list[Color] | None):
        if values is not None and (not values or len(values) != len(set(values))):
            raise ValueError("color filters must be null or nonempty unique lists")
        return values

    @model_validator(mode="after")
    def color_and_presence_filters_are_consistent(self):
        if self.colors_any is not None and self.colors_all is not None:
            raise ValueError("colors_any and colors_all are mutually exclusive")
        if (self.colors_any is not None or self.colors_all is not None) and self.present is not True:
            raise ValueError("color filters require present=true")
        return self


class StructuredQuery(SearchScope):
    conditions: list[Condition]
    logic: Literal["and"]
    semantic_query: str | None
    object_classes: list[ObjectClass] | None = None
    vehicle_colors: list[Color] | None = None

    @field_validator("vehicle_colors")
    @classmethod
    def vehicle_colors_are_nonempty_and_unique(cls, value):
        if value is not None and (not value or len(value) != len(set(value))):
            raise ValueError("Vehicle colors must be nonempty and unique")
        return value

    @field_validator("object_classes")
    @classmethod
    def classes_are_nonempty_and_unique(cls, value):
        if value is not None and (not value or len(value) != len(set(value))):
            raise ValueError("Object classes must be nonempty and unique")
        return value

    @field_validator("semantic_query")
    @classmethod
    def semantic_query_is_nonblank(cls, value: str | None) -> str | None:
        if value is not None:
            return _nonblank(value)
        return None

    @model_validator(mode="after")
    def each_attribute_has_at_most_one_condition(self):
        fields = [condition.field for condition in self.conditions]
        if len(fields) != len(set(fields)):
            raise ValueError("conditions must not repeat an attribute field")
        return self


class InterpretRequest(_DTO):
    text: str
    scope: SearchScope

    @field_validator("text")
    @classmethod
    def text_is_nonblank(cls, value: str) -> str:
        return _nonblank(value)


class Clarification(_DTO):
    reason: str
    question: str
    unsupported_terms: list[str]

    @field_validator("reason", "question")
    @classmethod
    def prompt_text_is_nonblank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("unsupported_terms")
    @classmethod
    def terms_are_nonblank(cls, values: list[str]) -> list[str]:
        return [_validate_identifier(value) for value in values]


class InterpretationResult(_DTO):
    status: Literal["ok", "needs_clarification", "error"]
    interpreted_query: StructuredQuery | None
    clarification: Clarification | None
    unsupported_terms: list[str]
    diagnostics: list[Diagnostic]

    @field_validator("unsupported_terms")
    @classmethod
    def terms_are_nonblank(cls, values: list[str]) -> list[str]:
        return [_validate_identifier(value) for value in values]


class SearchRequest(_DTO):
    query: StructuredQuery
    limit: int = Field(default=20, strict=True, ge=1, le=50)


class MatchedCondition(_DTO):
    condition_index: int = Field(strict=True, ge=0)
    evidence_ids: list[str]

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_nonblank(cls, values: list[str]) -> list[str]:
        return [_validate_identifier(value) for value in values]


class SampleMediaMetadata(_DTO):
    image_kind: Literal["frame", "crop", "unknown"]
    frame_width: int | None = Field(default=None, strict=True, gt=0)
    frame_height: int | None = Field(default=None, strict=True, gt=0)


class SampleMedia(_DTO):
    sample_id: str
    url: str
    metadata: SampleMediaMetadata
    available: bool = Field(strict=True)

    @field_validator("sample_id", "url")
    @classmethod
    def values_are_nonblank(cls, value: str) -> str:
        return _nonblank(value)


class SearchMatch(_DTO):
    record: SearchRecord
    matched_conditions: list[MatchedCondition]
    preview_sample_id: str
    semantic_score: float | None = Field(default=None, strict=True, ge=-1, le=1)
    sample_media: list[SampleMedia]

    @field_validator("preview_sample_id")
    @classmethod
    def preview_sample_id_is_nonblank(cls, value: str) -> str:
        return _validate_identifier(value)

    @field_validator("semantic_score")
    @classmethod
    def semantic_score_is_finite_cosine(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or not -1 <= value <= 1):
            raise ValueError("semantic_score must be a finite cosine score between -1 and 1")
        return value

    @model_validator(mode="after")
    def preview_and_matched_evidence_belong_to_record(self):
        sample_ids = {sample.sample_id for sample in self.record.evidence}
        if self.preview_sample_id not in sample_ids:
            raise ValueError("preview_sample_id must reference evidence in the record")
        if any(
            evidence_id not in sample_ids for match in self.matched_conditions for evidence_id in match.evidence_ids
        ):
            raise ValueError("matched condition evidence must reference the record")
        return self


class SearchResponse(_DTO):
    status: Literal["ok", "needs_clarification", "not_ready", "error"]
    interpreted_query: StructuredQuery | None
    matches: list[SearchMatch]
    diagnostics: list[Diagnostic]
    total: int = Field(strict=True, ge=0)
    truncated: bool = Field(strict=True)
    snapshot_id: str | None
    semantic_status: Literal["disabled", "ready", "partial", "unavailable"]
    dataset_mode: Literal["mock", "historical", "real"]
