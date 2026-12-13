"""Persistent camera workspace DTOs."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from src.models.search import Color, Condition, TimeRange
from src.models.vehicle import ObjectClass


class _WorkspaceDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


def _clean_text(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("must not be blank")
    return cleaned


def _clean_recorded_time(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", cleaned):
        return f"{cleaned}:00"
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d", cleaned):
        return cleaned
    raise ValueError("recorded_start_time must use 24-hour HH:MM:SS format")


class WorkspaceAsset(_WorkspaceDTO):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    asset_id: str
    title: str
    original_path: str
    playback_path: str
    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)
    duration_ms: StrictInt = Field(ge=0)
    source_camera_id: str | None
    source_video_id: str | None
    processing_status: Literal["indexed_mock", "partial", "pending", "processing", "failed"]
    processing_error: str | None = None
    privacy_status: Literal["pending", "processing", "ready", "failed"] | None = None
    privacy_error: str | None = None
    index_backend: Literal["qdrant"] | None = None
    progress_step: Literal["upload", "storage", "tracking", "vlm_attributes", "indexing", "ready", "failed"] | None = None
    progress_pct: StrictInt | None = None
    progress_message: str | None = None
    progress_stages: list[dict] | None = None

    @field_validator("asset_id", "title", "original_path", "playback_path")
    @classmethod
    def nonblank_values(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("source_camera_id", "source_video_id")
    @classmethod
    def optional_ids_are_nonblank(cls, value: str | None) -> str | None:
        return _clean_text(value) if value is not None else None

    @model_validator(mode="after")
    def source_ids_are_paired(self):
        if (self.source_camera_id is None) != (self.source_video_id is None):
            raise ValueError("source camera and video IDs must be supplied together")
        return self


class WorkspaceCamera(_WorkspaceDTO):
    camera_id: str
    name: str
    asset_ids: list[str]
    recorded_start_time: str = "00:00:00"
    playback_asset_id: str | None = None
    playback_seconds: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    playback_updated_at: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("camera_id", "name")
    @classmethod
    def nonblank_values(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("asset_ids")
    @classmethod
    def playlist_ids_are_unique_and_nonblank(cls, values: list[str]) -> list[str]:
        ids = [_clean_text(value) for value in values]
        if len(ids) != len(set(ids)):
            raise ValueError("playlist asset IDs must be unique")
        return ids

    @field_validator("recorded_start_time")
    @classmethod
    def recorded_time_is_valid(cls, value: str) -> str:
        return _clean_recorded_time(value) or "00:00:00"

    @field_validator("playback_asset_id")
    @classmethod
    def optional_playback_asset_id_is_nonblank(cls, value: str | None) -> str | None:
        return _clean_text(value) if value is not None else None

    @field_validator("playback_seconds", mode="before")
    @classmethod
    def playback_seconds_are_floats(cls, value):
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value


class WorkspaceLibrary(_WorkspaceDTO):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    schema_version: Literal["1.0"]
    version: StrictInt = Field(ge=0)
    cameras: list[WorkspaceCamera]
    assets: list[WorkspaceAsset]

    @model_validator(mode="after")
    def unique_catalog_ids_and_valid_playlists(self):
        camera_ids = [camera.camera_id for camera in self.cameras]
        asset_ids = [asset.asset_id for asset in self.assets]
        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("workspace camera IDs must be unique")
        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError("workspace asset IDs must be unique")
        known_assets = set(asset_ids)
        if any(asset_id not in known_assets for camera in self.cameras for asset_id in camera.asset_ids):
            raise ValueError("playlists may reference only known assets")
        if any(
            camera.playback_asset_id is not None
            and camera.playback_asset_id not in camera.asset_ids
            for camera in self.cameras
        ):
            raise ValueError("camera playback state must reference an assigned playlist asset")
        return self


class CameraCreateRequest(_WorkspaceDTO):
    name: str
    expected_version: StrictInt = Field(ge=0)
    asset_ids: list[str] = Field(default_factory=list)
    recorded_start_time: str = "00:00:00"

    @field_validator("name")
    @classmethod
    def name_is_nonblank(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("asset_ids")
    @classmethod
    def playlist_ids_are_unique_and_nonblank(cls, values: list[str]) -> list[str]:
        ids = [_clean_text(value) for value in values]
        if len(ids) != len(set(ids)):
            raise ValueError("playlist asset IDs must be unique")
        return ids

    @field_validator("recorded_start_time")
    @classmethod
    def recorded_time_is_valid(cls, value: str) -> str:
        return _clean_recorded_time(value) or "00:00:00"


class CameraRenameRequest(_WorkspaceDTO):
    name: str
    expected_version: StrictInt = Field(ge=0)
    recorded_start_time: str | None = None

    @field_validator("name")
    @classmethod
    def name_is_nonblank(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("recorded_start_time")
    @classmethod
    def optional_recorded_time_is_valid(cls, value: str | None) -> str | None:
        return _clean_recorded_time(value)


class PlaylistUpdateRequest(_WorkspaceDTO):
    asset_ids: list[str]
    expected_version: StrictInt = Field(ge=0)

    @field_validator("asset_ids")
    @classmethod
    def asset_ids_are_unique(cls, values: list[str]) -> list[str]:
        ids = [_clean_text(value) for value in values]
        if len(ids) != len(set(ids)):
            raise ValueError("playlist asset IDs must be unique")
        return ids


class CameraPlaybackRequest(_WorkspaceDTO):
    asset_id: str
    seconds: float = Field(ge=0, allow_inf_nan=False)

    @field_validator("asset_id")
    @classmethod
    def asset_id_is_nonblank(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("seconds", mode="before")
    @classmethod
    def seconds_are_floats(cls, value):
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value


class WorkspaceScope(_WorkspaceDTO):
    camera_ids: list[str] | None
    video_ids: None
    time_range: TimeRange | None

    @field_validator("camera_ids")
    @classmethod
    def camera_scope_is_null_or_unique_nonblank(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        cleaned = [_clean_text(value) for value in values]
        if not cleaned or len(cleaned) != len(set(cleaned)):
            raise ValueError("camera_ids must be null or a nonempty unique list")
        return cleaned


class WorkspaceStructuredQuery(_WorkspaceDTO):
    camera_ids: list[str] | None
    video_ids: None
    time_range: TimeRange | None
    conditions: list[Condition]
    logic: Literal["and"]
    semantic_query: str | None
    object_classes: list[ObjectClass] | None = None
    vehicle_colors: list[Color] | None = None

    @field_validator("camera_ids")
    @classmethod
    def camera_scope_is_null_or_unique_nonblank(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        cleaned = [_clean_text(value) for value in values]
        if not cleaned or len(cleaned) != len(set(cleaned)):
            raise ValueError("camera_ids must be null or a nonempty unique list")
        return cleaned

    @field_validator("semantic_query")
    @classmethod
    def semantic_query_is_nonblank(cls, value: str | None) -> str | None:
        return _clean_text(value) if value is not None else None

    @model_validator(mode="after")
    def attribute_fields_are_unique(self):
        fields = [condition.field for condition in self.conditions]
        if len(fields) != len(set(fields)):
            raise ValueError("conditions must not repeat an attribute field")
        return self


class WorkspaceQueryRequest(_WorkspaceDTO):
    text: str = Field(max_length=1000)
    scope: WorkspaceScope
    limit: StrictInt = Field(default=20, ge=1, le=50)
    workspace_version: StrictInt = Field(ge=0)


class WorkspaceSearchRequest(_WorkspaceDTO):
    query: WorkspaceStructuredQuery
    limit: StrictInt = Field(default=20, ge=1, le=50)
    workspace_version: StrictInt = Field(ge=0)
