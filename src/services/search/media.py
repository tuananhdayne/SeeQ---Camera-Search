"""Contained media lookup using full record keys."""

from pathlib import Path

from src.models.search import RecordKey
from src.services.search.contracts import _path_is_contained, _safe_is_file
from src.services.search.json_repository import DatasetSnapshot


class UnknownMediaReference(LookupError):  # noqa: N818
    """The requested camera/video/record/sample is not in the snapshot."""


class UnavailableMedia(OSError):  # noqa: N818
    """A known media reference is missing or resolves outside the data root."""


def _contained_path(relative_path: str, data_root: Path) -> Path:
    contained, candidate = _path_is_contained(relative_path, Path(data_root))
    if not contained or _safe_is_file(candidate) is not True:
        raise UnavailableMedia
    return candidate


def resolve_sample_media(
    key: RecordKey, sample_id: str, snapshot: DatasetSnapshot, data_root: Path
) -> Path:
    record = snapshot.records.get(key)
    if record is None or not any(item.sample_id == sample_id for item in record.evidence):
        raise UnknownMediaReference
    evidence = next(item for item in record.evidence if item.sample_id == sample_id)
    return _contained_path(evidence.image_path, data_root)


def resolve_video_media(
    camera_id: str, video_id: str, snapshot: DatasetSnapshot, data_root: Path
) -> Path:
    metadata = snapshot.videos.get((camera_id, video_id))
    if metadata is None:
        raise UnknownMediaReference
    return _contained_path(metadata.video_path, data_root)
