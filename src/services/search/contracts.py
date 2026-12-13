import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from pydantic import ValidationError

from src.models.search import Diagnostic, RecordKey, SearchRecord, VideoMetadata


@dataclass(frozen=True)
class ValidationResult:
    record: SearchRecord | None
    diagnostics: list[Diagnostic]
    semantic_eligible: bool


_ATTRIBUTE_PATTERNS = {
    "hat": r"(?:mũ|nón)",
    "upper_clothing": r"(?:áo)",
    "lower_clothing": r"(?:quần)",
    "handbag": r"(?:túi\s+xách)",
    "backpack": r"(?:ba\s+lô|ba\s+lo|balo)",
    "shoes": r"(?:giày|dép)",
}

_COLOR_ALIASES = {
    "black": ("đen", "black"),
    "white": ("trắng", "white"),
    "gray": ("xám", "ghi", "gray", "grey"),
    "red": ("đỏ", "red"),
    "orange": ("cam", "orange"),
    "yellow": ("vàng", "yellow"),
    "green": ("xanh lá", "xanh la", "green"),
    "blue": ("xanh dương", "xanh duong", "xanh lam", "blue"),
    "purple": ("tím", "tim", "purple"),
    "pink": ("hồng", "hong", "pink"),
    "brown": ("nâu", "nau", "brown"),
    "beige": ("be", "beige"),
}


def _diagnostic(code: str, message: str, record: SearchRecord | None = None, field: str | None = None) -> Diagnostic:
    key = None
    if record is not None:
        key = RecordKey(
            camera_id=record.camera_id,
            video_id=record.video_id,
            run_id=record.run_id,
            track_id=record.track_id,
        )
    return Diagnostic(code=code, record_key=key, field=field, message=message)


def _path_is_contained(value: str, data_root: Path) -> tuple[bool, Path]:
    if "\x00" in value:
        return False, data_root
    windows_path = PureWindowsPath(value)
    relative_parts = (*Path(value).parts, *windows_path.parts)
    if Path(value).is_absolute() or windows_path.is_absolute() or windows_path.drive:
        return False, data_root
    if ".." in relative_parts:
        return False, data_root
    try:
        root = data_root.resolve()
        resolved = (root / Path(value)).resolve()
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return False, data_root
    return True, resolved


def _safe_is_file(path: Path) -> bool | None:
    try:
        return path.is_file()
    except (OSError, RuntimeError, ValueError):
        return None


def _compile_clause_patterns():
    attributes = "|".join(f"(?P<{field}>{pattern})" for field, pattern in _ATTRIBUTE_PATTERNS.items())
    colors = "|".join(
        f"(?P<color_{color}>{'|'.join(re.escape(alias) for alias in aliases)})"
        for color, aliases in _COLOR_ALIASES.items()
    )
    return (
        re.compile(rf"^(?:người\s+)?(?:(?:mặc|đi|đeo|mang)\s+)?(?P<attribute>{attributes})\s+(?:màu\s+)?(?P<color>{colors})$"),
        re.compile(rf"^(?:người\s+)?không\s+(?:mặc|đeo|mang|đi|có)\s+(?P<attribute>{attributes})$"),
    )


_COLOR_CLAUSE, _ABSENT_CLAUSE = _compile_clause_patterns()


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _split_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for sentence in re.split(r"[.;!?]+", text):
        for clause in re.split(r"\s+và\s+", sentence, flags=re.IGNORECASE):
            if clause.strip():
                clauses.append(_normalize(clause))
    return clauses


def review_description(record: SearchRecord) -> list[Diagnostic]:
    description = record.description
    if description is None:
        return []

    diagnostics: list[Diagnostic] = []
    described_ids = set(description.evidence_ids)
    claims = 0
    for clause in _split_clauses(description.text):
        color_match = _COLOR_CLAUSE.fullmatch(clause)
        absent_match = _ABSENT_CLAUSE.fullmatch(clause)
        if color_match:
            attribute_name = next(name for name in _ATTRIBUTE_PATTERNS if color_match.group(name) is not None)
            color_name = next(name.removeprefix("color_") for name in color_match.groupdict() if name.startswith("color_") and color_match.group(name) is not None)
            attribute = getattr(record.attributes, attribute_name)
            claims += 1
            if attribute.present is not True or attribute.colors is None:
                diagnostics.append(_diagnostic("description_review_required", "Description claim cannot be verified from structured attributes.", record, attribute_name))
            elif color_name not in attribute.colors:
                diagnostics.append(_diagnostic("description_conflict", "Description color conflicts with structured attributes.", record, attribute_name))
            elif not (described_ids & set(attribute.evidence_ids)):
                diagnostics.append(_diagnostic("description_review_required", "Description references do not support this attribute claim.", record, attribute_name))
        elif absent_match:
            attribute_name = next(name for name in _ATTRIBUTE_PATTERNS if absent_match.group(name) is not None)
            attribute = getattr(record.attributes, attribute_name)
            claims += 1
            if attribute.present is not False:
                diagnostics.append(_diagnostic("description_conflict" if attribute.present is True else "description_review_required", "Description presence claim conflicts with or is not verified by structured attributes.", record, attribute_name))
            elif not (described_ids & set(attribute.evidence_ids)):
                diagnostics.append(_diagnostic("description_review_required", "Description references do not support this attribute claim.", record, attribute_name))
        else:
            diagnostics.append(_diagnostic("description_review_required", "Description contains a clause outside the deterministic review vocabulary.", record, "description"))

    if claims == 0 and not diagnostics:
        diagnostics.append(_diagnostic("description_review_required", "Description could not be deterministically reviewed.", record, "description"))
    return diagnostics


def validate_record(raw: dict, metadata: VideoMetadata, data_root: Path) -> ValidationResult:
    diagnostics: list[Diagnostic] = []
    try:
        record = SearchRecord.model_validate(raw)
    except (ValidationError, TypeError, ValueError):
        return ValidationResult(
            record=None,
            diagnostics=[_diagnostic("invalid_record", "Record does not satisfy the v1 schema and evidence-reference rules.")],
            semantic_eligible=False,
        )

    if record.camera_id != metadata.camera_id or record.video_id != metadata.video_id:
        diagnostics.append(_diagnostic("foreign_metadata", "Record camera/video identifiers do not match supplied metadata.", record))
        return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)

    if record.end_ms > metadata.duration_ms or any(sample.time_ms > metadata.duration_ms for sample in record.evidence):
        diagnostics.append(_diagnostic("video_duration_exceeded", "Record interval or evidence exceeds video duration.", record))
        return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)

    for sample in record.evidence:
        x1, y1, x2, y2 = sample.bbox_xyxy
        if x1 < 0 or y1 < 0 or x2 > metadata.width or y2 > metadata.height:
            diagnostics.append(_diagnostic("bbox_out_of_bounds", "Evidence bounding box exceeds original video dimensions.", record, "evidence.bbox_xyxy"))
            return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)

    video_contained, video_path = _path_is_contained(metadata.video_path, data_root)
    if not video_contained:
        diagnostics.append(_diagnostic("path_outside_data_root", "Video path resolves outside the data root.", record, "video_path"))
        return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)
    video_exists = _safe_is_file(video_path)
    if video_exists is None:
        diagnostics.append(_diagnostic("path_outside_data_root", "Video path could not be safely resolved.", record, "video_path"))
        return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)
    if not video_exists:
        diagnostics.append(_diagnostic("media_missing", "Referenced video file is unavailable.", record, "video_path"))

    missing_media = False
    for sample in record.evidence:
        contained, resolved = _path_is_contained(sample.image_path, data_root)
        if not contained:
            diagnostics.append(_diagnostic("path_outside_data_root", "Evidence image path resolves outside the data root.", record, "evidence.image_path"))
            return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)
        image_exists = _safe_is_file(resolved)
        if image_exists is None:
            diagnostics.append(_diagnostic("path_outside_data_root", "Evidence image path could not be safely resolved.", record, "evidence.image_path"))
            return ValidationResult(record=None, diagnostics=diagnostics, semantic_eligible=False)
        if not image_exists:
            missing_media = True
            diagnostics.append(_diagnostic("media_missing", "Referenced evidence image is unavailable.", record, "evidence.image_path"))

    review_diagnostics = review_description(record)
    diagnostics.extend(review_diagnostics)
    semantic_eligible = bool(record.description is not None and not missing_media and not review_diagnostics)
    return ValidationResult(record=record, diagnostics=diagnostics, semantic_eligible=semantic_eligible)
