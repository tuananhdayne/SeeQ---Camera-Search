"""Deterministic structured filtering with per-condition evidence provenance."""

from dataclasses import dataclass

from src.models.search import MatchedCondition, RecordKey, SearchRecord, StructuredQuery
from src.services.search.json_repository import DatasetSnapshot


@dataclass(frozen=True)
class StructuredMatch:
    record: SearchRecord
    matched_conditions: list[MatchedCondition]
    preview_sample_id: str


def _record_key_order(key: RecordKey) -> tuple[str, str, str, str]:
    return key.camera_id, key.video_id, key.run_id, key.track_id


def _valid_scoped_videos(snapshot: DatasetSnapshot, query: StructuredQuery) -> set[tuple[str, str]]:
    known_videos = set(snapshot.videos)
    selected_cameras = set(query.camera_ids) if query.camera_ids is not None else None
    selected_videos = set(query.video_ids) if query.video_ids is not None else None

    known_cameras = {camera_id for camera_id, _ in known_videos}
    known_video_ids = {video_id for _, video_id in known_videos}
    if selected_cameras is not None and not selected_cameras.issubset(known_cameras):
        raise ValueError("invalid_scope")
    if selected_videos is not None and not selected_videos.issubset(known_video_ids):
        raise ValueError("invalid_scope")

    scoped_videos = {
        video_key
        for video_key in known_videos
        if (selected_cameras is None or video_key[0] in selected_cameras)
        and (selected_videos is None or video_key[1] in selected_videos)
    }
    if not scoped_videos:
        raise ValueError("invalid_scope")
    return scoped_videos


def _attribute_matches(record: SearchRecord, condition) -> bool:
    if condition.present is None:
        return condition.colors_any is None and condition.colors_all is None

    value = getattr(record.attributes, condition.field)
    if value.present is not condition.present:
        return False
    if condition.colors_any is None and condition.colors_all is None:
        return True

    colors = set(value.colors or ())
    if condition.colors_any is not None:
        return bool(colors.intersection(condition.colors_any))
    return set(condition.colors_all).issubset(colors)


def _in_range(time_ms: int, query: StructuredQuery) -> bool:
    time_range = query.time_range
    return time_range is None or time_range.start_ms <= time_ms <= time_range.end_ms


def _track_overlaps(record: SearchRecord, query: StructuredQuery) -> bool:
    time_range = query.time_range
    if time_range is None:
        return True
    if record.presence_intervals is not None:
        return any(start <= time_range.end_ms and time_range.start_ms <= end for start, end in record.presence_intervals)
    return record.start_ms <= time_range.end_ms and time_range.start_ms <= record.end_ms


def filter_records(snapshot: DatasetSnapshot, query: StructuredQuery) -> list[StructuredMatch]:
    """Apply scope, active-run, interval, attribute, and evidence filters in order.

    Every non-null condition is independently supported by one or more referenced
    samples in the requested inclusive time range. Different conditions may use
    different samples from the same record.
    """
    scoped_videos = _valid_scoped_videos(snapshot, query)
    matches: list[StructuredMatch] = []

    for key in sorted(snapshot.records, key=_record_key_order):
        record = snapshot.records[key]
        if query.object_classes is not None and record.object_class not in query.object_classes:
            continue
        video_key = (key.camera_id, key.video_id)
        if video_key not in scoped_videos:
            continue
        if snapshot.active_runs.get(video_key) != key.run_id:
            continue
        if not _track_overlaps(record, query):
            continue

        evidence_by_id = {item.sample_id: item for item in record.evidence}
        in_range_sample_ids = {
            sample_id for sample_id, evidence in evidence_by_id.items() if _in_range(evidence.time_ms, query)
        }
        if not in_range_sample_ids and record.presence_intervals is None:
            continue
        allowed_ids = set(evidence_by_id) if record.presence_intervals is not None else in_range_sample_ids

        matched_conditions: list[MatchedCondition] = []
        supporting_sample_ids: set[str] = set()
        if query.vehicle_colors is not None:
            color = record.vehicle_attributes.get("color")
            if (
                color is None
                or not isinstance(color.value, list)
                or not set(color.value).intersection(query.vehicle_colors)
            ):
                continue
            supporting_sample_ids.update(set(color.evidence_ids).intersection(allowed_ids))
            if not supporting_sample_ids:
                continue
        passed = True
        for condition_index, condition in enumerate(query.conditions):
            # A null condition intentionally contributes no predicate or provenance.
            if condition.present is None:
                continue
            if not _attribute_matches(record, condition):
                passed = False
                break

            attribute = getattr(record.attributes, condition.field)
            # Uploaded records use track-level VLM attributes. Their observed
            # presence intervals prove time; keyframes prove appearance.
            condition_evidence_ids = [
                sample_id for sample_id in attribute.evidence_ids if sample_id in allowed_ids
            ]
            if not condition_evidence_ids:
                passed = False
                break
            matched_conditions.append(
                MatchedCondition(condition_index=condition_index, evidence_ids=condition_evidence_ids)
            )
            supporting_sample_ids.update(condition_evidence_ids)

        if not passed:
            continue

        # Prefer a sample proving the condition in range; uploaded tracks may
        # only have representative samples outside the requested time window.
        preview_candidates = (
            supporting_sample_ids & in_range_sample_ids
            or in_range_sample_ids
            or supporting_sample_ids
            or set(evidence_by_id)
        )
        if not preview_candidates:
            continue
        def preview_distance(sample_id: str) -> tuple[int, int, str]:
            moment = evidence_by_id[sample_id].time_ms
            time_range = query.time_range
            distance = 0 if time_range is None else max(time_range.start_ms - moment, moment - time_range.end_ms, 0)
            return distance, moment, sample_id
        preview_sample_id = min(
            preview_candidates,
            key=preview_distance,
        )
        matches.append(
            StructuredMatch(
                record=record,
                matched_conditions=matched_conditions,
                preview_sample_id=preview_sample_id,
            )
        )

    return matches
