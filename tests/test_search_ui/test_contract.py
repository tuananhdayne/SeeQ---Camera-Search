import struct
import zlib
from copy import deepcopy
from pathlib import Path

import pytest

from src.models.search import VideoMetadata
from src.services.search.contracts import review_description, validate_record


def _metadata():
    return VideoMetadata.model_validate(
        {
            "camera_id": "c1",
            "video_id": "v1",
            "video_path": "videos/v1.mp4",
            "width": 640,
            "height": 480,
            "duration_ms": 6000,
            "recorded_at": None,
        }
    )


def _record(fixture_payloads, key="c1/v1/r1/t1"):
    _, records, _ = fixture_payloads
    camera_id, video_id, run_id, track_id = key.split("/")
    return deepcopy(next(item for item in records if (item["camera_id"], item["video_id"], item["run_id"], item["track_id"]) == (camera_id, video_id, run_id, track_id)))


def _png_pixel():
    def chunk(kind, data):
        payload = kind + data
        return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


def _create_images(root: Path, record):
    for evidence in record["evidence"]:
        path = root / evidence["image_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_png_pixel())


def _codes(result):
    return {diagnostic.code for diagnostic in result.diagnostics}


def test_fixture_set_is_mock_and_contains_exact_six_records(fixture_payloads):
    videos, records, manifest = fixture_payloads
    assert len(records) == 6
    assert manifest["dataset_mode"] == "mock"
    assert {(item["camera_id"], item["video_id"]) for item in videos} == {
        ("c1", "v1"), ("c1", "v2"), ("c2", "v1")
    }
    assert [(r["run_id"], r["track_id"]) for r in records if r["camera_id"] == "c1" and r["video_id"] == "v1"] == [
        ("r1", "t1"), ("r1", "t2"), ("r2", "t1"), ("r1", "t3")
    ]
    by_key = {(r["camera_id"], r["video_id"], r["run_id"], r["track_id"]): r for r in records}

    def value(record_key, field):
        attribute = by_key[record_key]["attributes"][field]
        return attribute["present"], attribute["colors"], attribute["evidence_ids"]

    assert value(("c1", "v1", "r1", "t1"), "upper_clothing") == (True, ["white"], ["s1"])
    assert value(("c1", "v1", "r1", "t1"), "lower_clothing") == (True, ["black"], ["s1"])
    assert value(("c1", "v1", "r1", "t1"), "handbag") == (True, ["brown"], ["s2"])
    assert value(("c1", "v1", "r1", "t1"), "backpack") == (False, None, ["s1"])
    assert value(("c1", "v1", "r1", "t2"), "upper_clothing") == (True, ["white"], ["s1"])
    assert value(("c1", "v1", "r1", "t2"), "hat") == (True, None, ["s1"])
    assert value(("c1", "v2", "r1", "t1"), "upper_clothing") == (True, ["red", "blue"], ["s1"])
    assert value(("c1", "v2", "r1", "t1"), "backpack") == (True, ["blue"], ["s1"])
    assert value(("c2", "v1", "r1", "t1"), "upper_clothing") == (True, ["white"], ["s1"])
    assert value(("c2", "v1", "r1", "t1"), "backpack") == (False, None, ["s1"])
    assert value(("c1", "v1", "r2", "t1"), "upper_clothing") == (True, ["black"], ["s1"])
    assert value(("c1", "v1", "r1", "t3"), "upper_clothing") == (True, ["red"], ["s1"])


def test_foreign_or_missing_sample_ref_rejected(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    record["attributes"]["upper_clothing"]["evidence_ids"] = ["foreign"]
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is None
    assert "invalid_record" in _codes(result)


def test_duplicate_sample_id_rejected(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    record["evidence"].append(deepcopy(record["evidence"][0]))
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is None
    assert "invalid_record" in _codes(result)


def test_bbox_uses_original_dimensions(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    record["evidence"][0]["bbox_xyxy"] = [10, 20, 641, 200]
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is None
    assert "bbox_out_of_bounds" in _codes(result)


@pytest.mark.parametrize(
    "mutate,metadata_overrides,expected_code",
    [
        (lambda r: r["evidence"][0].update(time_ms=4001), {}, "invalid_record"),
        (lambda r: None, {"duration_ms": 999}, "video_duration_exceeded"),
        (lambda r: None, {"camera_id": "c2"}, "foreign_metadata"),
        (lambda r: None, {"video_id": "v2"}, "foreign_metadata"),
    ],
)
def test_sample_within_track_and_video(fixture_payloads, synthetic_data_root, mutate, metadata_overrides, expected_code):
    record = _record(fixture_payloads)
    mutate(record)
    _create_images(synthetic_data_root, record)
    metadata = _metadata().model_copy(update=metadata_overrides)

    result = validate_record(record, metadata, synthetic_data_root)

    assert result.record is None
    assert expected_code in _codes(result)


@pytest.mark.parametrize("bad_path", ["../outside.jpg", "samples/../../outside.jpg", "C:/outside.jpg", "/outside.jpg"])
def test_path_escape_rejected(fixture_payloads, synthetic_data_root, bad_path):
    record = _record(fixture_payloads)
    record["evidence"][0]["image_path"] = bad_path

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is None
    assert "path_outside_data_root" in _codes(result)
    assert all("outside.jpg" not in diagnostic.message for diagnostic in result.diagnostics)


def test_malformed_nul_path_is_rejected_without_echoing_path(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    record["evidence"][0]["image_path"] = "samples/bad\x00.png"

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is None
    assert "path_outside_data_root" in _codes(result)
    assert all("bad" not in diagnostic.message for diagnostic in result.diagnostics)


def test_symlink_escape_rejected_when_platform_supports_symlinks(fixture_payloads, synthetic_data_root):
    outside = synthetic_data_root.parent / f"{synthetic_data_root.name}-outside.png"
    outside.write_bytes(b"outside")
    record = _record(fixture_payloads)
    link = synthetic_data_root / record["evidence"][0]["image_path"]
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        outside.unlink(missing_ok=True)
        pytest.skip("symlink creation is unavailable")
    try:
        result = validate_record(record, _metadata(), synthetic_data_root)
        assert result.record is None
        assert "path_outside_data_root" in _codes(result)
    finally:
        outside.unlink(missing_ok=True)


def test_missing_media_diagnostic_not_fabricated(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is False
    assert "media_missing" in _codes(result)
    assert not (synthetic_data_root / record["evidence"][0]["image_path"]).exists()


def test_missing_video_media_diagnostic_does_not_disable_image_semantics(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is True
    assert any(d.code == "media_missing" and d.field == "video_path" for d in result.diagnostics)


def test_description_conflict_keeps_structured_record(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads, "c1/v1/r1/t3")
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is False
    assert "description_conflict" in _codes(result)


def test_unverified_description_not_indexed(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads, "c1/v1/r1/t2")
    record["description"] = {"text": "Người đang đi bộ.", "language": "vi", "evidence_ids": ["s1"]}
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is False
    assert "description_review_required" in _codes(result)


def test_unparsed_clause_after_valid_claim_prevents_semantic_indexing(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    record["description"]["text"] += " Logo vàng."
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is False
    assert "description_review_required" in _codes(result)


def test_description_attribute_claim_requires_matching_references(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    record["description"]["evidence_ids"] = ["s1"]
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is False
    assert "description_review_required" in _codes(result)


def test_supported_description_and_references_are_semantic_eligible(fixture_payloads, synthetic_data_root):
    record = _record(fixture_payloads)
    _create_images(synthetic_data_root, record)

    result = validate_record(record, _metadata(), synthetic_data_root)

    assert result.record is not None
    assert result.semantic_eligible is True
    assert review_description(result.record) == []


def test_fixture_files_are_small_json_only(fixture_payloads):
    root = Path(__file__).parents[2] / "data" / "index" / "search_ui" / "fixtures"
    assert sum(path.stat().st_size for path in root.iterdir() if path.is_file()) <= 100 * 1024
    assert {path.suffix for path in root.iterdir() if path.is_file()} == {".json", ".jsonl"}
