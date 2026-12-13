"""Check the VLM handoff without depending on saved demo videos or results."""

import json

import pytest
from PIL import Image

from src.attributes.review_demo import review_records
from src.attributes.vlm_demo import (
    FIELDS,
    aggregate_observations,
    analyze_track,
    extract_colors_from_phrase,
    extract_part_phrase,
    normalize_composite_observations,
    normalize_single_image,
    parse_color_tokens,
    parse_observations,
    prepare_track,
    read_jsonl,
    validate_observations,
)


@pytest.fixture
def tracking_evidence(tmp_path):
    root = tmp_path / "tracking"
    track = {"track_id": "test_track", "camera_id": "test_camera", "video_id": "test_video",
             "start_time": 0, "end_time": 4}
    frames = []
    for rank, timestamp in enumerate((1.418, 2.0, 3.0), 1):
        relative = f"frames/test_track/frame_{rank:06d}.jpg"
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (55, 150), (30, 70, 100)).save(destination)
        frames.append({"track_id": track["track_id"], "rank": rank, "timestamp": timestamp,
                       "bbox": [761, 427, 816, 577], "frame_path": relative})
    metadata = root / "metadata"
    metadata.mkdir()
    (metadata / "tracks.jsonl").write_text(json.dumps(track) + "\n", encoding="utf-8")
    (metadata / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in frames), encoding="utf-8")
    return root


def test_evidence_comes_from_tracking_metadata(tracking_evidence):
    tracks = read_jsonl(tracking_evidence / "metadata/tracks.jsonl")
    frames = read_jsonl(tracking_evidence / "metadata/frames.jsonl")
    envelope, paths = prepare_track(tracking_evidence, tracks[0], frames, "run_001")
    assert envelope["camera_id"] == "test_camera"
    assert envelope["video_id"] == "test_video"
    assert envelope["start_ms"] == 0
    assert envelope["evidence"][0]["time_ms"] == 1418
    assert envelope["evidence"][0]["bbox_xyxy"] == [761, 427, 816, 577]
    assert len(paths) == 3
    assert all(path.is_file() for path in paths)


def test_unknown_attribute_cannot_claim_a_color_or_evidence():
    unknown = {"present": None, "colors": None, "evidence_ids": []}
    observations = {
        "attributes": {name: unknown.copy() for name in FIELDS},
        "description": {"text": "Một người xuất hiện trong ảnh.", "language": "vi", "evidence_ids": ["sample_001"]},
    }
    validate_observations(observations, {"sample_001"})
    observations["attributes"]["handbag"] = {"present": None, "colors": ["brown"], "evidence_ids": ["sample_001"]}
    with pytest.raises(ValueError):
        validate_observations(observations, {"sample_001"})


def test_rejects_fabricated_sample_id():
    observations = {
        "attributes": {name: {"present": None, "colors": None, "evidence_ids": []} for name in FIELDS},
        "description": {"text": "Một người xuất hiện trong ảnh.", "language": "vi", "evidence_ids": ["sample_999"]},
    }
    with pytest.raises(ValueError):
        validate_observations(observations, {"sample_001"})


def test_aggregates_only_supported_visual_claims():
    names = FIELDS
    def empty():
        return {name: {"present": None, "colors": None, "evidence_ids": []} for name in names}
    first = {"attributes": empty(), "description": {"text": "Người mặc áo xanh.", "language": "vi", "evidence_ids": ["sample_001"]}}
    first["attributes"]["upper_clothing"] = {"present": True, "colors": ["blue"], "evidence_ids": ["sample_001"]}
    second = {"attributes": empty(), "description": {"text": "Một người.", "language": "vi", "evidence_ids": ["sample_002"]}}
    second["attributes"]["handbag"] = {"present": False, "colors": None, "evidence_ids": ["sample_002"]}
    samples = [{"sample_id": "sample_001"}, {"sample_id": "sample_002"}]
    merged = aggregate_observations([first, second], samples)
    assert merged["attributes"]["upper_clothing"]["colors"] == ["blue"]
    assert merged["attributes"]["handbag"]["present"] is False
    assert merged["attributes"]["backpack"]["present"] is None
    assert merged["description"]["evidence_ids"] == ["sample_001"]
    validate_observations(merged, {"sample_001", "sample_002"})


def test_parses_predict_response_wrapper():
    body = {"response": '```json\n{"attributes": {}, "description": {}}\n```'}
    assert parse_observations(body) == {"attributes": {}, "description": {}}
    server_wrapper = {
        "device_used": "cuda",
        "gpu_name": "Tesla T4",
        "received_message": "",
        "reply": "Xử lý thành công trên GPU: ```json\n{\"attributes\": {}, \"description\": {}}\n```",
    }
    assert parse_observations(server_wrapper) == {"attributes": {}, "description": {}}


def test_simple_model_labels_map_to_schema_without_claiming_unknown_hat():
    raw = {"hat": "unclear", "upper_color": "blue", "lower_color": "gray", "handbag": "no", "backpack": "no"}
    observed = normalize_single_image(raw, "sample_001")
    validate_observations(observed, {"sample_001"})
    assert observed["attributes"]["hat"] == {"present": None, "colors": None, "evidence_ids": []}
    assert observed["attributes"]["upper_clothing"]["colors"] == ["blue"]
    assert observed["attributes"]["handbag"]["present"] is False


def test_conflicting_shirt_colors_use_majority_and_matching_evidence():
    samples = [{"sample_id": f"sample_{n:03d}"} for n in (1, 2, 3)]
    labels = ["gray", "blue", "blue"]
    observations = [normalize_single_image({"hat": "unclear", "upper_color": color,
                                             "lower_color": "unclear", "handbag": "unclear",
                                             "backpack": "unclear"}, sample["sample_id"])
                    for color, sample in zip(labels, samples, strict=True)]
    merged = aggregate_observations(observations, samples)
    assert merged["attributes"]["upper_clothing"]["colors"] == ["blue"]
    assert merged["attributes"]["upper_clothing"]["evidence_ids"] == ["sample_002", "sample_003"]
    assert merged["description"]["text"] == "Người mặc áo màu xanh."


def test_review_excludes_wrong_identity_crop_and_uses_verified_color(tracking_evidence):
    raw = [{"track_id": "test_track", "per_sample": [
        {"sample_id": f"sample_{rank:03d}", "vlm_raw": {"upper_color": "blue", "lower_color": "gray"}}
        for rank in (1, 2, 3)
    ]}]
    decisions = {"test_track": {
        "exclude_samples": {"sample_001": "Occluded crop", "sample_003": "Wrong identity"},
        "override_labels": {"sample_002": {"lower_color": "black"}},
    }}
    reviewed = review_records(tracking_evidence, raw, decisions, "test_run_001")[0]
    assert [item["sample_id"] for item in reviewed["evidence"]] == ["sample_002"]
    assert reviewed["attributes"]["lower_clothing"]["colors"] == ["black"]


def test_module_accepts_supplied_track_images_and_returns_one_json(monkeypatch, tracking_evidence):
    track = read_jsonl(tracking_evidence / "metadata/tracks.jsonl")[0]
    frames = read_jsonl(tracking_evidence / "metadata/frames.jsonl")
    envelope, paths = prepare_track(tracking_evidence, track, frames, "run_001")
    calls = []

    def fake_predict(url, api_key, sample, path):
        calls.append((url, sample["sample_id"], path))
        raw = {"hat": "unclear", "upper_color": "blue", "lower_color": "gray",
               "handbag": "no", "backpack": "yes"}
        return normalize_single_image(raw, sample["sample_id"]), raw

    monkeypatch.setattr("src.attributes.vlm_demo.request_predict_observations", fake_predict)
    result = analyze_track(envelope, paths, url="https://example.test", api_type="predict")
    assert len(calls) == len(paths)
    assert all(call[0] == "https://example.test/predict" for call in calls)
    assert result["track_id"] == track["track_id"]
    assert result["attributes"]["upper_clothing"]["colors"] == ["blue"]
    assert len(result["evidence"]) == len(paths)


def test_dark_color_maps_to_dark_not_black():
    raw_dark = {
        "hat": "no",
        "upper_color": "unclear",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "unclear",
        "description": "Người đàn ông mặc áo khoác tối màu, quần dài tối màu, đi giày tối màu.",
    }
    obs_dark = normalize_composite_observations(raw_dark, ["sample_001"])
    assert obs_dark["attributes"]["upper_clothing"]["colors"] == ["dark"]
    assert obs_dark["attributes"]["lower_clothing"]["colors"] == ["dark"]
    assert obs_dark["attributes"]["shoes"]["colors"] == ["dark"]

    raw_black = {
        "hat": "no",
        "upper_color": "unclear",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "unclear",
        "description": "Người đàn ông mặc áo đen, quần đen, đi giày đen.",
    }
    obs_black = normalize_composite_observations(raw_black, ["sample_001"])
    assert obs_black["attributes"]["upper_clothing"]["colors"] == ["black"]
    assert obs_black["attributes"]["lower_clothing"]["colors"] == ["black"]
    assert obs_black["attributes"]["shoes"]["colors"] == ["black"]


def test_composite_observations_with_shoes_and_canonical_dark():
    raw = {
        "hat": "no",
        "upper_color": "dark",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "white",
        "description": "Người mặc áo tối màu, quần xanh, đi giày trắng.",
    }
    obs = normalize_composite_observations(raw, ["sample_001"])
    assert obs["attributes"]["upper_clothing"]["colors"] == ["dark"]
    assert obs["attributes"]["lower_clothing"]["colors"] == ["blue"]
    assert obs["attributes"]["shoes"]["present"] is True
    assert obs["attributes"]["shoes"]["colors"] == ["white"]


def test_composite_observations_multi_color_clothing():
    # Test 1: VLM returns hyphenated two colors directly
    raw_direct = {
        "hat": "no",
        "upper_color": "black-white",
        "lower_color": "dark",
        "handbag": "no",
        "backpack": "red-black",
        "shoes": "white-black",
        "description": "Người đàn ông mặc áo len sọc đen trắng, quần dài tối màu, đeo balo đỏ đen, đi giày trắng đen.",
    }
    obs_direct = normalize_composite_observations(raw_direct, ["sample_001"])
    assert obs_direct["attributes"]["upper_clothing"]["colors"] == ["black", "white"]
    assert obs_direct["attributes"]["backpack"]["colors"] == ["red", "black"]
    assert obs_direct["attributes"]["shoes"]["colors"] == ["white", "black"]

    # Test 2: VLM returned generic 'dark' but description explicitly specifies two colors (sọc đen trắng)
    raw_desc = {
        "hat": "no",
        "upper_color": "dark",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "unclear",
        "description": "Người đàn ông mặc áo len sọc đen trắng, quần dài họa tiết quân sự, đi giày trắng.",
    }
    obs_desc = normalize_composite_observations(raw_desc, ["sample_001"])
    assert obs_desc["attributes"]["upper_clothing"]["colors"] == ["black", "white"]
    assert obs_desc["attributes"]["shoes"]["colors"] == ["white"]


def test_parse_color_tokens():
    assert parse_color_tokens("navy") == ["blue"]
    assert parse_color_tokens("dark blue") == ["blue"]
    assert parse_color_tokens("black-white") == ["black", "white"]
    assert parse_color_tokens("red và black") == ["red", "black"]
    assert parse_color_tokens("xanh lá") == ["green"]
    assert parse_color_tokens("xanh navy") == ["blue"]
    assert parse_color_tokens("da bò") == ["brown"]
    assert parse_color_tokens("sáng màu") is None


def test_extract_part_phrase_boundaries():
    desc = "Người mặc áo sọc đen trắng và quần xanh, đeo balo đỏ"
    assert extract_part_phrase(desc, "upper") == "áo sọc đen trắng"
    assert extract_part_phrase(desc, "lower") == "quần xanh"
    assert extract_part_phrase(desc, "backpack") == "đeo balo đỏ"

    desc2 = "Áo đỏ và quần xanh"
    assert extract_part_phrase(desc2, "upper") == "áo đỏ"
    assert extract_part_phrase(desc2, "lower") == "quần xanh"

    desc3 = "Áo trắng đeo balo đỏ"
    assert extract_part_phrase(desc3, "upper") == "áo trắng"
    assert extract_part_phrase(desc3, "backpack") == "đeo balo đỏ"

    desc4 = "Áo xanh đen và quần trắng"
    assert extract_part_phrase(desc4, "upper") == "áo xanh đen"
    assert extract_part_phrase(desc4, "lower") == "quần trắng"


def test_extract_colors_green_does_not_bleed_into_blue():
    # 'xanh lá' must ONLY extract 'green', NEVER 'blue'
    assert extract_colors_from_phrase("áo xanh lá") == ["green"]
    assert extract_colors_from_phrase("áo xanh lá cây") == ["green"]
    assert extract_colors_from_phrase("áo xanh navy") == ["blue"]
    assert extract_colors_from_phrase("áo xanh") == ["blue"]
    assert extract_colors_from_phrase("áo tối màu") == ["dark"]
    # 'sáng màu' must NOT extract 'white'
    assert extract_colors_from_phrase("quần sáng màu") == []


def test_composite_observations_part_boundary_isolation():
    # Case: "Áo đỏ và quần xanh" -> Upper MUST be ["red"], Lower MUST be ["blue"]. Upper must NOT have ["blue"]!
    raw = {
        "hat": "no",
        "upper_color": "unclear",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người mặc áo đỏ và quần xanh.",
    }
    obs = normalize_composite_observations(raw, ["sample_001"])
    assert obs["attributes"]["upper_clothing"]["colors"] == ["red"]
    assert obs["attributes"]["lower_clothing"]["colors"] == ["blue"]

    # Case: "Áo sọc đen trắng, quần xanh"
    raw2 = {
        "hat": "no",
        "upper_color": "unclear",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người mặc áo sọc đen trắng, quần xanh.",
    }
    obs2 = normalize_composite_observations(raw2, ["sample_001"])
    assert obs2["attributes"]["upper_clothing"]["colors"] == ["black", "white"]
    assert obs2["attributes"]["lower_clothing"]["colors"] == ["blue"]

    # Case: "Áo xanh đen và quần trắng"
    raw3 = {
        "hat": "no",
        "upper_color": "unclear",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Áo xanh đen và quần trắng.",
    }
    obs3 = normalize_composite_observations(raw3, ["sample_001"])
    assert obs3["attributes"]["upper_clothing"]["colors"] == ["blue", "black"]
    assert obs3["attributes"]["lower_clothing"]["colors"] == ["white"]

    # Case: "Áo trắng đeo balo đỏ"
    raw4 = {
        "hat": "no",
        "upper_color": "unclear",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "unclear",
        "shoes": "no",
        "description": "Người mặc áo trắng đeo balo đỏ.",
    }
    obs4 = normalize_composite_observations(raw4, ["sample_001"])
    assert obs4["attributes"]["upper_clothing"]["colors"] == ["white"]
    assert obs4["attributes"]["backpack"]["colors"] == ["red"]


def test_conflict_and_supplement_logic():
    # 1. Metadata ["black"], description "áo sọc đen trắng" -> supplement to ["black", "white"]
    raw1 = {
        "hat": "no",
        "upper_color": "black",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người mặc áo sọc đen trắng và quần xanh.",
    }
    obs1 = normalize_composite_observations(raw1, ["sample_001"])
    assert obs1["attributes"]["upper_clothing"]["colors"] == ["black", "white"]
    assert obs1["attributes"]["lower_clothing"]["colors"] == ["blue"]

    # 2. Metadata ["red"], description "áo đỏ và quần xanh" -> preserves ["red"]
    raw2 = {
        "hat": "no",
        "upper_color": "red",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người mặc áo đỏ và quần xanh.",
    }
    obs2 = normalize_composite_observations(raw2, ["sample_001"])
    assert obs2["attributes"]["upper_clothing"]["colors"] == ["red"]
    assert obs2["attributes"]["lower_clothing"]["colors"] == ["blue"]

    # 3. Metadata ["black"], description "áo trắng" -> contradiction -> keep ["black"]
    raw3 = {
        "hat": "no",
        "upper_color": "black",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người mặc áo trắng và quần xanh.",
    }
    obs3 = normalize_composite_observations(raw3, ["sample_001"])
    assert obs3["attributes"]["upper_clothing"]["colors"] == ["black"]


def test_accessory_conflict_and_supplement():
    # 1. handbag = true, colors = null, description "túi xách nâu" -> supplement brown
    raw1 = {
        "hat": "no",
        "upper_color": "black",
        "lower_color": "blue",
        "handbag": "yes",
        "backpack": "no",
        "shoes": "no",
        "description": "Người phụ nữ mang túi xách nâu.",
    }
    obs1 = normalize_composite_observations(raw1, ["sample_001"])
    assert obs1["attributes"]["handbag"]["present"] is True
    assert obs1["attributes"]["handbag"]["colors"] == ["brown"]

    # 2. hat = null (unclear), description "đội mũ" -> supplement present = True, colors = None
    raw2 = {
        "hat": "unclear",
        "upper_color": "black",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người đàn ông đội mũ len xám.",
    }
    obs2 = normalize_composite_observations(raw2, ["sample_001"])
    assert obs2["attributes"]["hat"]["present"] is True
    assert obs2["attributes"]["hat"]["colors"] == ["gray"]

    # 3. hat = false (no), description "đội mũ len đen" -> contradiction with explicit absent -> KEEP present = False
    raw3 = {
        "hat": "no",
        "upper_color": "black",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người đàn ông đội mũ len đen.",
    }
    obs3 = normalize_composite_observations(raw3, ["sample_001"])
    assert obs3["attributes"]["hat"]["present"] is False
    assert obs3["attributes"]["hat"]["colors"] is None


def test_quan_sang_mau_does_not_assert_white():
    # "Quần sáng màu" -> lower_clothing colors must be None, NOT "white"
    raw = {
        "hat": "no",
        "upper_color": "black",
        "lower_color": "unclear",
        "handbag": "no",
        "backpack": "no",
        "shoes": "no",
        "description": "Người mặc áo đen, quần sáng màu.",
    }
    obs = normalize_composite_observations(raw, ["sample_001"])
    assert obs["attributes"]["upper_clothing"]["colors"] == ["black"]
    assert obs["attributes"]["lower_clothing"]["present"] is True
    assert obs["attributes"]["lower_clothing"]["colors"] is None


def test_multi_layer_upper_clothing():
    # 1. Direct VLM composite values
    assert parse_color_tokens("black-white") == ["black", "white"]
    assert parse_color_tokens("gray-red") == ["gray", "red"]
    assert parse_color_tokens("dark-white") == ["dark", "white"]

    # 2. VLM outputs black-white
    raw_bw = {
        "hat": "no",
        "upper_color": "black-white",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "white",
        "description": "Người mặc áo khoác đen bên ngoài, áo thun trắng bên trong, quần jeans xanh và đi giày trắng.",
    }
    obs_bw = normalize_composite_observations(raw_bw, ["sample_001"])
    assert obs_bw["attributes"]["upper_clothing"]["colors"] == ["black", "white"]

    # 3. VLM outputs dark-white
    raw_dw = {
        "hat": "no",
        "upper_color": "dark-white",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "white",
        "description": "Người mặc áo khoác tối màu bên ngoài, áo thun trắng bên trong, quần jeans xanh và đi giày trắng.",
    }
    obs_dw = normalize_composite_observations(raw_dw, ["sample_001"])
    assert obs_dw["attributes"]["upper_clothing"]["colors"] == ["dark", "white"]

    # 4. VLM outputs upper_color = gray, but description explicitly describes both gray jacket and red t-shirt
    raw_supp = {
        "hat": "purple",
        "upper_color": "gray",
        "lower_color": "blue",
        "handbag": "no",
        "backpack": "no",
        "shoes": "white",
        "description": "Người đàn ông đội mũ len tím, mặc áo khoác màu xám, áo thun màu đỏ đô, quần jeans xanh, mang giày thể thao trắng.",
    }
    obs_supp = normalize_composite_observations(raw_supp, ["sample_001"])
    assert obs_supp["attributes"]["upper_clothing"]["colors"] == ["gray", "red"]
    assert obs_supp["attributes"]["hat"]["colors"] == ["purple"]
    assert obs_supp["attributes"]["shoes"]["colors"] == ["white"]


def test_enforce_description_consistency():
    from src.attributes.vlm_demo import enforce_description_consistency

    # 1. Shoes barefoot / not wearing shoes
    raw1 = {
        "hat": "black",
        "upper_color": "dark",
        "lower_color": "dark",
        "handbag": "no",
        "backpack": "no",
        "shoes": "black",  # Contradicts description
        "description": "Người đàn ông đội mũ len đen, mặc áo khoác tối màu bên ngoài, quần tối màu và không mang giày.",
    }
    obs1 = normalize_composite_observations(raw1, ["sample_001"])
    assert obs1["attributes"]["shoes"]["present"] is False
    assert obs1["attributes"]["shoes"]["colors"] is None
    assert obs1["attributes"]["upper_clothing"]["colors"] == ["dark"]

    # 2. Shoes present but sáng màu (unclear color, not white)
    raw2 = {
        "hat": "no",
        "upper_color": "dark",
        "lower_color": "dark",
        "handbag": "no",
        "backpack": "no",
        "shoes": "white",
        "description": "Người đàn ông mặc áo khoác tối màu, quần tối màu, đi giày sáng màu.",
    }
    obs2 = normalize_composite_observations(raw2, ["sample_001"])
    assert obs2["attributes"]["shoes"]["present"] is True
    assert obs2["attributes"]["shoes"]["colors"] is None

    # 3. Combined negative phrase: "không mang túi xách, ba lô hay giày"
    attrs3 = {
        "hat": {"present": True, "colors": ["black"], "evidence_ids": []},
        "upper_clothing": {"present": True, "colors": ["blue"], "evidence_ids": []},
        "handbag": {"present": True, "colors": None, "evidence_ids": []},
        "backpack": {"present": True, "colors": None, "evidence_ids": []},
        "shoes": {"present": True, "colors": ["white"], "evidence_ids": []},
    }
    enforce_description_consistency(attrs3, "Người mặc áo xanh, không mang túi xách, ba lô hay giày.")
    assert attrs3["handbag"]["present"] is False
    assert attrs3["backpack"]["present"] is False
    assert attrs3["shoes"]["present"] is False
    assert attrs3["shoes"]["colors"] is None

    # 4. Occlusion: "thân dưới bị che khuất"
    attrs4 = {
        "shoes": {"present": True, "colors": ["white"], "evidence_ids": ["s1"]},
    }
    enforce_description_consistency(attrs4, "Người phụ nữ ngồi ghế, thân dưới bị che khuất.")
    assert attrs4["shoes"]["present"] is None
    assert attrs4["shoes"]["colors"] is None
