"""Unit tests for CamSearch Output Guardrails (Fact Grounding & Anti-Hallucination)."""

from src.agents.guardrails.models import ViolationType
from src.agents.guardrails.output_guard import extract_valid_track_ids, verify_output_response


def test_extract_valid_track_ids():
    search_results = {
        "status": "success",
        "tracks": [
            {"track_id": "test_cam_001_track_1", "camera_name": "Cầu thang"},
            {"track_id": "indoor_track_02", "camera_name": "Trong nhà"},
        ],
        "matches": [
            {"track_id": "test_cam_001_track_1"},
        ],
    }
    valid_ids = extract_valid_track_ids(search_results)
    assert "test_cam_001_track_1" in valid_ids
    assert "indoor_track_02" in valid_ids
    assert len(valid_ids) == 2


def test_output_guard_detects_hallucinated_track_id():
    search_results = {
        "status": "success",
        "tracks": [
            {"track_id": "test_cam_001_track_1", "camera_name": "Cầu thang"},
        ],
    }
    # LLM sinh câu trả lời chứa track_9999 không có trong search_results
    llm_resp = "Tìm thấy đối tượng tại Camera Cầu thang với `test_cam_001_track_1` và kẻ khả nghi `track_9999`."

    verified, res = verify_output_response(llm_resp, search_results, query="Tìm người")

    assert not res.passed
    assert res.violation_type == ViolationType.FACTUAL_HALLUCINATION
    assert "track_9999" not in verified
    assert "[Track không xác thực]" in verified


def test_output_guard_empty_results_hallucination_prevention():
    # search_results rỗng (0 tracks)
    search_results = {
        "status": "no_results",
        "tracks": [],
        "matches": [],
    }
    # LLM cố tình bịa ra phát hiện đối tượng
    hallucinated_resp = "Hệ thống đã phát hiện đối tượng khớp với yêu cầu: Người áo đỏ tại camera nhà xe."

    verified, res = verify_output_response(hallucinated_resp, search_results, query="người áo đỏ")

    assert not res.passed
    assert res.violation_type == ViolationType.FACTUAL_HALLUCINATION
    assert "KHÔNG" in verified
    assert "phát hiện đối tượng nào" in verified


def test_output_guard_passes_grounded_response():
    search_results = {
        "status": "success",
        "tracks": [
            {"track_id": "test_cam_001_track_1", "camera_name": "Cầu thang"},
        ],
    }
    valid_resp = "Phát hiện đối tượng tại Camera Cầu thang, mã đối tượng: `test_cam_001_track_1`."

    verified, res = verify_output_response(valid_resp, search_results, query="người áo trắng")

    assert res.passed
    assert res.violation_type == ViolationType.NONE
    assert verified == valid_resp
