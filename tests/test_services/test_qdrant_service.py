"""Tests for Qdrant Hybrid Search (BM25 + Cosine) Service."""

import os
import threading
from types import SimpleNamespace

import pytest

from src.services import qdrant_service as qdrant_module
from src.services.qdrant_service import ATTRIBUTE_OBJECT_MISMATCH, QdrantHybridSearchService, text_to_bm25_sparse


@pytest.fixture
def mock_service(monkeypatch):
    """Create an in-memory QdrantHybridSearchService for testing."""
    if os.getenv("CAMSEARCH_REAL_MODEL_TESTS") != "1":
        pytest.skip("Real embedding/reranker integration: set CAMSEARCH_REAL_MODEL_TESTS=1 after preparing models")
    service = QdrantHybridSearchService(
        collection_name="test_tracks",
        path=":memory:",
    )
    return service


def test_text_to_bm25_sparse():
    indices, values = text_to_bm25_sparse("Người mặc áo thun xanh lá")
    assert len(indices) > 0
    assert len(indices) == len(values)
    assert all(isinstance(idx, int) for idx in indices)
    assert all(val >= 1.0 for val in values)


def test_index_and_hybrid_search(mock_service):
    sample_tracks = [
        {
            "track_id": "track_001",
            "camera_id": "cam_01",
            "video_id": "video_01",
            "start_ms": 1000,
            "end_ms": 5000,
            "attributes": {
                "hat": {"present": False},
                "upper_clothing": {"colors": ["blue"]},
                "lower_clothing": {"colors": ["gray"]},
                "backpack": {"present": True},
                "handbag": {"present": False},
            },
            "description": {"text": "Người phụ nữ mặc áo xanh dương đeo balo."},
        },
        {
            "track_id": "track_002",
            "camera_id": "cam_01",
            "video_id": "video_01",
            "start_ms": 2000,
            "end_ms": 6000,
            "attributes": {
                "hat": {"present": True},
                "upper_clothing": {"colors": ["black"]},
                "lower_clothing": {"colors": ["black"]},
                "backpack": {"present": False},
                "handbag": {"present": False},
            },
            "description": {"text": "Người đàn ông đội mũ đen mặc toàn đồ đen."},
        },
    ]

    indexed = mock_service.index_tracks(sample_tracks)
    assert indexed == 2

    # 1. Hybrid Search
    results = mock_service.hybrid_search("áo xanh balo", limit=2)
    assert len(results) > 0
    assert results[0].track_id == "track_001"
    assert results[0].score > 0

    # 2. Dense Search
    dense_results = mock_service.dense_search("đội mũ đen", limit=2)
    assert len(dense_results) > 0
    assert dense_results[0].track_id == "track_002"

    # 3. BM25 Search
    bm25_results = mock_service.bm25_search("balo", limit=2)
    assert len(bm25_results) > 0
    assert bm25_results[0].track_id == "track_001"

    # 4. Hybrid Search with Rerank
    rerank_results = mock_service.hybrid_search("người phụ nữ mặc áo xanh", limit=2, rerank=True)
    assert len(rerank_results) > 0
    assert rerank_results[0].track_id == "track_001"
    assert rerank_results[0].rerank_score is not None
    assert rerank_results[0].rerank_score > 0.0


def test_is_attribute_compatible():
    from src.services.qdrant_service import is_attribute_compatible

    # Intent: áo trắng
    intent_white = {"upper_clothing": "white"}
    # Track with black shirt
    track_black = {"upper_clothing": {"colors": ["black"]}, "shoes": {"colors": ["white"]}}
    assert is_attribute_compatible(intent_white, track_black) is False

    # Track with white shirt
    track_white = {"upper_clothing": {"colors": ["white"]}}
    assert is_attribute_compatible(intent_white, track_white) is True

    # Track with patterned black-white shirt
    track_pattern = {"upper_clothing": {"colors": ["patterned", "white", "black"]}}
    assert is_attribute_compatible(intent_white, track_pattern) is True

    # Intent: không đội mũ
    intent_no_hat = {"hat": False}
    track_with_hat = {"hat": {"present": True}}
    track_without_hat = {"hat": {"present": False}}
    assert is_attribute_compatible(intent_no_hat, track_with_hat) is False
    assert is_attribute_compatible(intent_no_hat, track_without_hat) is True


def test_search_anti_color_leak(mock_service):
    """Test that searching for 'áo trắng' never returns a black shirt track just because of shoes/tokens."""
    tracks = [
        {
            "track_id": "track_black_shirt",
            "camera_id": "cam_stair",
            "video_id": "vid_01",
            "start_ms": 1000,
            "end_ms": 3000,
            "attributes": {
                "upper_clothing": {"colors": ["black"]},
                "lower_clothing": {"colors": ["black"]},
            },
            "description": {"text": "Người đàn ông mặc áo thun đen, quần dài đen, đi giày trắng."},
        },
        {
            "track_id": "track_white_shirt",
            "camera_id": "cam_stair",
            "video_id": "vid_01",
            "start_ms": 4000,
            "end_ms": 6000,
            "attributes": {
                "upper_clothing": {"colors": ["white"]},
                "lower_clothing": {"colors": ["blue"]},
            },
            "description": {"text": "Người phụ nữ mặc áo trắng, quần jean xanh."},
        },
    ]
    mock_service.index_tracks(tracks)

    # Search for white shirt
    results_white = mock_service.hybrid_search("tìm người mặc áo trắng", limit=5)
    assert len(results_white) == 1
    assert results_white[0].track_id == "track_white_shirt"

    # Search for red shirt (non-existent) -> must return empty, NOT black shirt
    results_red = mock_service.hybrid_search("tìm người mặc áo đỏ", limit=5)
    assert len(results_red) == 0


def test_evaluate_attribute_matches_black_vs_dark():
    """black và dark là 2 nhãn độc lập tuyệt đối, không tự ý trộn lẫn."""
    from src.services.qdrant_service import evaluate_attribute_matches

    query_black = {"upper_clothing": "black", "object_type": "person"}
    query_dark = {"upper_clothing": "dark", "object_type": "person"}

    record_black = {"attributes": {"upper_clothing": {"colors": ["black"]}}, "object_type": "person"}
    record_dark = {"attributes": {"upper_clothing": {"colors": ["dark"]}}, "object_type": "person"}
    record_red = {"attributes": {"upper_clothing": {"colors": ["red"]}}, "object_type": "person"}

    # 1. Truy vấn 'black':
    # Record black -> Khớp cứng (strict=1, soft=0)
    total, strict, details, soft = evaluate_attribute_matches(query_black, record_black)
    assert total == 1
    assert strict == 1
    assert soft == 0
    assert details["upper_clothing"] is True

    # Record dark -> KHÔNG khớp (strict=0, soft=0, không trộn dark thành black)
    total, strict, details, soft = evaluate_attribute_matches(query_black, record_dark)
    assert total == 1
    assert strict == 0
    assert soft == 0
    assert details["upper_clothing"] is False

    # Record red -> Hoàn toàn không khớp
    total, strict, details, soft = evaluate_attribute_matches(query_black, record_red)
    assert total == 1
    assert strict == 0
    assert soft == 0
    assert details["upper_clothing"] is False

    # 2. Truy vấn 'dark':
    # Record dark -> Khớp cứng (strict=1, soft=0)
    total, strict, details, soft = evaluate_attribute_matches(query_dark, record_dark)
    assert total == 1
    assert strict == 1
    assert soft == 0
    assert details["upper_clothing"] is True

    # Record black -> KHÔNG khớp (strict=0, soft=0, không trộn black thành dark)
    total, strict, details, soft = evaluate_attribute_matches(query_dark, record_black)
    assert total == 1
    assert strict == 0
    assert soft == 0
    assert details["upper_clothing"] is False


def test_evaluate_attribute_matches_marks_object_mismatch_explicitly():
    from src.services.qdrant_service import evaluate_attribute_matches

    total, strict, details, soft = evaluate_attribute_matches(
        {"object_type": "person", "upper_clothing": "black"},
        {"object_type": "vehicle", "attributes": {}},
    )

    assert total == ATTRIBUTE_OBJECT_MISMATCH
    assert strict == soft == 0
    assert details == {"object_type": False}


def test_evaluate_attribute_matches_infers_vehicle_from_legacy_payload():
    from src.services.qdrant_service import evaluate_attribute_matches

    total, strict, details, soft = evaluate_attribute_matches(
        {"object_type": "vehicle", "object_classes": ["car"]},
        {"object_class": "car", "attributes": {}},
    )

    assert total != ATTRIBUTE_OBJECT_MISMATCH


def test_prioritized_search_bounds_candidates_and_skips_unneeded_scroll(monkeypatch):
    service = object.__new__(QdrantHybridSearchService)
    service.collection_name = "tracks"
    service._reranker = None
    service._reranker_lock = threading.RLock()
    service._encoder_lock = threading.RLock()
    service._encoder = SimpleNamespace(encode=lambda *_args, **_kwargs: SimpleNamespace(tolist=lambda: [0.1]))
    service._ensure_collection = lambda: None
    service._build_filter = lambda **_kwargs: None
    service._format_results = lambda points: []
    monkeypatch.setattr(qdrant_module, "parse_query_intent", lambda _query: {})

    calls = {"scroll": 0, "query": []}

    class Client:
        def scroll(self, **_kwargs):
            calls["scroll"] += 1
            return [], None

        def query_points(self, **kwargs):
            calls["query"].append(kwargs)
            return SimpleNamespace(points=[])

    service.client = Client()

    assert service.prioritized_two_stage_search("tìm đối tượng", fetch_limit=999) == []
    assert calls["scroll"] == 0
    assert calls["query"][0]["limit"] == qdrant_module.MAX_PRIORITIZED_CANDIDATES
    assert all(
        prefetch.limit == qdrant_module.MAX_PRIORITIZED_CANDIDATES
        for prefetch in calls["query"][0]["prefetch"]
    )


def test_is_attribute_compatible_strict_black_vs_dark():
    """Kiểm tra is_attribute_compatible độc lập hoàn toàn giữa black và dark trong Hard Filter."""
    from src.services.qdrant_service import is_attribute_compatible

    intent_black = {"upper_clothing": "black"}
    intent_dark = {"upper_clothing": "dark"}

    track_black = {"upper_clothing": {"colors": ["black"]}}
    track_dark = {"upper_clothing": {"colors": ["dark"]}}
    track_red = {"upper_clothing": {"colors": ["red"]}}
    track_white = {"upper_clothing": {"colors": ["white"]}}

    # black chỉ khớp black
    assert is_attribute_compatible(intent_black, track_black) is True
    assert is_attribute_compatible(intent_black, track_dark) is False
    assert is_attribute_compatible(intent_black, track_red) is False
    assert is_attribute_compatible(intent_black, track_white) is False

    # dark chỉ khớp dark
    assert is_attribute_compatible(intent_dark, track_dark) is True
    assert is_attribute_compatible(intent_dark, track_black) is False
    assert is_attribute_compatible(intent_dark, track_red) is False


def test_parse_query_intent_black_vs_dark():
    """Kiểm tra parse_query_intent phân biệt chính xác áo đen vs áo tối màu."""
    from src.services.qdrant_service import parse_query_intent

    intent_black = parse_query_intent("tìm người mặc áo đen")
    assert intent_black.get("upper_clothing") == "black"

    intent_dark = parse_query_intent("tìm người mặc áo tối màu")
    assert intent_dark.get("upper_clothing") == "dark"


def test_parse_query_intent_vehicle_fallback_classes_and_colors():
    """Các câu ngắn về xe vẫn phải tạo được hard-filter intent ổn định."""
    from src.services.qdrant_service import parse_query_intent

    car = parse_query_intent("tìm ô tô màu đỏ")
    assert car["object_type"] == "vehicle"
    assert car["object_classes"] == ["car"]
    assert car["vehicle_colors"] == ["red"]

    all_vehicles = parse_query_intent("tìm phương tiện")
    assert all_vehicles["object_type"] == "vehicle"
    assert set(all_vehicles["object_classes"]) == {"bicycle", "car", "motorcycle", "bus", "truck"}

    motorcycle = parse_query_intent("xe máy")
    assert motorcycle["object_type"] == "vehicle"
    assert motorcycle["object_classes"] == ["motorcycle"]


def test_evaluate_attribute_matches_black_jacket_with_different_colored_garment():
    """Kiểm tra áo đen không bị loại trừ khi mô tả nhắc tới phụ kiện/giày màu khác (ví dụ: giày đỏ)."""
    from src.services.qdrant_service import evaluate_attribute_matches

    query = {"upper_clothing": "black", "object_type": "person"}
    record = {
        "attributes": {
            "upper_clothing": {"colors": ["black"]},
            "shoes": {"colors": ["red"]},
        },
        "description": "Người mặc áo khoác màu đen, đi giày màu đỏ.",
        "object_type": "person",
    }

    total, strict, details, soft = evaluate_attribute_matches(query, record)
    assert total == 1
    assert strict == 1
    assert soft == 0
    assert details["upper_clothing"] is True


def test_get_qdrant_service_double_checked_singleton(monkeypatch):
    """Kiểm tra get_qdrant_service dùng double-checked locking và trả về cùng 1 singleton."""
    class DummyService:
        def __init__(self, initialize=False):
            pass

    monkeypatch.setattr(qdrant_module, "QdrantHybridSearchService", DummyService)
    monkeypatch.setattr(qdrant_module, "_default_service", None)

    instances = []

    def _worker():
        service = qdrant_module.get_qdrant_service()
        instances.append(service)

    threads = [threading.Thread(target=_worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(instances) == 10
    assert all(inst is instances[0] for inst in instances)


def test_evaluate_attribute_matches_empty_or_malformed_record_no_vehicle_mismatch():
    """Bản ghi thiếu dữ liệu hoặc thuộc tính rỗng không bị coi là person và không bị loại trừ ATTRIBUTE_OBJECT_MISMATCH."""
    from src.services.qdrant_service import evaluate_attribute_matches

    # Truy vấn xe màu đỏ
    query = {"object_type": "vehicle", "object_classes": ["car"], "vehicle_colors": ["red"]}

    # Bản ghi rỗng hoặc thiếu attributes hoàn toàn
    record_empty = {"track_id": "v_empty", "attributes": {}}
    total, strict, details, soft = evaluate_attribute_matches(query, record_empty)
    assert total != ATTRIBUTE_OBJECT_MISMATCH
    assert total == 2
    assert strict == 0

    # Bản ghi có nhãn object_class="car" nhưng vehicle_attributes bị thiếu/rỗng
    record_car_no_color = {"track_id": "v_car", "object_class": "car", "vehicle_attributes": {}}
    total, strict, details, soft = evaluate_attribute_matches(query, record_car_no_color)
    assert total != ATTRIBUTE_OBJECT_MISMATCH
    assert total == 2
    assert details["object_classes"] is True
    assert details["vehicle_colors"] is False
    assert strict == 1

    # Bản ghi người thực sự (có payload áo đỏ) phải bị loại trừ ATTRIBUTE_OBJECT_MISMATCH khi tìm xe
    record_real_person = {
        "track_id": "p_real",
        "object_type": "person",
        "upper_clothing": {"colors": ["red"]},
        "detector_class_id": 0,
    }
    total, strict, details, soft = evaluate_attribute_matches(query, record_real_person)
    assert total == ATTRIBUTE_OBJECT_MISMATCH


def test_evaluate_attribute_matches_inferred_vehicle_query_not_mismatched_on_unspecified_record():
    """Khi truy vấn chỉ suy luận vehicle từ classes/colors mà không có explicit object_type,
    không loại trừ các bản ghi có nhãn mặc định hoặc chưa xác định để tránh false negative."""
    from src.services.qdrant_service import evaluate_attribute_matches

    # Truy vấn không có explicit object_type, chỉ có object_classes
    query = {"object_classes": ["car"]}
    # Bản ghi có nhãn mặc định person nhưng có class car
    record = {
        "track_id": "c_hybrid",
        "object_type": "person",
        "object_class": "car",
        "description": "chiếc ô tô màu trắng",
    }
    total, strict, details, soft = evaluate_attribute_matches(query, record)
    assert total != ATTRIBUTE_OBJECT_MISMATCH
    assert details["object_classes"] is True




