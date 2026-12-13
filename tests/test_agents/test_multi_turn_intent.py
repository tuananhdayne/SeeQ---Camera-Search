from unittest.mock import patch

import pytest

from src.agents.nodes.example_node import analyze_node, classify_turn_intent
from src.agents.state import AgentState


def test_classify_turn_intent_standalone_new_search():
    """Câu truy vấn đầy đủ, độc lập luôn là NEW_SEARCH kể cả khi có state trước đó."""
    state_with_prev: AgentState = {
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "awaiting_clarification": False,
        "last_search_query": "Tìm người mặc áo đỏ",
    }

    intent, _ = classify_turn_intent("Tìm người đội mũ đỏ", state_with_prev)
    assert intent == "NEW_SEARCH"

    intent, _ = classify_turn_intent("Kiếm ai mặc áo xanh", state_with_prev)
    assert intent == "NEW_SEARCH"

    intent, _ = classify_turn_intent("Cho tôi xem người đi giày đen", state_with_prev)
    assert intent == "NEW_SEARCH"

    intent, _ = classify_turn_intent("Có ai đeo balo đỏ không", state_with_prev)
    assert intent == "NEW_SEARCH"


def test_classify_turn_intent_switches_between_person_and_vehicle_domains():
    """Đổi chủ đề phải bắt đầu một search mới thay vì nối điều kiện cũ."""
    person_state: AgentState = {
        "active_domain": "person",
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
    }
    intent, _ = classify_turn_intent("À thôi, tìm ô tô màu đen", person_state)
    assert intent == "NEW_SEARCH"

    vehicle_state: AgentState = {
        "active_domain": "vehicle",
        "search_attributes": {"object_classes": ["car"]},
    }
    intent, _ = classify_turn_intent("Chuyển sang tìm người mặc áo trắng", vehicle_state)
    assert intent == "NEW_SEARCH"



def test_classify_turn_intent_explicit_add():
    """Các câu có từ khóa bổ sung (thêm điều kiện, lọc tiếp, và, còn... không) là ADD."""
    state: AgentState = {
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "last_search_query": "Tìm người mặc áo đỏ",
    }

    intent, _ = classify_turn_intent("Thêm điều kiện đội mũ đỏ", state)
    assert intent == "ADD"

    intent, _ = classify_turn_intent("Lọc tiếp những người đội mũ đỏ", state)
    assert intent == "ADD"

    intent, _ = classify_turn_intent("Và đội mũ đỏ", state)
    assert intent == "ADD"

    intent, _ = classify_turn_intent("Người đó còn đội mũ đỏ không?", state)
    assert intent == "ADD"


def test_classify_turn_intent_update():
    """Câu thay đổi/sửa đổi điều kiện là UPDATE."""
    state: AgentState = {
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "last_search_query": "Tìm người mặc áo đỏ",
    }

    intent, _ = classify_turn_intent("Đổi áo đỏ thành áo xanh", state)
    assert intent == "UPDATE"

    intent, _ = classify_turn_intent("Thay áo đỏ bằng áo trắng", state)
    assert intent == "UPDATE"

    intent, _ = classify_turn_intent("Áo xanh cơ", state)
    assert intent == "UPDATE"


def test_classify_turn_intent_remove():
    """Câu gỡ bỏ điều kiện là REMOVE kèm danh sách trường cần xóa."""
    state: AgentState = {
        "search_attributes": {
            "upper_clothing": {"colors": ["red"]},
            "hat": {"present": True, "colors": ["red"]},
        },
        "last_search_query": "Tìm người mặc áo đỏ đội mũ đỏ",
    }

    intent, remove_fields = classify_turn_intent("Bỏ điều kiện áo đỏ", state)
    assert intent == "REMOVE"
    assert "upper_clothing" in remove_fields

    intent, remove_fields = classify_turn_intent("Không cần mũ nữa", state)
    assert intent == "REMOVE"
    assert "hat" in remove_fields

    intent, remove_fields = classify_turn_intent("Bỏ balo đi", state)
    assert intent == "REMOVE"
    assert "backpack" in remove_fields


def test_classify_turn_intent_contextual_add_vs_standalone_new():
    """Khi Agent vừa hỏi bổ sung (awaiting_clarification=True):
    - Trả lời cụt đặc điểm ('Mũ đỏ') -> ADD.
    - Câu tìm kiếm đầy đủ ('Tìm người đội mũ đỏ') -> NEW_SEARCH.
    """
    state_clarifying: AgentState = {
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "awaiting_clarification": True,
        "last_search_query": "Tìm người mặc áo đỏ",
    }

    # Người dùng trả lời ngắn gọn theo ngữ cảnh
    intent, _ = classify_turn_intent("Mũ đỏ", state_clarifying)
    assert intent == "ADD"

    intent, _ = classify_turn_intent("Đội mũ đỏ", state_clarifying)
    assert intent == "ADD"

    intent, _ = classify_turn_intent("Quần xanh", state_clarifying)
    assert intent == "ADD"

    # Người dùng đưa ra câu độc lập, đầy đủ -> ưu tiên NEW_SEARCH
    intent, _ = classify_turn_intent("Tìm người đội mũ đỏ", state_clarifying)
    assert intent == "NEW_SEARCH"


def test_classify_turn_intent_show_all():
    state: AgentState = {
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "awaiting_clarification": True,
        "last_search_query": "Tìm người mặc áo đỏ",
    }

    intent, _ = classify_turn_intent("Cho tôi xem hết", state)
    assert intent == "SHOW_ALL"

    intent, _ = classify_turn_intent("Xem tất cả đi", state)
    assert intent == "SHOW_ALL"


@pytest.mark.asyncio
async def test_analyze_node_turn1_and_turn2_new_search():
    """Lượt 1: 'Tìm người mặc áo đỏ' -> upper_clothing: red.
    Lượt 2: 'Tìm người đội mũ đỏ' -> hat: red, áo đỏ cũ bị xóa hoàn toàn.
    """
    # Lượt 1
    state_turn1: AgentState = {
        "query": "Tìm người mặc áo đỏ",
        "search_attributes": {},
    }
    # Giả lập LLM timeout để test luồng deterministic fallback chuẩn xác
    with patch("src.agents.nodes.example_node.get_llm", side_effect=Exception("Timeout")):
        res1 = await analyze_node(state_turn1)
        assert res1["turn_intent"] == "NEW_SEARCH"
        assert res1["search_attributes"].get("upper_clothing") == {"colors": ["red"]}
        assert res1["search_attributes"].get("hat") is None

        # Lượt 2: Nhận state từ lượt 1
        state_turn2: AgentState = {
            "query": "Tìm người đội mũ đỏ",
            "search_attributes": res1["search_attributes"],
            "last_search_query": res1["last_search_query"],
            "metadata": res1["metadata"],
        }
        res2 = await analyze_node(state_turn2)
        assert res2["turn_intent"] == "NEW_SEARCH"
        # Điều kiện áo đỏ cũ PHẢI ĐƯỢC XÓA
        assert res2["search_attributes"].get("upper_clothing") is None
        # Chỉ còn điều kiện mũ đỏ
        assert res2["search_attributes"].get("hat") == {"present": True, "colors": ["red"]}
        assert res2["last_search_query"] == "Tìm người đội mũ đỏ"


@pytest.mark.asyncio
async def test_analyze_node_turn2_explicit_add():
    """Lượt 2: 'Thêm điều kiện đội mũ đỏ' -> giữ áo đỏ, thêm mũ đỏ."""
    state_turn2: AgentState = {
        "query": "Thêm điều kiện đội mũ đỏ",
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "last_search_query": "Tìm người mặc áo đỏ",
        "metadata": {"query_intent": {"upper_clothing": "red", "object_type": "person"}},
    }
    with patch("src.agents.nodes.example_node.get_llm", side_effect=Exception("Timeout")):
        res2 = await analyze_node(state_turn2)
        assert res2["turn_intent"] == "ADD"
        assert res2["search_attributes"].get("upper_clothing") == {"colors": ["red"]}
        assert res2["search_attributes"].get("hat") == {"present": True, "colors": ["red"]}


@pytest.mark.asyncio
async def test_analyze_node_turn2_update():
    """Lượt 2: 'Đổi áo đỏ thành áo xanh' -> đổi upper_clothing thành xanh."""
    state_turn2: AgentState = {
        "query": "Đổi áo đỏ thành áo xanh",
        "search_attributes": {"upper_clothing": {"colors": ["red"]}},
        "last_search_query": "Tìm người mặc áo đỏ",
        "metadata": {"query_intent": {"upper_clothing": "red", "object_type": "person"}},
    }
    with patch("src.agents.nodes.example_node.get_llm", side_effect=Exception("Timeout")):
        res2 = await analyze_node(state_turn2)
        assert res2["turn_intent"] == "UPDATE"
        assert res2["search_attributes"].get("upper_clothing") == {"colors": ["blue"]}


@pytest.mark.asyncio
async def test_analyze_node_turn2_remove():
    """Lượt 2: 'Bỏ điều kiện áo đỏ' -> xóa upper_clothing, giữ lại mũ đỏ."""
    state_turn2: AgentState = {
        "query": "Bỏ điều kiện áo đỏ",
        "search_attributes": {
            "upper_clothing": {"colors": ["red"]},
            "hat": {"present": True, "colors": ["red"]},
        },
        "last_search_query": "Tìm người mặc áo đỏ đội mũ đỏ",
        "metadata": {"query_intent": {"upper_clothing": "red", "hat": "red", "object_type": "person"}},
    }
    with patch("src.agents.nodes.example_node.get_llm", side_effect=Exception("Timeout")):
        res2 = await analyze_node(state_turn2)
        assert res2["turn_intent"] == "REMOVE"
        assert "upper_clothing" not in res2["search_attributes"]
        assert res2["search_attributes"].get("hat") == {"present": True, "colors": ["red"]}
