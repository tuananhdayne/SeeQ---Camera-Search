import pytest

from src.models.search import TimeRange
from src.models.workspace import WorkspaceScope
from src.services.search import workspace_query_intent


@pytest.mark.asyncio
async def test_attribute_query_intersects_selected_and_described_time():
    scope = WorkspaceScope(
        camera_ids=["cam_1"], video_ids=None,
        time_range=TimeRange(start_ms=0, end_ms=20_000),
    )

    result = await workspace_query_intent.interpret_workspace_query(
        "tìm người mặc áo đỏ từ 00:10 đến 00:35", scope, ["cam_1", "cam_2"]
    )

    assert result.clarification is None
    assert result.query is not None
    assert result.query.camera_ids == ["cam_1"]
    assert result.query.time_range == TimeRange(start_ms=10_000, end_ms=20_000)
    assert result.query.semantic_query is None
    assert [(item.field, item.present, item.colors_any) for item in result.query.conditions] == [
        ("upper_clothing", True, ["red"])
    ]


@pytest.mark.asyncio
async def test_mixed_query_keeps_explicit_color_when_llm_handles_action(monkeypatch):
    async def fake_llm(_text):
        return workspace_query_intent._LLMIntent(semantic_query="người chạy nhanh")

    monkeypatch.setattr(workspace_query_intent, "_llm_intent", fake_llm)
    scope = WorkspaceScope(camera_ids=None, video_ids=None, time_range=None)

    result = await workspace_query_intent.interpret_workspace_query(
        "người mặc áo đỏ chạy nhanh", scope, ["cam_1"]
    )

    assert result.clarification is None
    assert result.query is not None
    assert result.query.semantic_query == "người chạy nhanh"
    assert [(item.field, item.present, item.colors_any) for item in result.query.conditions] == [
        ("upper_clothing", True, ["red"])
    ]


@pytest.mark.asyncio
async def test_nonoverlapping_time_is_clarified():
    scope = WorkspaceScope(
        camera_ids=None, video_ids=None,
        time_range=TimeRange(start_ms=0, end_ms=5_000),
    )

    result = await workspace_query_intent.interpret_workspace_query(
        "người mặc áo đỏ từ 00:10 đến 00:20", scope, ["cam_1"]
    )

    assert result.query is None
    assert result.clarification == "Thời gian trong câu hỏi không giao với bộ lọc thời gian đã chọn."
