from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.graph import agent


@pytest.mark.asyncio
async def test_agent_basic_flow():
    mock_resp = MagicMock()
    mock_resp.content = '{"analysis": "Phân tích", "query_intent": {}, "search_query": "Hello"}'
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_resp)

    with patch("src.agents.nodes.example_node.get_llm", return_value=mock_llm):
        result = await agent.ainvoke({"query": "Hello"})
        assert "response" in result


@pytest.mark.asyncio
async def test_agent_state_structure():
    mock_resp = MagicMock()
    mock_resp.content = '{"analysis": "Phân tích test", "query_intent": {}, "search_query": "Test query"}'
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_resp)

    with patch("src.agents.nodes.example_node.get_llm", return_value=mock_llm):
        result = await agent.ainvoke({"query": "Test query"})
        assert isinstance(result, dict)
        assert "query" in result
