from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api import routes
from src.main import app
from src.services.access_control import require_user


@pytest.mark.asyncio
async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_chat_empty_message(client):
    response = await client.post("/api/v1/chat", json={"message": ""})
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_chat_never_returns_an_empty_agent_response(client, monkeypatch):
    user = {"id": "fallback-user", "role": "staff"}
    app.dependency_overrides[require_user] = lambda: user
    monkeypatch.setattr(routes, "agent", SimpleNamespace(ainvoke=AsyncMock(return_value={
        "response": "",
        "analysis": "",
        "search_results": {"status": "no_results", "tracks": [], "matches": []},
    })))
    try:
        response = await client.post("/api/v1/chat", json={"message": "Tìm người áo trắng"})
        assert response.status_code == 200
        assert response.json()["response"].strip()
    finally:
        app.dependency_overrides.pop(require_user, None)


@pytest.mark.asyncio
async def test_agent_status(client):
    response = await client.get("/api/v1/status")
    assert response.status_code == 200
