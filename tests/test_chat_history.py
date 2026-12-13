import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api import routes
from src.main import app
from src.services.access_control import AccessStore, require_user


def test_chat_turn_write_rolls_back_if_session_update_fails(tmp_path):
    store = AccessStore(tmp_path)
    user = store.create_user("rollback@test.local", "Rollback", "a-long-password-789")
    session_id = store.save_chat_turn(user["id"], None, "First", None, None, {"response": "one"})
    with store._db() as db:
        db.execute("""CREATE TRIGGER fail_chat_session_update BEFORE UPDATE ON chat_sessions
            BEGIN SELECT RAISE(ABORT, 'test rollback'); END""")

    with pytest.raises(sqlite3.IntegrityError):
        store.save_chat_turn(user["id"], session_id, "Second", None, None, {"response": "two"})

    assert [turn["message"] for turn in store.get_chat_session(user["id"], session_id)["turns"]] == ["First"]


@pytest.mark.asyncio
async def test_chat_sessions_persist_and_are_private(client, tmp_path, monkeypatch):
    store = AccessStore(tmp_path)
    alice = store.create_user("alice@test.local", "Alice", "a-long-password-123")
    bob = store.create_user("bob@test.local", "Bob", "a-long-password-456")
    monkeypatch.setattr(app.state, "search_data_root", tmp_path, raising=False)
    monkeypatch.setattr(app.state, "access_store", store, raising=False)
    agent = SimpleNamespace(ainvoke=AsyncMock(return_value={"response": "Tìm thấy kết quả", "analysis": "", "matches": []}))
    monkeypatch.setattr(routes, "agent", agent)
    app.dependency_overrides[require_user] = lambda: alice

    first = await client.post("/api/v1/chat", json={"message": "Tìm áo đỏ", "save_history": True})
    assert first.status_code == 200
    session_id = first.json()["session_id"]
    second = await client.post("/api/v1/chat", json={"message": "Trong camera 1", "session_id": session_id, "save_history": True})
    assert second.status_code == 200
    assert second.json()["session_id"] == session_id
    assert (await client.get("/api/v1/chat/sessions")).json()[0]["title"] == "Tìm áo đỏ"
    saved = (await client.get(f"/api/v1/chat/sessions/{session_id}")).json()
    assert [turn["message"] for turn in saved["turns"]] == ["Tìm áo đỏ", "Trong camera 1"]
    assert AccessStore(tmp_path).get_chat_session(alice["id"], session_id)["turns"][0]["response"]["response"] == "Tìm thấy kết quả"
    bubble = await client.post("/api/v1/chat", json={"message": "Tìm nhanh"})
    assert bubble.json()["session_id"] is None
    assert len((await client.get("/api/v1/chat/sessions")).json()) == 1

    app.dependency_overrides[require_user] = lambda: bob
    assert (await client.get("/api/v1/chat/sessions")).json() == []
    assert (await client.get(f"/api/v1/chat/sessions/{session_id}")).status_code == 404
    assert (await client.post("/api/v1/chat", json={"message": "Xem lén", "session_id": session_id, "save_history": True})).status_code == 404
    assert agent.ainvoke.await_count == 3

    app.dependency_overrides.pop(require_user)
    assert (await client.get("/api/v1/chat/sessions")).status_code == 401


@pytest.mark.asyncio
async def test_chat_history_hydrates_agent_state_for_followups(client, tmp_path, monkeypatch):
    store = AccessStore(tmp_path)
    user = store.create_user("state@test.local", "State", "a-long-password-789")
    monkeypatch.setattr(app.state, "search_data_root", tmp_path, raising=False)
    monkeypatch.setattr(app.state, "access_store", store, raising=False)
    calls = []

    async def invoke(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {
                "response": "Đã tìm thấy",
                "analysis": "",
                "matches": [],
                "active_domain": "person",
                "search_attributes": {"upper_clothing": {"colors": ["red"]}},
                "last_search_query": "Tìm áo đỏ",
                "awaiting_clarification": True,
                "show_all_confirmed": False,
                "turn_intent": "NEW_SEARCH",
                "metadata": {"query_intent": {"upper_clothing": "red"}, "search_query": "Tìm áo đỏ"},
            }
        return {"response": "Đã lọc tiếp", "analysis": "", "matches": []}

    monkeypatch.setattr(routes, "agent", SimpleNamespace(ainvoke=AsyncMock(side_effect=invoke)))
    app.dependency_overrides[require_user] = lambda: user
    try:
        first = await client.post("/api/v1/chat", json={"message": "Tìm áo đỏ", "save_history": True})
        session_id = first.json()["session_id"]
        second = await client.post(
            "/api/v1/chat",
            json={"message": "Mũ đỏ", "session_id": session_id, "save_history": True},
        )
        assert second.status_code == 200
        assert calls[1]["search_attributes"] == {"upper_clothing": {"colors": ["red"]}}
        assert calls[1]["last_search_query"] == "Tìm áo đỏ"
        assert calls[1]["metadata"]["query_intent"] == {"upper_clothing": "red"}
    finally:
        app.dependency_overrides.pop(require_user, None)
