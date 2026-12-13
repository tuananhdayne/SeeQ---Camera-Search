import asyncio
from threading import BoundedSemaphore

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import routes
from src.services.access_control import require_user


def test_whisper_transcription_languages_and_upload_validation(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[require_user] = lambda: {"id": "review"}
    monkeypatch.setattr(routes, "get_settings", lambda: type("Settings", (), {"whisper_api_key": "test-key", "openai_api_key": ""})())
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(200, json={"text": "  tìm áo đỏ  "})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(routes.httpx, "AsyncClient", lambda **kwargs: client_type(transport=httpx.MockTransport(upstream), **kwargs))
    with TestClient(app) as client:
        for language in ("vi", "en"):
            response = client.post(f"/api/v1/audio/transcriptions?language={language}", content=b"audio", headers={"Content-Type": "audio/webm"})
            assert response.status_code == 200
            assert response.json() == {"text": "tìm áo đỏ"}
            assert response.headers["cache-control"] == "no-store"
        assert client.post("/api/v1/audio/transcriptions?language=vi", content=b"a" * (1024 * 1024 + 1), headers={"Content-Type": "audio/webm"}).status_code == 200
        assert client.post("/api/v1/audio/transcriptions?language=fr", content=b"audio", headers={"Content-Type": "audio/webm"}).status_code == 422
        assert client.post("/api/v1/audio/transcriptions?language=vi", content=b"audio", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.post("/api/v1/audio/transcriptions?language=vi", content=b"", headers={"Content-Type": "audio/webm"}).status_code == 422
        assert client.post("/api/v1/audio/transcriptions?language=vi", content=b"a" * (25 * 1024 * 1024 + 1), headers={"Content-Type": "audio/webm"}).status_code == 413
    assert len(calls) == 3
    assert all(call.url == "https://api.openai.com/v1/audio/transcriptions" for call in calls)
    assert all(b"whisper-1" in call.content for call in calls)
    assert b"\r\nvi\r\n" in calls[0].content
    assert b"\r\nen\r\n" in calls[1].content


def test_transcription_capacity_is_released_after_invalid_upload(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[require_user] = lambda: {"id": "review"}
    slots = BoundedSemaphore(1)
    upload_slots = BoundedSemaphore(1)
    monkeypatch.setattr(routes, "_TRANSCRIPTION_SLOTS", slots)
    monkeypatch.setattr(routes, "_UPLOAD_SLOTS", upload_slots)
    with TestClient(app) as client:
        assert slots.acquire(blocking=False)
        busy = client.post("/api/v1/audio/transcriptions?language=vi", content=b"audio", headers={"Content-Type": "audio/webm"})
        assert busy.status_code == 429
        assert busy.json()["detail"] == "transcription_busy"
        slots.release()
        empty = client.post("/api/v1/audio/transcriptions?language=vi", content=b"", headers={"Content-Type": "audio/webm"})
        assert empty.status_code == 422
        assert upload_slots.acquire(blocking=False)
        upload_slots.release()
        assert slots.acquire(blocking=False)
        slots.release()
        monkeypatch.setattr(routes, "get_settings", lambda: type("Settings", (), {"whisper_api_key": "test-key", "openai_api_key": ""})())
        client_type = httpx.AsyncClient
        monkeypatch.setattr(routes.httpx, "AsyncClient", lambda **kwargs: client_type(transport=httpx.MockTransport(lambda _: httpx.Response(503)), **kwargs))
        failed = client.post("/api/v1/audio/transcriptions?language=vi", content=b"audio", headers={"Content-Type": "audio/webm"})
        assert failed.status_code == 502
        assert slots.acquire(blocking=False)
        slots.release()


def test_slow_upload_does_not_hold_transcription_slot(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[require_user] = lambda: {"id": "review"}
    upload_slots = BoundedSemaphore(1)
    transcription_slots = BoundedSemaphore(1)
    monkeypatch.setattr(routes, "_UPLOAD_SLOTS", upload_slots)
    monkeypatch.setattr(routes, "_TRANSCRIPTION_SLOTS", transcription_slots)

    async def check():
        started = asyncio.Event()
        stalled = asyncio.Event()

        async def slow_audio():
            yield b"audio"
            started.set()
            await stalled.wait()

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            task = asyncio.create_task(client.post(
                "/api/v1/audio/transcriptions?language=vi",
                content=slow_audio(), headers={"Content-Type": "audio/webm"},
            ))
            await asyncio.wait_for(started.wait(), 2)
            assert not upload_slots.acquire(blocking=False)
            assert transcription_slots.acquire(blocking=False)
            transcription_slots.release()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            assert upload_slots.acquire(blocking=False)
            upload_slots.release()

    asyncio.run(check())
