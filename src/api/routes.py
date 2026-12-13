import asyncio
from io import BytesIO
from threading import BoundedSemaphore
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from src.agents.graph import agent
from src.config import get_settings
from src.models.schemas import ChatRequest, ChatResponse
from src.services.access_control import get_store, require_admin, require_user

router = APIRouter()
# shortcut: per-process cap; use a shared limiter if the API runs with multiple workers.
_UPLOAD_SLOTS = BoundedSemaphore(4)
_TRANSCRIPTION_SLOTS = BoundedSemaphore(2)


@router.post("/audio/transcriptions", dependencies=[Depends(require_user)])
async def transcribe_audio(request: Request, response: Response, language: Literal["vi", "en"]):
    content_type = request.headers.get("content-type", "").split(";", 1)[0]
    if content_type not in {"audio/webm", "audio/mp4", "audio/ogg", "audio/wav"}:
        raise HTTPException(415, detail="unsupported_audio")
    limit = 25 * 1024 * 1024
    with BytesIO() as audio:
        if not _UPLOAD_SLOTS.acquire(blocking=False):
            raise HTTPException(429, detail="transcription_busy", headers={"Retry-After": "5"})
        try:
            size = 0
            try:
                async with asyncio.timeout(30):
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > limit:
                            raise HTTPException(413, detail="audio_too_large")
                        audio.write(chunk)
            except TimeoutError as exc:
                raise HTTPException(408, detail="audio_upload_timeout") from exc
        finally:
            _UPLOAD_SLOTS.release()
        if not size:
            raise HTTPException(422, detail="empty_audio")
        settings = get_settings()
        key = settings.whisper_api_key or settings.openai_api_key
        if not key:
            raise HTTPException(503, detail="whisper_unavailable")
        suffix = {"audio/webm": "webm", "audio/mp4": "mp4", "audio/ogg": "ogg", "audio/wav": "wav"}[content_type]
        audio.seek(0)
        if not _TRANSCRIPTION_SLOTS.acquire(blocking=False):
            raise HTTPException(429, detail="transcription_busy", headers={"Retry-After": "5"})
        try:
            try:
                async with httpx.AsyncClient(timeout=60) as client:
                    upstream = await client.post(
                        "https://api.openai.com/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {key}"},
                        data={"model": "whisper-1", "language": language},
                        files={"file": (f"search.{suffix}", audio, content_type)},
                    )
                    upstream.raise_for_status()
                    result = upstream.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise HTTPException(502, detail="transcription_failed") from exc
        finally:
            _TRANSCRIPTION_SLOTS.release()
        transcript = result.get("text") if isinstance(result, dict) else None
        if not isinstance(transcript, str) or not transcript.strip():
            raise HTTPException(502, detail="transcription_failed")
        response.headers["Cache-Control"] = "no-store"
        return {"text": transcript.strip()}


@router.get("/chat/sessions")
def list_chat_sessions(request: Request, response: Response, user: dict = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    return get_store(request).list_chat_sessions(user["id"])


@router.get("/chat/sessions/{session_id}")
def get_chat_session(session_id: str, request: Request, response: Response, user: dict = Depends(require_user)):
    session = get_store(request).get_chat_session(user["id"], session_id)
    if session is None:
        raise HTTPException(404, detail="chat_session_not_found")
    response.headers["Cache-Control"] = "no-store"
    return session


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request, http_response: Response, user: dict = Depends(require_user)) -> ChatResponse:
    """Chat với AI agent."""
    store = get_store(request)
    if body.save_history and body.session_id and store.get_chat_session(user["id"], body.session_id) is None:
        raise HTTPException(404, detail="chat_session_not_found")
    try:
        import json
        import time

        t_start = time.perf_counter()

        metadata = {}
        if body.camera_ids:
            metadata["camera_ids"] = body.camera_ids
        if body.time_range:
            metadata["time_range"] = body.time_range

        # Restore the previous turn's state from SQLite so follow-up searches
        # work across requests and across API workers.
        prior_state = {}
        if body.save_history and body.session_id:
            session = store.get_chat_session(user["id"], body.session_id)
            if session and session.get("turns"):
                prior_response = session["turns"][-1].get("response") or {}
                saved_state = prior_response.get("_agent_state") if isinstance(prior_response, dict) else None
                if isinstance(saved_state, dict):
                    prior_state = {
                        key: saved_state[key]
                        for key in (
                            "active_domain", "search_attributes", "last_search_query",
                            "awaiting_clarification", "show_all_confirmed", "turn_intent",
                        )
                        if key in saved_state
                    }
                    saved_metadata = saved_state.get("metadata")
                    if isinstance(saved_metadata, dict):
                        metadata = {**saved_metadata, **metadata}

        result = await agent.ainvoke({"query": body.message, "metadata": metadata, **prior_state})
        search_res = result.get("search_results", {})
        matches = []
        if isinstance(search_res, str):
            try:
                search_res = json.loads(search_res)
            except Exception:
                search_res = {}
        if isinstance(search_res, dict):
            raw_matches = search_res.get("matches", [])
            matches = raw_matches if isinstance(raw_matches, list) else []

        latency_ms = round((time.perf_counter() - t_start) * 1000, 1)

        # A provider/telemetry failure must not leave the chat bubble blank.
        # The agent normally returns a grounded response from ``respond_node``;
        # keep a deterministic Vietnamese fallback for empty responses so the
        # user still gets an explanation when there are no matches or when the
        # result set requires narrowing.
        response_text = result.get("response")
        if not isinstance(response_text, str) or not response_text.strip():
            try:
                from src.agents.nodes.example_node import _format_fallback_response

                metadata_state = result.get("metadata") or {}
                query_intent = metadata_state.get("query_intent") if isinstance(metadata_state, dict) else {}
                response_text = _format_fallback_response(body.message, query_intent or {}, search_res)
            except Exception:
                response_text = (
                    "Tôi chưa thể hoàn tất lượt tìm kiếm này. "
                    "Vui lòng thử lại hoặc bổ sung camera, thời gian và đặc điểm cần tìm."
                )

        reply = ChatResponse(
            response=response_text,
            latency_ms=latency_ms,
            analysis=result.get("analysis", ""),
            matches=matches,
            guardrail_blocked=bool(result.get("guardrail_blocked", False)),
            guardrail_info=result.get("guardrail_info"),
        )
        if body.save_history:
            saved_reply = reply.model_dump(mode="json", exclude={"session_id"})
            saved_reply["_agent_state"] = {
                key: result.get(key)
                for key in (
                    "active_domain", "search_attributes", "last_search_query",
                    "awaiting_clarification", "show_all_confirmed", "turn_intent", "metadata",
                )
                if result.get(key) is not None
            }
            reply.session_id = store.save_chat_turn(
                user["id"], body.session_id, body.message, body.camera_ids,
                body.time_range, saved_reply,
            )
        http_response.headers["Cache-Control"] = "no-store"
        return reply
    except LookupError as exc:
        raise HTTPException(404, detail="chat_session_not_found") from exc
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/profile")
async def chat_profile(request: ChatRequest, _: dict = Depends(require_admin)):
    """Đo đạc và tính thời gian chi tiết từng công đoạn trong Pipeline tìm kiếm."""
    import time
    timings = {}
    t_start = time.perf_counter()

    # Công đoạn 1: Input Guardrail
    t0 = time.perf_counter()
    from src.agents.guardrails.input_guard import validate_input_query
    guard_res = validate_input_query(request.message)
    timings["1_input_guardrail_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    if not guard_res.passed:
        return {
            "query": request.message, "timings": timings,
            "results_summary": {"status": "blocked", "total_tracks_found": 0,
                                "tracks": [], "response": "Truy vấn không được phép."},
        }

    # Công đoạn 2: LLM Query Parsing (analyze_node)
    t0 = time.perf_counter()
    from src.agents.nodes.example_node import analyze_node
    state = {
        "query": request.message,
        "metadata": {
            "camera_ids": request.camera_ids,
            "time_range": request.time_range,
        },
        "guardrail_info": {"details": guard_res.details} if guard_res.passed else {},
    }
    analyze_output = await analyze_node(state)
    state.update(analyze_output)
    timings["2_llm_query_parsing_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # Công đoạn 3: Search Execution (search_node + 2-stage prioritized search)
    t0 = time.perf_counter()
    from src.agents.nodes.example_node import search_node
    search_output = await search_node(state)
    state.update(search_output)
    timings["3_search_pipeline_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    from src.services.qdrant_service import get_qdrant_service
    qs = get_qdrant_service()
    if hasattr(qs, "last_search_timing") and qs.last_search_timing:
        timings["3_search_pipeline_breakdown"] = qs.last_search_timing

    # Công đoạn 4: Respond Generation (respond_node)
    t0 = time.perf_counter()
    from src.agents.nodes.example_node import respond_node
    respond_output = await respond_node(state)
    state.update(respond_output)
    timings["4_respond_generation_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # Công đoạn 5: Output Guardrail
    t0 = time.perf_counter()
    from src.agents.guardrails.output_guard import verify_output_response
    search_res_for_guard = state.get("search_results")
    verified_resp, out_guard_res = verify_output_response(
        state.get("response", ""), search_res_for_guard, query=request.message
    )
    timings["5_output_guardrail_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    timings["total_pipeline_e2e_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

    import json
    search_res = state.get("search_results", {})
    if isinstance(search_res, str):
        try:
            search_res = json.loads(search_res)
        except Exception:
            search_res = {}

    return {
        "query": request.message,
        "query_intent": state.get("metadata", {}).get("query_intent"),
        "timings": timings,
        "results_summary": {
            "status": search_res.get("status") if isinstance(search_res, dict) else "unknown",
            "total_tracks_found": len(search_res.get("tracks", [])) if isinstance(search_res, dict) else 0,
            "tracks": search_res.get("tracks", []) if isinstance(search_res, dict) else [],
            "response": verified_resp,
        },
    }


@router.get("/status")
async def agent_status():
    """Kiểm tra trạng thái agent và kết nối LLM."""
    from src.services.llm import check_llm_status
    llm_info = await check_llm_status()
    return {
        "status": "ready" if llm_info.get("online") else "degraded",
        "agent": "LangGraph Agent v1.0",
        "llm": llm_info,
    }


@router.get("/llm/status")
async def get_llm_status(force: bool = False):
    """Kiểm tra chi tiết trạng thái kết nối LLM."""
    from src.services.llm import check_llm_status
    return await check_llm_status(force=force)


def _qdrant_dashboard_info(settings, service) -> dict:
    """Return Qdrant connectivity separately from collection/index readiness."""
    qdrant_info = {
        "status": "connected",
        "collection": settings.qdrant_collection,
        "collection_status": "not_initialized",
        "points_count": 0,
        "embedding_model": settings.embedding_model,
    }
    try:
        # A fresh Qdrant volume is reachable before the first video is indexed.
        # Do not report that healthy-but-empty state as a connection failure.
        collections = service.client.get_collections().collections
        if settings.qdrant_collection in {item.name for item in collections}:
            col = service.client.get_collection(settings.qdrant_collection)
            qdrant_info["collection_status"] = "ready"
            qdrant_info["points_count"] = getattr(col, "points_count", 0) or 0
    except Exception as exc:
        qdrant_info["status"] = "offline"
        qdrant_info["collection_status"] = "unavailable"
        qdrant_info["error"] = str(exc)
    return qdrant_info


@router.get("/admin/dashboard", dependencies=[Depends(require_admin)])
async def get_admin_dashboard(request: Request, force: bool = False):
    """Lấy dữ liệu thống kê tổng quan và trạng thái các mô hình AI phục vụ trang Dashboard của Admin."""
    import time

    from src.services.llm import check_llm_status
    settings = get_settings()

    # 1. LLM Status
    llm_info = await check_llm_status(force=force)

    # 2. VLM Status
    vlm_online = False
    vlm_latency = None
    vlm_endpoint = settings.vlm_endpoint_url
    if vlm_endpoint:
        try:
            t0 = time.time()
            base_url = vlm_endpoint.split("/chat/completions")[0] if "/chat/completions" in vlm_endpoint else vlm_endpoint
            async with httpx.AsyncClient(timeout=2.5) as client:
                res = await client.get(f"{base_url}/models")
                if res.status_code in (200, 401, 403, 404):
                    vlm_online = True
                    vlm_latency = int((time.time() - t0) * 1000)
        except Exception:
            pass

    # 3. Vector Database (Qdrant)
    from src.services.qdrant_service import get_qdrant_service
    service = getattr(request.app.state, "workspace_qdrant_service", None) or get_qdrant_service()
    qdrant_info = _qdrant_dashboard_info(settings, service)

    # 4. Redis status
    redis_info = {"status": "connected" if settings.job_backend == "rq" else "local", "backend": settings.job_backend}
    if settings.redis_url:
        try:
            import redis
            r = redis.from_url(settings.redis_url, socket_timeout=1.5)
            if r.ping():
                redis_info["status"] = "connected"
        except Exception:
            redis_info["status"] = "offline"

    # 5. Accounts & Access Requests
    user_stats = {"total": 0, "staff_active": 0, "staff_inactive": 0, "admins": 0}
    request_stats = {"total": 0, "pending": 0, "approved": 0, "rejected": 0, "revoked": 0}
    try:
        store = get_store(request)
        with store._db() as db:
            users = db.execute("SELECT role, is_active FROM users").fetchall()
            user_stats["total"] = len(users)
            user_stats["staff_active"] = sum(1 for r, a in users if r == "staff" and a == 1)
            user_stats["staff_inactive"] = sum(1 for r, a in users if r == "staff" and a == 0)
            user_stats["admins"] = sum(1 for r, a in users if r == "admin")

            reqs = db.execute("SELECT status FROM access_requests").fetchall()
            request_stats["total"] = len(reqs)
            request_stats["pending"] = sum(1 for (s,) in reqs if s == "pending")
            request_stats["approved"] = sum(1 for (s,) in reqs if s == "approved")
            request_stats["rejected"] = sum(1 for (s,) in reqs if s == "rejected")
            request_stats["revoked"] = sum(1 for (s,) in reqs if s == "revoked")
    except Exception:
        pass

    return {
        "llm": llm_info,
        "vlm": {
            "online": vlm_online,
            "latency_ms": vlm_latency,
            "model": settings.vlm_model,
            "endpoint": settings.vlm_endpoint_url,
            "api_type": settings.vlm_api_type,
            "vehicle_color_model": "Intel OMZ 0042 (OpenVINO)",
            "tracking_model": "YOLOv8 + OSNet ReID",
            "device": settings.tracking_device,
        },
        "qdrant": qdrant_info,
        "redis": redis_info,
        "users": user_stats,
        "requests": request_stats,
    }


@router.post("/reindex", dependencies=[Depends(require_admin)])
async def reindex_qdrant(request: Request):
    """Explicitly sync owned sources; never clear the collection or rewrite JSON."""
    from src.api.workspace_routes import get_repository
    from src.services.qdrant_service import get_qdrant_service
    from src.services.search.sync_workspace_index import synchronize

    try:
        repository = get_repository(request)
        service = getattr(request.app.state, "workspace_qdrant_service", None) or get_qdrant_service()
        result = await asyncio.to_thread(synchronize, repository, service)
        return {"status": "success", "indexed_tracks": result["indexed_tracks"],
                "skipped_sources": result["skipped_sources"],
                "quarantined_tracks": result["quarantined_tracks"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="workspace_reindex_failed") from exc
