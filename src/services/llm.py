from datetime import UTC

from langchain_core.language_models import BaseChatModel

from src.config import get_settings


def get_llm() -> BaseChatModel:
    settings = get_settings()
    model = (settings.model_name or "gpt-4o-mini").strip()
    model_lower = model.lower()
    base_url = (settings.openai_base_url or "").strip()

    # 1. Route through OpenAI-compatible proxy (e.g. Local 9router http://localhost:20128/v1 hoặc Ngrok tunnel)
    # Chỉ áp dụng nếu base_url được chỉ định và không phải endpoint chính thức của OpenAI
    if base_url and "api.openai.com" not in base_url:
        from langchain_openai import ChatOpenAI

        api_key = (
            settings.openai_api_key
            or settings.gemini_api_key
            or settings.google_api_key
            or "dummy_key"
        )
        default_headers = {}
        if "ngrok" in base_url:
            default_headers["ngrok-skip-browser-warning"] = "true"

        return ChatOpenAI(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=settings.llm_temperature,
            timeout=30.0,
            max_retries=2,
            default_headers=default_headers or None,
        )

    # 2. Direct Gemini model nếu cấu hình tên model chứa gemini và có gemini key
    if "gemini" in model_lower and (settings.gemini_api_key or settings.google_api_key) and not settings.openai_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = settings.gemini_api_key or settings.google_api_key
        return ChatGoogleGenerativeAI(
            model=model,
            api_key=api_key or None,
            temperature=settings.llm_temperature,
        )

    # 3. Direct OpenAI model (mặc định: gpt-4o-mini với OpenAI API Key chính thức)
    from langchain_openai import ChatOpenAI

    api_key = settings.openai_api_key or None
    kwargs = {
        "model": model,
        "api_key": api_key,
        "temperature": settings.llm_temperature,
        "timeout": 30.0,
        "max_retries": 2,
    }
    if base_url and "api.openai.com" in base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


_last_status_check = None
_last_status_time = 0.0
_status_task = None


async def check_llm_status(force: bool = False) -> dict:
    """Share an in-flight connectivity check across simultaneous UI polls."""
    import asyncio

    global _status_task
    loop = asyncio.get_running_loop()
    if _status_task is None or _status_task.done() or _status_task.get_loop() is not loop:
        _status_task = loop.create_task(_check_llm_status(force))
    return await asyncio.shield(_status_task)


async def _check_llm_status(force: bool = False) -> dict:
    """Kiểm tra kết nối và độ trễ tới LLM endpoint (kèm cache 5s)."""
    global _last_status_check, _last_status_time
    import time
    from datetime import datetime

    import httpx

    now = time.monotonic()
    if not force and _last_status_check and (now - _last_status_time < 30.0):
        return _last_status_check

    settings = get_settings()
    model = (settings.model_name or "gpt-4o-mini").strip()
    model_lower = model.lower()
    base_url = (settings.openai_base_url or "").strip()
    api_key = (
        settings.openai_api_key
        or settings.gemini_api_key
        or settings.google_api_key
        or "dummy_key"
    )

    t0 = time.perf_counter()
    checked_at = datetime.now(UTC).isoformat()

    # Case 1: Proxy or OpenAI-compatible URL
    if base_url:
        endpoint = base_url.rstrip("/")
        url = f"{endpoint}/models"
        headers = {}
        if api_key and api_key != "dummy_key":
            headers["Authorization"] = f"Bearer {api_key}"
        if "ngrok" in endpoint:
            headers["ngrok-skip-browser-warning"] = "true"

        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(url, headers=headers)
                latency = int((time.perf_counter() - t0) * 1000)
                if resp.status_code == 200:
                    status = {
                        "online": True,
                        "model": model,
                        "endpoint": endpoint,
                        "latency_ms": latency,
                        "error": None,
                        "checked_at": checked_at,
                    }
                else:
                    status = {
                        "online": False,
                        "model": model,
                        "endpoint": endpoint,
                        "latency_ms": latency,
                        "error": f"HTTP {resp.status_code}: {resp.text[:120]}",
                        "checked_at": checked_at,
                    }
        except Exception as e:
            latency = int((time.perf_counter() - t0) * 1000)
            status = {
                "online": False,
                "model": model,
                "endpoint": endpoint,
                "latency_ms": latency,
                "error": str(e),
                "checked_at": checked_at,
            }

    # Case 2: Direct Google Gemini API
    elif "gemini" in model_lower and (settings.gemini_api_key or settings.google_api_key):
        gemini_key = settings.gemini_api_key or settings.google_api_key
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(url)
                latency = int((time.perf_counter() - t0) * 1000)
                status = {
                    "online": resp.status_code == 200,
                    "model": model,
                    "endpoint": "https://generativelanguage.googleapis.com",
                    "latency_ms": latency if resp.status_code == 200 else None,
                    "error": None if resp.status_code == 200 else f"HTTP {resp.status_code}",
                    "checked_at": checked_at,
                }
        except Exception as e:
            status = {
                "online": False,
                "model": model,
                "endpoint": "https://generativelanguage.googleapis.com",
                "latency_ms": None,
                "error": str(e),
                "checked_at": checked_at,
            }

    # Case 3: Official OpenAI API
    else:
        url = "https://api.openai.com/v1/models"
        headers = {"Authorization": f"Bearer {settings.openai_api_key or ''}"}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(url, headers=headers)
                latency = int((time.perf_counter() - t0) * 1000)
                status = {
                    "online": resp.status_code == 200,
                    "model": model,
                    "endpoint": "https://api.openai.com/v1",
                    "latency_ms": latency if resp.status_code == 200 else None,
                    "error": None if resp.status_code == 200 else f"HTTP {resp.status_code}",
                    "checked_at": checked_at,
                }
        except Exception as e:
            status = {
                "online": False,
                "model": model,
                "endpoint": "https://api.openai.com/v1",
                "latency_ms": None,
                "error": str(e),
                "checked_at": checked_at,
            }

    _last_status_check = status
    _last_status_time = now
    return status



