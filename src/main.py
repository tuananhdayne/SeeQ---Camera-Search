import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.runtime import configure_thread_environment

configure_thread_environment()

from src.api.access_routes import router as access_router  # noqa: E402
from src.api.routes import router  # noqa: E402
from src.api.search_routes import router as search_router  # noqa: E402
from src.api.workspace_routes import router as workspace_router  # noqa: E402
from src.config import get_settings  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    print(f"Starting {settings.app_name} in {settings.app_env} mode")
    from src.services.search.workspace_processing import recover_privacy_jobs, recover_processing_jobs

    recovered_privacy = await asyncio.to_thread(recover_privacy_jobs, settings.search_data_root)
    recovered_tracking = await asyncio.to_thread(recover_processing_jobs, settings.search_data_root)
    if recovered_privacy or recovered_tracking:
        print(f"Recovered {recovered_privacy} privacy and {recovered_tracking} tracking job(s)")
    async def reconcile_jobs():
        while True:
            await asyncio.sleep(60)
            try:
                await asyncio.to_thread(recover_privacy_jobs, settings.search_data_root)
                await asyncio.to_thread(recover_processing_jobs, settings.search_data_root)
            except Exception:
                logging.getLogger(__name__).exception("Could not reconcile workspace jobs")

    task = asyncio.create_task(reconcile_jobs()) if settings.job_backend == "rq" else None
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
    print("Shutting down...")


app = FastAPI(
    title="AI20K Agent",
    description="AI Agent built with LangGraph",
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
cors_list = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
if settings.app_env == "production":
    cors_list = [origin for origin in cors_list if origin.startswith("https://")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
app.include_router(access_router, prefix="/api/v1")
app.include_router(search_router, prefix="/api/v1")
app.include_router(workspace_router, prefix="/api/v1")


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.app_env}
