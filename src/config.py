from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "AI20K Agent"
    app_env: Literal["development", "production", "test"] = "development"
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_host: str = "0.0.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    resource_mode: Literal["auto", "conservative", "performance"] = "auto"
    ffmpeg_threads: int = Field(default=0, ge=0)
    privacy_threads: int = Field(default=0, ge=0)
    embedding_threads: int = Field(default=0, ge=0)
    job_backend: Literal["local", "rq"] = "local"
    redis_url: str = "redis://localhost:6379/0"
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173,https://c4-app-002.site"

    # LLM Configuration
    openai_base_url: str = ""
    openai_api_key: str = ""
    whisper_api_key: str = ""
    gemini_api_key: str = ""
    google_api_key: str = ""
    dev_api_key: str = ""
    model_name: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    # VLM Configuration (Vision-Language Model for attribute extraction)
    vlm_endpoint_url: str = "http://localhost:1234/v1/chat/completions"
    vlm_model: str = "qwen/qwen3-vl-4b"
    vlm_api_type: str = "openai"
    vlm_api_key: str = ""
    vlm_reasoning_effort: Literal["", "none", "low", "medium", "high", "xhigh", "max"] = ""
    vlm_timeout_seconds: int = Field(default=90, ge=1, le=900)

    # Intel OMZ 0042 replaces vehicle VLM. People keep the VLM configuration above.
    vehicle_color_model: Path = (
        Path(__file__).resolve().parents[1] / "data/models/vehicle-attributes-recognition-barrier-0042"
        / "vehicle-attributes-recognition-barrier-0042.xml"
    )
    vehicle_color_threads: int = Field(default=0, ge=0)
    vehicle_color_min_confidence: float = Field(default=0.75, ge=0, le=1)
    vehicle_color_min_margin: float = Field(default=0.20, ge=0, le=1)
    vehicle_color_min_agreement: int = Field(default=2, ge=2, le=3)

    # Tracking v3 for uploads. Paths must exist inside the runtime/container.
    tracking_yolo_model: Path = Path(__file__).resolve().parents[1] / "src" / "tracking" / "yolov8n.pt"
    tracking_reid_model: Path = Path(__file__).resolve().parents[1] / "data" / "models" / "osnet_ain_x1_0_msmt17.pth"
    tracking_device: Literal["auto", "cpu", "cuda"] = "auto"
    tracking_threads: int = Field(default=0, ge=0)
    tracking_reid_enabled: bool = False
    tracking_reid_batch_size: int = Field(default=0, ge=0)
    tracking_reid_backend: Literal["openvino", "pytorch"] = "openvino"
    tracking_reid_openvino_model: Path = (
        Path(__file__).resolve().parents[1] / "data/models/osnet_ain_openvino/osnet_ain_x1_0.xml"
    )
    tracking_fps: float = Field(default=5.0, ge=0, le=120)
    tracking_vlm_max_tracks: int = Field(default=0, ge=0)
    vehicle_color_max_tracks: int = Field(
        default=0, ge=0,
        validation_alias=AliasChoices("vehicle_color_max_tracks", "tracking_vlm_max_vehicle_tracks"),
    )
    tracking_classes: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 5, 7])

    @field_validator("tracking_classes")
    @classmethod
    def valid_tracking_classes(cls, value):
        from src.models.vehicle import CLASS_BY_ID

        if not value or len(value) != len(set(value)) or not set(value).issubset(CLASS_BY_ID):
            raise ValueError("Tracking classes must be unique supported COCO IDs")
        return value

    # Ngrok AI Gateway Tunnel
    ngrok_domain: str = ""

    # Database
    database_url: str = "sqlite:///./data/app.db"

    # Vector Store - Qdrant
    qdrant_path: str = "./data/index/qdrant"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "person_tracks"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "BAAI/bge-reranker-base"
    use_rerank: bool = False
    rerank_candidates: int = 15
    hybrid_score_threshold: float = 0.35
    chroma_persist_dir: str = "./data/chroma"

    # Optional local semantic search, gated off until the L16 evaluation passes.
    search_semantic_enabled: bool = False
    search_models_dir: Path = Path(__file__).resolve().parents[1] / "data" / "index" / "search_ui" / "models"
    search_embedding_cache_dir: Path = (
        Path(__file__).resolve().parents[1] / "data" / "index" / "search_ui" / "embeddings"
    )
    search_data_root: Path = Path(__file__).resolve().parents[1] / "data"

    # Guardrails Configuration
    enable_guardrails: bool = True

    # TypeSafe AI Jev (System One Guardrail & Topic Routing Model)
    jev_api_key: str = ""
    jev_model: str = "jev-latest"
    jev_endpoint_url: str = "https://api.typesafe.ai/v1/systemone"
    use_jev_guardrail: bool = True

    @model_validator(mode="after")
    def balance_resources(self):
        from src.runtime import resource_budget

        budget = resource_budget(self.resource_mode)
        for field, limit in (("tracking_threads", budget.inference_threads), ("vehicle_color_threads", 1),
                             ("privacy_threads", budget.privacy_threads), ("embedding_threads", budget.inference_threads),
                             ("ffmpeg_threads", budget.ffmpeg_threads), ("tracking_reid_batch_size", budget.reid_batch_size)):
            requested = getattr(self, field)
            setattr(self, field, limit if requested == 0 else (min(requested, limit) if self.resource_mode == "auto" else requested))
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_data_root() -> Path:
    """Trả về đường dẫn tuyệt đối chuẩn hóa tới thư mục data dựa trên cấu hình Settings."""
    settings = get_settings()
    raw = getattr(settings, "search_data_root", None)
    if raw:
        return Path(raw).resolve()
    return (Path(__file__).resolve().parents[1] / "data").resolve()


def get_workspace_library_path() -> Path:
    """Trả về đường dẫn tuyệt đối chuẩn hóa tới file library.json cấu hình camera workspace."""
    return (get_data_root() / "index" / "search_ui" / "workspace" / "library.json").resolve()

