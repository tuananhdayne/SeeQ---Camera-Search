from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, description="Tin nhắn từ user")
    session_id: str | None = Field(default=None, min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")
    save_history: bool = False
    camera_ids: list[str] | None = Field(
        default=None,
        description="Danh sách camera_id cần lọc (None hoặc rỗng nghĩa là tìm kiếm trên tất cả camera)",
    )
    time_range: dict[str, Any] | None = Field(
        default=None,
        description="Khoảng thời gian cần lọc (start_ms, end_ms)",
    )


class ChatResponse(BaseModel):
    response: str = Field(..., description="Phản hồi từ agent")
    session_id: str | None = None
    analysis: str = Field(default="", description="Phân tích nội bộ")
    matches: list[dict[str, Any]] = Field(
        default_factory=list, description="Danh sách frame/track khớp kèm bằng chứng hình ảnh và video để tua lại"
    )
    guardrail_blocked: bool = Field(default=False, description="Cờ cảnh báo nếu bị chặn bởi Guardrail")
    guardrail_info: dict[str, Any] | None = Field(default=None, description="Chi tiết vi phạm guardrail nếu có")
    latency_ms: float | None = Field(
        default=None, description="Thời gian xử lý từ khi nhận query đến khi đưa ra câu trả lời (ms)"
    )


class SearchQuery(BaseModel):
    query: str = Field(..., min_length=1, description="Truy vấn tự nhiên tìm kiếm người")
    limit: int = Field(default=10, ge=1, le=100, description="Số lượng kết quả trả về")
    filter_camera: str | None = Field(default=None, description="Lọc theo camera_id")
    filter_attributes: dict[str, Any] | None = Field(
        default=None,
        description="Lọc theo thuộc tính (ví dụ: {'hat': 'red', 'upper_clothing': 'black', 'backpack': true})",
    )
    mode: Literal["hybrid", "dense", "bm25"] = Field(
        default="hybrid",
        description="Chế độ tìm kiếm: hybrid (BM25 + Cosine), dense (Cosine), bm25 (Từ khóa)",
    )
    rerank: bool = Field(default=False, description="Áp dụng mô hình Cross-Encoder để Re-rank lại kết quả")


class SearchResultItem(BaseModel):
    track_id: str
    tracking_version: str | None = None
    run_id: str | None = None
    global_id: str | None = None
    object_type: Literal["person", "vehicle"] = "person"
    object_class: str = "person"
    detector_class_id: int | None = None
    vehicle_attributes: dict[str, Any] = Field(default_factory=dict)
    camera_id: str
    camera_name: str | None = Field(default=None, description="Tên hiển thị thân thiện của camera")
    video_id: str
    start_ms: int
    end_ms: int
    description: str
    attributes: dict[str, Any]
    score: float
    rerank_score: float | None = Field(default=None, description="Điểm số sau khi re-rank bằng Cross-Encoder")
    match_group: str | None = Field(default=None, description="Nhóm kết quả: hard_filter (N/N) hoặc hybrid_rerank ((N-1)/N)")
    match_ratio: str | None = Field(default=None, description="Tỷ lệ thuộc tính khớp (ví dụ: 2/2 hoặc 1/2)")
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    searchable_text: str = Field(default="", description="Văn bản dùng để tìm kiếm và re-rank")


class SearchResponse(BaseModel):
    query: str
    mode: str
    total: int
    results: list[SearchResultItem]
