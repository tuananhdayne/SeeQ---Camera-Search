# Tài Liệu Kiến Trúc Hệ Thống (Architecture Document) — Dự Án P-002: CamSearch

> **Hệ Thống Giám Sát An Ninh & Truy Vấn Tìm Kiếm Người Thông Minh Đa Camera (Multi-Camera AI Surveillance & Re-identification System)**

---

## 1. Tổng Quan Hệ Thống (System Overview)

**CamSearch (Mã dự án: P-002)** là hệ thống giám sát an ninh và truy vấn thông minh đối tượng người qua mạng lưới đa camera. Khác với các hệ thống camera truyền thống chỉ lưu trữ thụ động và yêu cầu người vận hành phải tua xem thủ công hàng giờ video để tìm đối tượng nghi vấn, CamSearch tự động hóa toàn bộ quy trình nhận thức thị giác và truy vấn ngữ nghĩa:

1. **Phát hiện & Bám vết thời gian thực (Detection & Tracking):** Áp dụng mô hình **YOLOv8n** siêu nhẹ kết hợp bộ theo dõi **ByteTrack** đạt tốc độ xử lý **~138 FPS** trên GPU tầm trung (NVIDIA RTX 3050 Laptop), trích xuất chính xác quỹ đạo chuyển động (`track_id`) và khung hình đại diện có độ nét cao nhất.
2. **Trích xuất thuộc tính ngoại hình bằng VLM cục bộ (Vision-Language Model):** Sử dụng mô hình **Qwen3-VL-4B-Instruct** (chạy trên máy chủ cục bộ LM Studio hoặc Kaggle GPU via Cloudflare Tunnel) để phân tích trang phục (áo, quần, màu sắc quy chuẩn, họa tiết), phụ kiện (mũ, balo, túi xách) và tạo đoạn mô tả ngoại hình bằng tiếng Việt chuẩn hóa theo **Schema 1.0 JSON**. Dữ liệu được trích xuất và lập chỉ mục đầy đủ từ toàn bộ các camera trong hệ thống: **Cầu thang** (`test_cam_001`), **Cửa trước** (`test_cam_002`), **Cửa sau** (`test_cam_003`) và **Đường phố** (`demo_cam_001`).
3. **Tìm kiếm lai đa phương thức (Two-Tier Hybrid Vector Search):** Hệ quản trị vector **Qdrant** kết hợp lọc siêu dữ liệu cứng (Hard Attribute Filter) với tìm kiếm lai: đối sánh từ khóa thưa (Sparse BM25), tính khoảng cách ngữ nghĩa đa ngôn ngữ (Dense Cosine qua **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` - 384d**), hợp nhất điểm qua **Reciprocal Rank Fusion (RRF)**, tái xếp hạng bằng **Cross-Encoder (`BAAI/bge-reranker-base`)** và cổng kiểm tra tính tương thích thuộc tính (`is_attribute_compatible`) nhằm triệt tiêu 100% hiện tượng "áo trắng trả ra áo đen".
4. **Tác tử điều phối lý luận an ninh (AI Agent Orchestration):** Được xây dựng trên **LangGraph `StateGraph`** kết hợp mô hình ngôn ngữ lớn **Gemini 3.8 Flash** (truy cập qua cổng tương thích OpenAI / 9Router Proxy), hỗ trợ bóc tách ý định truy vấn tiếng Việt, tự động kích hoạt công cụ tìm kiếm và tổng hợp báo cáo bằng chứng chi tiết. Hệ thống có sẵn bộ phân tích regex và mẫu phản hồi dự phòng với ngưỡng timeout an toàn **15.0s** (1 retry), cam kết không bao giờ bị nghẽn mạng hay xuất chuỗi JSON thô ra màn hình.
5. **Giao diện điều hành tương tác (Operator Frontend):** Xây dựng trên nền **React 18 + Vite**, cho phép chuyển đổi giữa chế độ AI Agent và Bộ lọc quy chuẩn (Rule-based), hỗ trợ khoanh vùng phạm vi camera linh hoạt (Tất cả camera hoặc chọn từng camera cụ thể), trình chiếu bằng chứng (Evidence Modal) và tua video gốc đến đúng mốc thời gian xuất hiện (`start_ms`) kèm Bounding Box chính xác.

---

## 2. Sơ Đồ Kiến Trúc Tổng Thể (System Architecture Diagram)

```mermaid
graph TB
    subgraph ClientLayer["1. Lớp Giao Diện Điều Hành (Frontend - React 18 + Vite)"]
        UI["Giao diện CamSearch (Operator UI)"]
        ChatPanel["Khung Chat AI Agent & Rule Filter"]
        CameraScope["Bộ lọc Camera Scope (Tất cả / Từng camera)"]
        EvidenceModal["Trình chiếu Bằng chứng & Bounding Box"]
        VideoPlayer["Trình phát Video Playback (Tua theo mốc thời gian)"]
        WorkspaceLib["Quản lý Thư viện Camera & Tải Video"]
    end

    subgraph APILayer["2. Lớp Dịch Vụ API Backend (FastAPI + Pydantic v2)"]
        RoutesChat["POST /api/v1/chat"]
        RoutesSearch["POST /api/v1/search"]
        RoutesWorkspace["/api/v1/workspace (catalog, assets, reindex)"]
        HealthEndpoint["GET /health"]
    end

    subgraph AgentLayer["3. Lớp Điều Phối Tác Tử Thông Minh (LangGraph StateGraph)"]
        AnalyzeNode["1. analyze_node<br/>(Bóc tách Thuộc tính & Intent)"]
        DecisionErr{"should_continue<br/>(Kiểm tra lỗi?)"}
        SearchNode["2. search_node<br/>(Ánh xạ Camera & Lọc Metadata)"]
        RespondNode["3. respond_node<br/>(Tổng hợp Phản hồi tiếng Việt & Fallback)"]
        LLMService["LLM Provider (Gemini 3.8 Flash qua 9Router / OpenAI Proxy)"]
        SearchTool["Search Tool (search_person_tracks)"]
    end

    subgraph VisionPipeline["4. Pipeline Thị Giác & Trích Xuất Thuộc Tính (Tracking & VLM)"]
        VideoRaw["Video Giám Sát (.mp4, .avi)"]
        YOLO["YOLOv8n + ByteTrack (~138 FPS)"]
        FrameSelector["Bộ chọn Frame đại diện (select_frames.py)"]
        VLMClient["VLM Ingestion Client (vlm_demo.py / extract_workspace_attributes.py)"]
        VLMServer["VLM Server (Qwen3-VL-4B qua LM Studio / Kaggle Tunnel)"]
        AttributesJSON["Attributes Schema 1.0 (demo, street, workspace JSON)"]
    end

    subgraph DataLayer["5. Lớp Dữ Liệu & Chỉ Mục Vector (Data & Vector Store)"]
        QdrantEngine["Qdrant Local Engine (person_tracks)"]
        BM25Encoder["Sparse Encoder (BM25 Tokenizer)"]
        BGEEmbedding["Dense Model (paraphrase-multilingual-MiniLM-L12-v2 - 384d)"]
        CrossEncoderModel["Reranker (BAAI/bge-reranker-base)"]
        StorageDisk["Lưu trữ Tệp Cục bộ (data/tracking, data/workspace, library.json)"]
    end

    %% Tương tác Client -> API
    UI -->|HTTP POST| RoutesChat
    UI -->|HTTP POST| RoutesSearch
    UI -->|HTTP GET/POST| RoutesWorkspace
    ChatPanel -.-> CameraScope
    UI -.-> VideoPlayer
    VideoPlayer -.-> EvidenceModal

    %% Tương tác API -> Agent
    RoutesChat --> AnalyzeNode
    RoutesSearch --> SearchTool
    RoutesWorkspace --> StorageDisk

    %% Luồng LangGraph Agent
    AnalyzeNode --> LLMService
    AnalyzeNode --> DecisionErr
    DecisionErr -->|Có lỗi| RespondNode
    DecisionErr -->|Hợp lệ| SearchNode
    SearchNode --> SearchTool
    SearchTool --> QdrantEngine
    SearchNode --> RespondNode
    RespondNode --> LLMService
    RespondNode --> RoutesChat

    %% Luồng Vision Pipeline
    VideoRaw --> YOLO
    YOLO --> FrameSelector
    FrameSelector --> VLMClient
    VLMClient <-->|HTTP POST /predict| VLMServer
    VLMClient --> AttributesJSON
    AttributesJSON --> QdrantEngine

    %% Động cơ Qdrant Hybrid Search
    QdrantEngine <--> BM25Encoder
    QdrantEngine <--> BGEEmbedding
    QdrantEngine <--> CrossEncoderModel
    QdrantEngine -.-> StorageDisk
```

---

## 3. Chi Tiết Các Thành Phần Hệ Thống (Components)

### 3.1. Giao Diện Điều Hành (Frontend: React 18 + Vite)
- **Vị trí mã nguồn:** [`src/agents/frontend/`](file:///home/tuananh/vinuni/P-002/src/agents/frontend/)
- **Công nghệ cốt lõi:** React 18.3, TypeScript 5.7, Vite 6.0, HLS.js, Vanilla CSS Design System hiện đại với chế độ Dark Mode chuẩn giám sát an ninh.
- **Tính năng nổi bật:**
  - **Chế độ kép (Dual Mode):** Cho phép người vận hành truy vấn bằng ngôn ngữ tự nhiên với **🤖 AI Agent (Gemini 3.8)** hoặc tra cứu qua **🔍 Bộ lọc thuộc tính quy chuẩn (Rule-based)**.
  - **Bộ chọn phạm vi Camera linh hoạt (Camera Scope Selector):** Cho phép truy vấn trên **Tất cả camera** hoặc **chọn lọc các camera mục tiêu** (Cầu thang, Cửa trước, Cửa sau, Nhà xe, Đường phố). Lựa chọn này được đồng bộ tức thời vào payload gửi tới LangGraph Agent.
  - **Trình chiếu Bằng chứng (Evidence Modal & Track Inspector):** Hiển thị chi tiết tọa độ Bounding Box `[x1, y1, x2, y2]`, toàn bộ các frame đại diện được crop từ video, tỷ lệ tin cậy và danh sách thuộc tính nhận dạng (áo, quần, phụ kiện).
  - **Tua video chính xác theo khung hình (Frame-Accurate Video Seek):** Nhấp vào kết quả tìm kiếm sẽ tự động tải video camera gốc và tua trực tiếp đến mốc thời gian đối tượng xuất hiện (`currentTime = start_ms / 1000`), vẽ bounding box đối tượng trực quan trên màn hình.
  - **Quản lý Thư viện Kho Video (Workspace Library):** Tải lên video mới, xem danh mục camera, trạng thái lập chỉ mục và xóa tài nguyên video đồng bộ với backend.

---

### 3.2. Dịch Vụ API Backend (FastAPI + Pydantic v2)
- **Vị trí mã nguồn:** [`src/main.py`](file:///home/tuananh/vinuni/P-002/src/main.py), [`src/api/routes.py`](file:///home/tuananh/vinuni/P-002/src/api/routes.py), [`src/api/workspace_routes.py`](file:///home/tuananh/vinuni/P-002/src/api/workspace_routes.py), [`src/api/search_routes.py`](file:///home/tuananh/vinuni/P-002/src/api/search_routes.py)
- **Công nghệ cốt lõi:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2.
- **Thiết kế API:** Kiến trúc RESTful bất đồng bộ (`asyncio`), tự động sinh tài liệu Swagger OpenAPI tại `/docs`.
- **Bảng Endpoints cốt lõi:**

| Phương thức | Đường dẫn Endpoint | Tham số chính | Chức năng |
|---|---|---|---|
| `POST` | `/api/v1/chat` | `ChatRequest(message, camera_ids, session_id)` | Nhận câu hỏi tiếng Việt & phạm vi camera, kích hoạt luồng LangGraph Agent |
| `POST` | `/api/v1/search` | `SearchQuery(query, camera_ids, attributes, limit)` | Tìm kiếm trực tiếp dựa trên cấu trúc truy vấn quy chuẩn |
| `POST` | `/api/v1/reindex` | Không | Lập chỉ mục lại toàn bộ dữ liệu thuộc tính từ cả 4 camera vào Qdrant |
| `GET` | `/api/v1/workspace/catalog` | Không | Lấy danh mục camera, danh sách video assets và tiến độ lập chỉ mục |
| `POST` | `/api/v1/workspace/assets` | `UploadFile(file), camera_name, camera_id` | Tải video camera mới lên hệ thống lưu trữ |
| `DELETE` | `/api/v1/workspace/assets/{id}` | `asset_id` | Xóa tài nguyên video và cập nhật lại danh mục camera |
| `GET` | `/api/v1/search/cameras/.../media` | `camera_id, video_id, track_id, sample_id` | Trả về ảnh crop người đại diện hoặc frame gốc phục vụ giao diện |
| `GET` | `/health` | Không | Kiểm tra trạng thái hoạt động của server và môi trường |

---

### 3.3. Tác Tử Điều Phối Lý Luận An Ninh (LangGraph Agent)
- **Vị trí mã nguồn:** [`src/agents/graph.py`](file:///home/tuananh/vinuni/P-002/src/agents/graph.py), [`src/agents/nodes/example_node.py`](file:///home/tuananh/vinuni/P-002/src/agents/nodes/example_node.py), [`src/agents/state.py`](file:///home/tuananh/vinuni/P-002/src/agents/state.py)
- **Mô hình kiến trúc:** LangGraph `StateGraph` dạng chuỗi trạng thái có điều kiện kiểm soát lỗi (Conditional Edge State Machine).
- **Cấu trúc Trạng thái (AgentState):**
  ```python
  class AgentState(TypedDict, total=False):
      query: str                  # Câu hỏi truy vấn ban đầu của người dùng
      context: str                # Ngữ cảnh an ninh bổ sung (nếu có)
      analysis: str               # Tóm tắt nhận dạng và giải thích ý định
      search_results: dict | list # Kết quả trả về từ công cụ Qdrant
      response: str               # Phản hồi tiếng Việt cuối cùng gửi người dùng
      error: str                  # Thông điệp lỗi khi xảy ra sự cố
      metadata: dict              # Chứa query_intent, camera_ids, search_query
  ```

- **Sơ đồ Luồng Hoạt Động Của Agent (LangGraph Agent Flow):**

```mermaid
graph LR
    START([Bắt đầu]) --> AnalyzeNode["1. analyze_node<br/>- Bóc tách màu áo/quần/mũ/balo<br/>- Prompt cấu trúc JSON + Regex Fallback"]
    AnalyzeNode --> ShouldContinue{"should_continue<br/>(state.get('error')?)"}
    ShouldContinue -->|Có lỗi| RespondNode["3. respond_node<br/>(Báo lỗi & Phản hồi cứu trợ)"]
    ShouldContinue -->|Không lỗi| SearchNode["2. search_node<br/>- Ánh xạ UUID sang Camera ID<br/>- Thực thi search_person_tracks"]
    SearchNode -->|Gọi Tool| QdrantService[("Qdrant Hybrid Search<br/>BM25 + Dense + Rerank")]
    QdrantService --> SearchNode
    SearchNode --> RespondNode
    RespondNode --> END([Kết thúc])
```

- **Chi tiết nhiệm vụ từng Node:**
  1. `analyze_node`: Sử dụng LLM Gemini 3.8 Flash (hoặc bộ phân tích biểu thức chính quy `parse_query_intent` khi ngoại tuyến/quá thời gian bảo vệ `15.0s`) để bóc tách các đặc trưng ngoại hình mục tiêu:
     - `upper_clothing`: Màu hoặc họa tiết áo (white, black, blue, green, gray, red, patterned, plaid).
     - `lower_clothing`: Màu quần (black, blue, gray, white).
     - `accessories`: hat (mũ), backpack (balo), handbag (túi xách).
     - `location`: Tên camera được nêu trong câu hỏi (cầu thang, cửa trước, cửa sau, nhà xe, đường phố).
  2. `search_node`: Tiếp nhận danh sách `camera_ids` từ UI hoặc từ câu hỏi, thực hiện ánh xạ định danh (`resolve_workspace_camera_ids`) thành các mã camera nội bộ (`test_cam_001`, `test_cam_002`, `test_cam_003`, `demo_cam_001`, ...), sau đó gọi công cụ `search_person_tracks` với các bộ lọc thuộc tính đã bóc tách.
  3. `respond_node`: Nhận danh sách kết quả đối soát. Sử dụng prompt an ninh để tạo câu trả lời mạch lạc bằng tiếng Việt, hoặc kích hoạt hàm định dạng cứu trợ `_format_fallback_response` (khi LLM proxy phản hồi chậm). Đặc biệt áp dụng cơ chế **chống rò rỉ thuộc tính (Anti-Hallucination)**: nếu không có đối tượng trùng khớp màu áo/quần, hệ thống sẽ trả lời trung thực là không tìm thấy, tuyệt đối không gán ghép người mặc màu khác.

---

### 3.4. Pipeline Thị Giác Máy Tính & Trích Xuất Thuộc Tính (Tracking & VLM)
- **Vị trí mã nguồn:** [`src/tracking/`](file:///home/tuananh/vinuni/P-002/src/tracking/), [`src/attributes/`](file:///home/tuananh/vinuni/P-002/src/attributes/)
- **1. Object Detection & Multi-Object Tracking:**
  - Mô hình: **YOLOv8n** (`yolov8n.pt`) kết hợp **ByteTrack**.
  - Hiệu năng: Tốc độ xử lý hàng loạt đạt **~138 FPS** trên GPU RTX 3050 Laptop.
  - Đầu ra: Danh sách các quỹ đạo di chuyển (`track_id`) cùng chuỗi bounding box tọa độ `[x1, y1, x2, y2]`, thời gian xuất hiện (`start_ms`, `end_ms`).
- **2. Lọc Khung Hình Đại Diện (Representative Keyframes):**
  - Script [`select_frames.py`](file:///home/tuananh/vinuni/P-002/src/tracking/select_frames.py) tự động tính điểm diện tích bbox, tỷ lệ khung hình, độ sắc nét (Laplacian variance) và vị trí đối tượng để chọn ra **2-3 frame crop đại diện chất lượng cao nhất** cho từng track, loại bỏ các frame bị mờ nhòe hoặc bị che khuất.
- **3. Mô Hình Thị Giác - Ngôn Ngữ (VLM: Qwen3-VL-4B):**
  - Cấu hình tại [`src/attributes/vlm_config.json`](file:///home/tuananh/vinuni/P-002/src/attributes/vlm_config.json).
  - Kết nối qua giao thức OpenAI-compatible (`http://localhost:1234/v1/chat/completions`) hoặc Kaggle GPU Server qua Cloudflare Tunnel (`/predict`).
  - Sử dụng cơ chế ảnh ghép tổng hợp (**Composite Contact Sheet**) với prompt tối ưu hóa nghiêm ngặt (`CRITICAL RULE: Focus ONLY on the primary tracked person... DO NOT describe other people who appear nearby`), phân tích độc lập và gộp thuộc tính theo `track_id` chuẩn hóa theo **Schema 1.0 JSON**:
    - `attributes`: `upper_clothing` (color, pattern), `lower_clothing` (color), `backpack` (present), `hat` (present), `handbag` (present).
    - `description`: Đoạn mô tả tự nhiên tiếng Việt về ngoại hình đối tượng trọng tâm trong track.
    - `evidence`: Danh sách dẫn chứng liên kết từng thuộc tính với `sample_id` tương ứng.
  - Tập dữ liệu thuộc tính bao gồm:
    - `data/attributes/demo_attributes.auto.json` (Camera Đường phố: 7 tracks)
    - `data/attributes/street_attributes.auto.json` (Camera Cầu thang: 14 tracks)
    - `data/attributes/workspace_attributes.auto.json` (Camera Cửa trước, Cửa sau, Cầu thang: 16 tracks chất lượng cao)

---

### 3.5. Hệ Quản Trị Vector & Động Cơ Tìm Kiếm Lai (Qdrant Hybrid Search)
- **Vị trí mã nguồn:** [`src/services/qdrant_service.py`](file:///home/tuananh/vinuni/P-002/src/services/qdrant_service.py)
- **Tên Collection:** `person_tracks` (Lưu trữ cục bộ tại `data/index/qdrant`).
- **Kiến trúc Tìm kiếm 3 Tầng (3-Tier Search Architecture):**
  1. **Tầng Lọc Siêu Dữ Liệu Cứng (Hard Payload Filtering):**
     - Hỗ trợ lọc camera đơn lẻ (`MatchValue(value=camera_id)`) hoặc lọc danh sách nhiều camera mục tiêu cùng lúc (`MatchAny(any=camera_ids)`). Tự động ánh xạ linh hoạt giữa UUID giao diện, tên tiếng Việt (`cửa trước`, `cửa sau`, `cầu thang`, `đường phố`) và mã camera nội bộ (`test_cam_001`, `test_cam_002`, `test_cam_003`, `demo_cam_001`).
     - Lọc tiền điều kiện các thuộc tính nhị phân rõ ràng (ví dụ: `attributes.backpack.present = true`).
  2. **Tầng Tìm Kiếm Ngữ Nghĩa Kép (Dual-Vector Search):**
     - **Sparse Vector:** Biểu diễn từ khóa theo chuẩn **BM25**, tính toán tần suất xuất hiện chính xác của các thuật ngữ chuyên biệt (màu sắc, loại quần áo).
     - **Dense Vector:** Mô hình nhúng đa ngôn ngữ **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions)** tính toán khoảng cách Cosine ngữ nghĩa sâu cho cả tiếng Việt và tiếng Anh.
     - **Hợp nhất xếp hạng:** Áp dụng thuật toán **Reciprocal Rank Fusion (RRF)** để kết hợp danh sách xếp hạng từ cả Sparse và Dense.
  3. **Tầng Tái Xếp Hạng & Kiểm Định Tương Thích (Reranking & Attribute Gatekeeper):**
     - Sử dụng mô hình **Cross-Encoder (`BAAI/bge-reranker-base`)** chấm điểm tương quan ngữ cảnh trực tiếp giữa câu truy vấn và mô tả tự nhiên.
     - **Bộ kiểm định `is_attribute_compatible`:** Đối chiếu thuộc tính mục tiêu từ câu hỏi với các trường có cấu trúc của track. Nếu người dùng tìm "áo trắng" mà đối tượng có `upper_clothing.colors = ['black']`, track sẽ bị loại bỏ hoàn toàn, ngăn chặn việc gợi ý sai do rò rỉ token phụ (ví dụ: người đi giày trắng hoặc đi cùng người áo trắng).

---

## 4. Luồng Dữ Liệu Toàn Trình (End-to-End Sequence Diagram)

Sơ đồ trình tự dưới đây minh họa luồng xử lý hoàn chỉnh từ khi người dùng nhập câu hỏi trên giao diện đến khi video được tua đến chính xác bằng chứng đối tượng:

```mermaid
sequenceDiagram
    autonumber
    actor Operator as Người Vận Hành (Operator)
    participant UI as CamSearch Web UI (React)
    participant API as FastAPI Backend (/api/v1/chat)
    participant Agent as LangGraph Agent
    participant LLM as Gemini 3.8 Flash (9Router)
    participant Qdrant as Qdrant Hybrid Search
    participant Media as Video Storage & Player

    Operator->>UI: 1. Nhập "tìm người mặc áo trắng" & Chọn Camera Scope (Tất cả / Cụ thể)
    UI->>API: 2. POST /api/v1/chat {message: "...", camera_ids: ["test_cam_001", ...]}
    API->>Agent: 3. ainvoke(AgentState)

    rect rgb(240, 248, 255)
        Note over Agent, LLM: Giai đoạn 1: Phân tích Ý định (analyze_node)
        Agent->>LLM: Gửi Prompt trích xuất thuộc tính (timeout: 15.0s)
        LLM-->>Agent: Trả JSON {query_intent: {upper_clothing: "white"}, search_query: "..."}
        Note over Agent: Nếu LLM chậm > 15s, tự động kích hoạt parse_query_intent regex
    end

    rect rgb(255, 250, 240)
        Note over Agent, Qdrant: Giai đoạn 2: Truy vấn Lai Đa Phương Thức (search_node)
        Agent->>Qdrant: hybrid_search(query, camera_ids, filter_attributes)
        Qdrant->>Qdrant: Lọc MatchAny(camera_ids) & Payload thuộc tính
        Qdrant->>Qdrant: Trích xuất BM25 Sparse + Multilingual Dense Vectors
        Qdrant->>Qdrant: Hợp nhất điểm RRF (Reciprocal Rank Fusion)
        Qdrant->>Qdrant: Tái chấm điểm bằng Cross-Encoder (bge-reranker-base)
        Qdrant->>Qdrant: Lọc qua bộ kiểm tra nghiêm ngặt is_attribute_compatible
        Qdrant-->>Agent: Trả về danh sách SearchResultItem (tracks, bbox, thời gian)
    end

    rect rgb(240, 255, 240)
        Note over Agent, LLM: Giai đoạn 3: Tổng hợp Phản hồi (respond_node)
        Agent->>LLM: Gửi kết quả & yêu cầu tổng hợp báo cáo bằng chứng
        alt LLM phản hồi thành công
            LLM-->>Agent: Trả về đoạn tổng hợp tiếng Việt trang trọng, chuẩn xác tên Camera
        else LLM quá thời gian hoặc lỗi
            Agent->>Agent: Kích hoạt _format_fallback_response (tự sinh markdown chuẩn)
        end
    end

    Agent-->>API: 4. Trả về {response, analysis, matches}
    API-->>UI: 5. ChatResponse JSON (kèm danh sách track matches)
    UI->>Operator: 6. Hiển thị tin nhắn AI và các thẻ kết quả video
    Operator->>UI: 7. Bấm vào thẻ kết quả
    UI->>Media: 8. Tải video camera tương ứng và tua đến start_ms / 1000
    Media-->>UI: 9. Phát video tại đúng phân cảnh và vẽ Bounding Box bao quanh đối tượng
```

---

## 5. Kiến Trúc Triển Khai (Deployment Architecture)

### 5.1. Mô hình Triển Khai Container & Đa Tiến Trình (Multi-Service Architecture)

```mermaid
graph TB
    subgraph Host["Môi Trường Máy Chủ Giám Sát (Linux / Ubuntu 22.04 LTS)"]
        subgraph DockerCompose["Docker Compose / Local Daemons"]
            BackendContainer["Backend Container (FastAPI / Uvicorn)<br/>Port: 8000"]
            FrontendContainer["Frontend Dev Server / Nginx (React + Vite)<br/>Port: 5173"]
            QdrantEmbedded["Qdrant Local Engine (Embedded File Storage)<br/>Path: data/index/qdrant"]
        end

        subgraph LocalAIServices["Cụm Dịch Vụ AI Phụ Trợ (Local AI Inference)"]
            Proxy9Router["9Router LLM Proxy (Gemini 3.8 Flash)<br/>Port: 20128"]
            LMStudio["LM Studio (Qwen3-VL-4B VLM)<br/>Port: 1234"]
        end

        subgraph DataVolumes["Ổ Đĩa Dữ Liệu (Persistent Volumes)"]
            VolVideo["data/workspace/assets (Video lưu trữ)"]
            VolTracking["data/tracking (BBox & Frames crop)"]
            VolAttributes["data/attributes (JSON Schema 1.0)"]
            VolLibrary["data/index/search_ui/workspace/library.json"]
        end
    end

    ClientBrowser["Trình Duyệt Người Vận Hành (Chrome / Firefox / Edge)"] -->|Port 5173| FrontendContainer
    FrontendContainer -->|REST API Port 8000| BackendContainer
    BackendContainer -->|Embedded Lock| QdrantEmbedded
    BackendContainer -->|HTTP Proxy Port 20128| Proxy9Router
    BackendContainer --> StorageRW[Đọc/Ghi Dữ Liệu]
    StorageRW --> DataVolumes

    LMStudio -.->|Trích xuất ngoại hình| VolAttributes
    BackendContainer -.->|Phát video tĩnh| VolVideo
```

### 5.2. Bảng Danh Mục Cổng Dịch Vụ (Service Port Mapping)

| Tên Dịch Vụ | Công Nghệ | Cổng (Port) | Chức Năng Cốt Lõi |
|---|---|---|---|
| **Backend API** | FastAPI / Uvicorn | `8000` | Xử lý logic tìm kiếm, quản lý video và vận hành LangGraph Agent |
| **Frontend UI** | Vite / Nginx | `5173` | Giao diện tương tác điều hành camera của người dùng |
| **VLM Service** | LM Studio / Kaggle Cloudflare Tunnel | `1234` | Máy chủ suy luận mô hình ngôn ngữ thị giác Qwen3-VL-4B |
| **LLM Proxy** | 9Router / OpenAI-compatible | `20128` | Proxy chuyển tiếp và cân bằng tải yêu cầu Gemini 3.8 Flash |
| **Vector DB** | Qdrant Local Engine | Embedded | Lưu trữ vector nhúng đặc trưng và siêu dữ liệu thuộc tính (`person_tracks`) |

### 5.3. Yêu Cầu Phần Cứng Khuyến Nghị
- **Bộ vi xử lý (CPU):** Intel Core i5/i7 thế hệ 11 trở lên hoặc AMD Ryzen 5/7 (tối thiểu 6 nhân, 12 luồng).
- **Bộ nhớ trong (RAM):** Tối thiểu 16GB RAM.
- **Card đồ họa (GPU):** NVIDIA GeForce RTX 3050 Laptop (4GB - 6GB VRAM) hoặc cao hơn, hỗ trợ CUDA 12.x để chạy YOLOv8n đạt ~138 FPS và tăng tốc mô hình VLM / Embedding.
- **Hệ điều hành:** Linux (Ubuntu 22.04 / 24.04 LTS) hoặc Windows 11 với WSL2.

---

## 6. Bảo Mật & Kiểm Soát Rủi Ro (Security & Safeguards)

1. **Bảo mật Thông tin Xác thực (Secret Management):** Toàn bộ API Key, URL máy chủ suy luận được nạp thông qua tệp cấu hình môi trường `.env`, được kiểm soát nghiêm ngặt trong `.gitignore` và không bao giờ commit lên kho mã nguồn công khai.
2. **Xác thực Kiểu Dữ liệu Nghiêm Ngặt (Strict Schema Validation):** Mọi dữ liệu đầu vào và đầu ra đều được kiểm tra tính hợp lệ qua Pydantic v2 Models (`ChatRequest`, `SearchQuery`, `SearchResponse`), loại trừ nguy cơ tấn công dữ liệu đầu vào không hợp lệ hoặc Injection.
3. **Cơ chế Chống Nghẽn Tài Nguyên (Fault Tolerance & Timeout Protection):**
   - Giới hạn thời gian chờ LLM tối đa **15.0 giây** (với 1 lần thử lại an toàn). Khi mạng chập chờn hoặc máy chủ proxy phản hồi chậm, hệ thống tự động ngắt kết nối và chuyển sang bộ phân tích dự phòng Regex cùng hàm tổng hợp `_format_fallback_response`, đảm bảo trải nghiệm người dùng luôn mượt mà.
   - Quản lý tranh chấp tệp tin thư viện qua thư viện `portalocker` nhằm chống hiện tượng Race Condition khi ghi đồng thời vào kho dữ liệu catalog.
4. **Phòng Ngừa Ảo Giác Thuộc Tính (Anti-Hallucination Guardrails):**
   - Thuật toán `is_attribute_compatible` đóng vai trò là chốt chặn an toàn: nếu đối tượng không trùng khớp thuộc tính màu sắc quần áo trọng yếu, đối tượng đó sẽ bị loại khỏi danh sách ngay lập tức, ngăn ngừa LLM suy diễn hoặc gợi ý sai lệch.

---

## 7. Bảng Quyết Định Kỹ Thuật (Design Decisions Table)

| Hạng mục thiết kế | Công nghệ lựa chọn | Lý do kỹ thuật & Lợi ích kiến trúc |
|---|---|---|
| **Web API Framework** | **FastAPI (Python)** | Xử lý bất đồng bộ (`asyncio`) tối ưu hiệu năng I/O, tự động tạo tài liệu OpenAPI, tương thích tự nhiên với toàn bộ hệ sinh thái AI/ML Python. |
| **Agent Framework** | **LangGraph** | Cung cấp mô hình trạng thái hữu hạn (`StateGraph`) minh bạch, dễ dàng kiểm soát luồng rẽ nhánh có điều kiện (`should_continue`) và thiết lập cơ chế fallback an toàn hơn các mô hình hộp đen ReAct truyền thống. |
| **Vector Database** | **Qdrant** | Hỗ trợ tìm kiếm lai tự nhiên (Sparse BM25 + Dense Vectors) cùng bộ lọc siêu dữ liệu có cấu trúc phong phú (`MatchValue`, `MatchAny`) trong cùng một engine cục bộ gọn nhẹ (`person_tracks`). |
| **Dense Embedding** | **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** | Kích thước nhẹ (384 chiều), tối ưu hóa đặc biệt cho ngữ cảnh đa ngôn ngữ (tiếng Việt và tiếng Anh), tốc độ mã hóa cực nhanh trên CPU/GPU. |
| **Reranking Model** | **`BAAI/bge-reranker-base`** | Chấm điểm tương quan chéo giữa câu truy vấn và mô tả tự nhiên, cho độ chính xác cao vượt trội so với tìm kiếm khoảng cách vector thuần túy. |
| **Object Tracking** | **YOLOv8n + ByteTrack** | Tốc độ xử lý bám vết đối tượng siêu nhanh (~138 FPS), đảm bảo khả năng xử lý nhiều luồng camera đồng thời mà không nghẽn tài nguyên. |
| **VLM Model** | **Qwen3-VL-4B-Instruct** | Khả năng đọc hiểu chi tiết quần áo và màu sắc xuất sắc, kích thước 4B vừa vặn để chạy trên GPU tầm trung (hoặc Kaggle free tier) mà không bị tràn bộ nhớ VRAM (OOM). |
| **Frontend Framework** | **React 18 + Vite** | Tốc độ đóng gói và khởi động cực nhanh (< 500ms), tương tác thời gian thực nhạy bén, kiểm soát DOM video chính xác. |
