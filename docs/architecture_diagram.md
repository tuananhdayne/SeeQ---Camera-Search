# Kiến Trúc Hệ Thống (Architecture Diagram) — Dự Án P-002: CamSearch

> Tài liệu sơ đồ kiến trúc hệ thống phục vụ đánh giá Deliverable #3 (Hệ thống giám sát và tìm kiếm người thông minh đa camera).

---

## 1. Sơ Đồ Tổng Quan Hệ Thống (System Overview Diagram)

```mermaid
graph TB
    subgraph ClientLayer["Lớp Giao Diện Điều Hành (Frontend: React 18 + Vite)"]
        UI["CamSearch Web UI"]
        ChatBox["Khung Chat AI Agent & Rule Filter"]
        CameraScope["Bộ chọn Camera Scope (Tất cả / Từng camera)"]
        VideoSeek["Trình phát Video & Tua Bằng chứng"]
        BBoxView["Khung hiển thị Bounding Box & Frame Crops"]
    end

    subgraph APILayer["Lớp Dịch Vụ API Backend (FastAPI + Pydantic v2)"]
        ChatAPI["POST /api/v1/chat"]
        SearchAPI["POST /api/v1/search"]
        WorkspaceAPI["/api/v1/workspace/* (Catalog, Assets, Reindex)"]
    end

    subgraph AgentLayer["Lớp Tác Tử Điều Phối Thông Minh (LangGraph StateGraph)"]
        AnalyzeNode["1. analyze_node (Trích xuất Thuộc tính & Intent)"]
        DecisionErr{"should_continue (Kiểm tra lỗi?)"}
        SearchNode["2. search_node (Ánh xạ Camera & Lọc Metadata)"]
        RespondNode["3. respond_node (Tổng hợp Báo cáo tiếng Việt & Fallback)"]
        LLMService["Gemini 3.8 Flash (qua 9Router / OpenAI Proxy)"]
        SearchTool["Search Tool (search_person_tracks)"]
    end

    subgraph VisionPipeline["Lớp Thị Giác Máy Tính (YOLOv8 + ByteTrack + VLM)"]
        RawVideo["Video Giám sát (.mp4, .avi)"]
        YOLOTrack["YOLOv8n + ByteTrack (~138 FPS)"]
        Keyframes["Bộ lọc 2-3 Frame đại diện sắc nét"]
        VLMModel["VLM Qwen3-VL-4B (LM Studio / Kaggle Tunnel)"]
        AttributesData["Attributes JSON (demo, street, workspace)"]
    end

    subgraph DataLayer["Lớp Cơ Sở Dữ Liệu Vector (Qdrant Hybrid Search)"]
        QdrantEngine["Qdrant Local Engine (person_tracks)"]
        SparseBM25["Sparse Vector (BM25 Tokenizer)"]
        DenseBGE["Dense Embedding (paraphrase-multilingual-MiniLM-L12-v2 - 384d)"]
        Reranker["Cross-Encoder Reranker (BAAI/bge-reranker-base)"]
        LocalStorage["Lưu trữ Tệp Cục bộ (data/tracking, data/workspace, library.json)"]
    end

    %% Client -> Backend
    UI -->|HTTP POST| ChatAPI
    UI -->|HTTP POST| SearchAPI
    UI -->|HTTP GET/POST| WorkspaceAPI
    ChatBox -.-> CameraScope
    UI -.-> VideoSeek
    VideoSeek -.-> BBoxView

    %% Backend -> Agent
    ChatAPI --> AnalyzeNode
    SearchAPI --> SearchTool
    WorkspaceAPI --> LocalStorage

    %% LangGraph Flow
    AnalyzeNode --> LLMService
    AnalyzeNode --> DecisionErr
    DecisionErr -->|Có lỗi| RespondNode
    DecisionErr -->|Hợp lệ| SearchNode
    SearchNode --> SearchTool
    SearchTool --> QdrantEngine
    SearchNode --> RespondNode
    RespondNode --> LLMService
    RespondNode --> ChatAPI

    %% Vision Pipeline
    RawVideo --> YOLOTrack
    YOLOTrack --> Keyframes
    Keyframes --> VLMModel
    VLMModel --> AttributesData
    AttributesData --> QdrantEngine

    %% Vector Database Engine
    QdrantEngine <--> SparseBM25
    QdrantEngine <--> DenseBGE
    QdrantEngine <--> Reranker
    QdrantEngine -.-> LocalStorage
```

---

## 2. Sơ Đồ Chi Tiết Luồng Tác Tử LangGraph (Agent State Machine)

```mermaid
graph TD
    UserQuery(["Người dùng gửi câu hỏi & Camera Scope"]) --> Node1

    subgraph LangGraph["LangGraph StateGraph Workflow"]
        Node1["1. analyze_node<br/>- Bóc tách thuộc tính: upper, lower, hat, bag<br/>- Nhận diện camera location<br/>- Gemini 3.8 Flash (timeout: 15s) + Regex Fallback"]
        CheckErr{"Kiểm tra lỗi<br/>(state.error?)"}
        Node2["2. search_node<br/>- Ánh xạ UUID / Tên sang Camera ID<br/>- Gọi search_person_tracks<br/>- Đối soát nghiêm ngặt màu sắc"]
        Node3["3. respond_node<br/>- Tổng hợp báo cáo an ninh tiếng Việt<br/>- Khẳng định trung thực nếu không tìm thấy<br/>- Chống rò rỉ thuộc tính (Anti-Hallucination)"]

        Node1 --> CheckErr
        CheckErr -->|Gặp lỗi| Node3
        CheckErr -->|Hợp lệ| Node2
        Node2 --> Node3
    end

    Node2 -.-> Tool[("Qdrant Hybrid Search<br/>BM25 + Dense + Reranker")]
    Node3 --> FinalResponse(["Trả về câu trả lời & Danh sách Card video"])
```

---

## 3. Sơ Đồ Trình Tự Tương Tác Người Dùng (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User as Người Vận Hành
    participant Web as Giao Diện CamSearch (React)
    participant API as Backend FastAPI (/api/v1/chat)
    participant Agent as LangGraph Agent
    participant DB as Qdrant Vector Engine
    participant Video as Video Storage & Player

    User->>Web: Nhập "tìm người mặc áo trắng" + Chọn Camera Scope
    Web->>API: POST /api/v1/chat {message, camera_ids}
    API->>Agent: ainvoke(AgentState)
    Agent->>Agent: analyze_node (Bóc tách ý định & thuộc tính ngoại hình)
    Agent->>DB: hybrid_search(query, camera_ids, filter_attributes)
    DB->>DB: Lọc MatchAny(camera_ids) & Kiểm định is_attribute_compatible
    DB-->>Agent: Trả về danh sách tracks & bounding boxes
    Agent->>Agent: respond_node (Tổng hợp văn bản tiếng Việt trang trọng)
    Agent-->>API: Trả về kết quả hoàn chỉnh
    API-->>Web: ChatResponse (response text + track matches)
    Web->>User: Hiển thị câu trả lời AI & Thẻ kết quả video
    User->>Web: Nhấp vào thẻ đối tượng
    Web->>Video: Tải video camera & tua đến start_ms / 1000
    Video-->>Web: Phát phân cảnh và vẽ khung Bounding Box bao quanh đối tượng
```

---

## 4. Bảng Tra Cứu Công Nghệ & Thành Phần

| Thành phần | Công nghệ chính | Chi tiết thông số |
|---|---|---|
| **Frontend** | React 18, TypeScript, Vite | Dark Mode, HLS.js video playback, Canvas bounding box |
| **Backend** | FastAPI, Uvicorn, Pydantic v2 | Python 3.11+, RESTful API bất đồng bộ |
| **AI Agent** | LangGraph, Gemini 3.8 Flash | `StateGraph`, OpenAI-compatible proxy (port 20128), timeout 15s |
| **Vector DB** | Qdrant Local Embedded | Collection `person_tracks`, RRF Fusion, Payload hard filter |
| **Dense Embed** | paraphrase-multilingual-MiniLM-L12-v2 | 384 dimensions, tối ưu hóa song ngữ Anh - Việt |
| **Sparse Embed**| BM25 Tokenizer | Trích xuất term-frequency cho từ khóa thuộc tính |
| **Reranker** | BAAI/bge-reranker-base | Cross-Encoder chấm điểm tương quan cặp câu truy vấn |
| **Tracking** | YOLOv8n, ByteTrack | ~138 FPS trên NVIDIA RTX 3050 Laptop GPU |
| **VLM** | Qwen3-VL-4B-Instruct | Cục bộ LM Studio (port 1234) hoặc Kaggle GPU Tunnel |
