# CamSearch (P-002) — Hệ Thống Giám Sát An Ninh & Truy Vấn Tìm Kiếm Người Thông Minh Đa Camera

> **Multi-Camera Intelligent Person Search & Re-ID System**  
> *Hệ thống AI Agent kết hợp Computer Vision & Vision-Language Model (VLM) cho phép điều tra viên và nhân viên an ninh truy vấn tìm kiếm đối tượng người theo mô tả ngôn ngữ tự nhiên tiếng Việt, tự động tua đến đúng thời điểm xuất hiện và vẽ bounding box bám sát chuyển động theo thời gian thực trên hệ thống camera giám sát.*

---

## 1. Vấn Đề (Problem) & Giải Pháp (Solution)

### Vấn đề thực tế (Pain Points)
* **Tốn thời gian tra cứu thủ công:** Khi xảy ra sự cố an ninh hoặc thất lạc tài sản, nhân viên vận hành phải tua lại hàng chục giờ video từ nhiều góc camera khác nhau, trung bình mất 45–90 phút cho mỗi sự vụ.
* **Góc nhìn camera biến thiên:** Màu sắc ánh sáng, góc nghiêng của camera giám sát (cầu thang, cửa trước, cửa sau) dễ gây nhầm lẫn khi đối soát bằng mắt thường.
* **Hệ thống giám sát truyền thống thiếu trí tuệ nhân tạo:** Các hệ thống NVR/VMS hiện tại chỉ hỗ trợ lọc theo mốc giờ thô sơ, hoàn toàn không có khả năng hiểu các câu lệnh ngôn ngữ tự nhiên như *"Tìm người mặc áo thun xanh dương đeo balo qua cửa sau lúc sáng nay"*.

### Giải pháp của CamSearch
* **AI Agent Điều Phối Ngôn Ngữ Tự Nhiên (Gemini 3.8 Flash / LangGraph):** Tự động phân tích câu lệnh tiếng Việt tự nhiên của người dùng, bóc tách chính xác các thuộc tính mục tiêu (màu áo, quần, mũ, túi xách, balo) và tự động nhận diện khóa camera liên quan.
* **Thị giác máy tính & VLM Pipeline:** Sử dụng **YOLOv8n + ByteTrack** để phát hiện và theo dõi liên tục đối tượng; trích xuất các khung hình chất lượng cao và đưa qua **Qwen3-VL / Qwen2.5-VL** để gán nhãn thuộc tính thị giác chuẩn hóa (Schema 1.0).
* **Tìm kiếm hỗn hợp tốc độ cao (Hybrid Vector Search):** Lưu trữ và lập chỉ mục đa tầng trên **Qdrant Vector Database**, kết hợp giữa Dense Vector (`paraphrase-multilingual-MiniLM-L12-v2`), Sparse Lexical (`BM25 CRC32`) thông qua thuật toán gộp **RRF (Reciprocal Rank Fusion)** và Cross-Encoder Reranker (`BAAI/bge-reranker`).
* **Trình phát bằng chứng thông minh (Real-time Evidence Player):** Khi bấm vào kết quả tìm kiếm, video tự động tua ngay lập tức đến giây phát hiện người đó và vẽ khung viền (Bounding Box) bám sát từng bước di chuyển của đối tượng trong không gian.

---

## 2. Kiến Trúc Hệ Thống (System Architecture)

```mermaid
graph TD
    subgraph DataIngestion ["1. Video Ingestion & Tracking"]
        VideoRaw["Video Giám Sát (MP4/AVI)"] --> YOLO["YOLOv8n + ByteTrack"]
        YOLO --> Tracks["Tracking BBoxes & Frames"]
        Tracks --> CropSelector["Chọn Frame Đại Diện (Laplacian Sharpness)"]
    end

    subgraph VLMAttributes ["2. VLM Attribute Extraction"]
        CropSelector --> ContactSheet["Ảnh Ghép Dải Ngang (Composite)"]
        ContactSheet --> VLM["Qwen-VL (Qwen3-VL-4B)"]
        VLM --> AttrJSON["Thuộc Tính Ngoại Hình (Schema 1.0)"]
    end

    subgraph IndexingRetrieval ["3. Vector Indexing & Hybrid Search"]
        AttrJSON --> Embedding["Dense Encoder (MiniLM-L12)"]
        AttrJSON --> BM25["Sparse BM25 Indexer"]
        Embedding --> Qdrant[("Qdrant Vector DB")]
        BM25 --> Qdrant
    end

    subgraph AgentUI ["4. AI Agent & Web Interface"]
        UserQuery["Người Dùng Nhập Câu Lệnh Tiếng Việt"] --> Agent["CamSearch AI Agent (Gemini / LangGraph)"]
        Agent --> IntentParser["Bóc Tách Intent & Scope Camera"]
        IntentParser --> Qdrant
        Qdrant --> Reranker["Cross-Encoder Reranker (BGE-M3)"]
        Reranker --> Results["Top Matches"]
        Results --> EvidencePlayer["Trình Phát Video Bám Target Realtime"]
    end
```

---

## 3. Công Nghệ Sử Dụng (Tech Stack)

| Thành phần | Công nghệ / Thư viện | Mô tả vai trò |
|---|---|---|
| **AI Agent** | LangGraph, Google Gemini 3.8 Flash | Điều phối hội thoại, suy luận ngữ nghĩa câu truy vấn tiếng Việt |
| **Vision-Language Model** | Qwen3-VL-4B-Instruct / Qwen2.5-VL-3B | Bóc tách thuộc tính trang phục, màu sắc, phụ kiện từ ảnh crop |
| **Object Detection & Tracking** | Ultralytics YOLOv8n, ByteTrack | Phát hiện người, theo dõi liên tục (`track_id`) và lưu tọa độ bbox |
| **Vector Store & Retrieval** | Qdrant, BM25 Okapi, BAAI/bge-reranker | Tìm kiếm ngữ nghĩa đa chiều kết hợp xếp hạng chính xác |
| **Backend API** | FastAPI, Pydantic v2, OpenCV, FFmpeg | Cung cấp RESTful API, trích xuất frame và phát video H.264 |
| **Frontend UI** | React 18, Vite, TypeScript | Giao diện điều khiển giám sát camera trực quan, Live Grid NxN |

---

## 4. Hướng Dẫn Cài Đặt (Setup Instructions)

### 4.1. Yêu cầu tiên quyết (Prerequisites)
* **Hệ điều hành:** Linux (Ubuntu 20.04/22.04+ khuyến nghị), macOS, hoặc Windows WSL2.
* **Python:** Phiên bản `>= 3.10` (khuyến nghị Python 3.11).
* **Node.js:** Phiên bản `>= 18.0.0` (khuyến nghị Node 20 LTS) kèm `npm`.
* **FFmpeg:** Cần cài đặt sẵn `ffmpeg` và `ffprobe` trong PATH hệ thống:
  ```bash
  # Trên Ubuntu / Debian:
  sudo apt update && sudo apt install -y ffmpeg

  # Trên macOS (Homebrew):
  brew install ffmpeg

  # Trên Windows (PowerShell với Winget / Chocolatey):
  winget install Gyan.FFmpeg
  ```

---

### 4.2. Cài đặt Backend (FastAPI + Python)

1. **Clone repository và di chuyển vào thư mục dự án:**
   ```bash
   git clone https://github.com/AI20K-Build-Phase-Cohort-4/P-002.git
   cd P-002
   ```

2. **Khởi tạo và kích hoạt môi trường ảo Python:**
   ```bash
   # Linux / macOS:
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell):
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Cài đặt các gói phụ thuộc:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

### 4.3. Cài đặt Frontend (React + Vite + TypeScript)

```bash
cd src/agents/frontend
npm install
cd ../../..
```

---

## 5. Cấu Hình Biến Môi Trường (Environment Variables)

Tạo file cấu hình môi trường `.env` từ file mẫu:
```bash
cp .env.example .env
```

### Bảng tra cứu chi tiết các biến môi trường trong `.env`:

| Tên biến | Kiểu dữ liệu | Giá trị mặc định | Giải thích chi tiết & Hướng dẫn |
|---|:---:|---|---|
| `OPENAI_BASE_URL` | String | `http://localhost:20128/v1` | URL endpoint của AI Gateway (9Router hoặc LM Studio/Ollama) tương thích OpenAI API |
| `OPENAI_API_KEY` | String | `sk-your-key-here` | Khóa API xác thực (nếu dùng 9Router local có thể điền bất kỳ chuỗi nào) |
| `MODEL_NAME` | String | `ag/gemini-3.8-flash` | Định danh mô hình LLM dùng cho AI Agent xử lý câu hỏi tự nhiên |
| `GEMINI_API_KEY` | String | *(trống)* | Khóa Google Gemini API chính thức (dùng trực tiếp không qua gateway) |
| `VLM_ENDPOINT_URL` | String | `http://localhost:1234/v1/chat/completions` | HTTP Endpoint của mô hình Vision-Language (LM Studio hoặc server /predict) |
| `VLM_MODEL` | String | `qwen/qwen3-vl-4b` | Tên mô hình VLM chạy suy luận thuộc tính thị giác |
| `VLM_API_TYPE` | String | `openai` | Kiểu giao thức gọi VLM: `openai` (Chat Completion) hoặc `predict` (FastAPI custom) |
| `APP_ENV` | String | `development` | Môi trường ứng dụng: `development` hoặc `production` |
| `APP_HOST` | String | `0.0.0.0` | Địa chỉ mạng lắng nghe của Backend FastAPI |
| `APP_PORT` | Integer | `8000` | Cổng dịch vụ của Backend |
| `CORS_ORIGINS` | String | `http://localhost:5173,http://127.0.0.1:5173` | Danh sách domain frontend được phép gửi request API (phân cách bằng dấu phẩy) |
| `QDRANT_PATH` | String | `./data/index/qdrant` | Đường dẫn thư mục lưu trữ cơ sở dữ liệu Vector Qdrant trên đĩa cục bộ |
| `LOG_LEVEL` | String | `INFO` | Mức độ log hệ thống: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

---

## 6. Khởi Chạy Ứng Dụng (Running the Application)

Hệ thống bao gồm 2 tiến trình độc lập hoạt động song song:

### Bước 1: Khởi chạy Backend FastAPI
Mở Terminal 1 (đảm bảo đã kích hoạt `.venv`):
```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```
* **API Documentation (Swagger UI):** [`http://localhost:8000/docs`](http://localhost:8000/docs)
* **Kiểm tra trạng thái hệ thống:** [`http://localhost:8000/health`](http://localhost:8000/health) *(trả về `{"status":"ok"}`)*

### Bước 2: Khởi chạy Frontend React
Mở Terminal 2:
```bash
cd src/agents/frontend
npm run dev
```
* **Giao diện Giám Sát CamSearch:** Truy cập ngay tại **`http://localhost:5173`**

---

## 7. Các Câu Truy Vấn Mẫu (Sample Queries) & Kịch Bản Thử Nghiệm

Hệ thống hỗ trợ 2 chế độ tìm kiếm: **🤖 AI Agent (Gemini)** cho ngôn ngữ tự nhiên và **🔍 Bộ lọc quy chuẩn (Filter)** cho điều tra kỹ thuật.

### 7.1. Bảng câu truy vấn mẫu theo từng nhóm nghiệp vụ:

| Nhóm nghiệp vụ | Câu lệnh truy vấn mẫu (Tiếng Việt) | AI Agent phân tích & bóc tách thuộc tính |
|---|---|---|
| **Màu sắc & Loại trang phục** | `"Tìm người mặc áo thun xanh dương quần đen"` | `upper_clothing: blue`, `lower_clothing: black` |
| | `"Tìm người mặc áo đen quần xanh"` | `upper_clothing: black`, `lower_clothing: blue` |
| | `"Người mặc áo trắng quần dài sẫm màu"` | `upper_clothing: white`, `lower_clothing: dark/black` |
| | `"Tìm người mặc áo xám"` | `upper_clothing: grey` |
| **Phụ kiện & Đồ dùng** | `"Tìm người đeo balo"` | `backpack: true` |
| | `"Người đội mũ và mang túi xách"` | `hat: true`, `handbag: true` |
| | `"Người mặc áo xanh lá đeo balo tối màu"` | `upper_clothing: green`, `backpack: true` |
| **Kết hợp vị trí Camera** | `"Tìm người mặc áo đen ở cầu thang"` | `upper_clothing: black`, Khóa camera: `Cam01` (Cầu thang) |
| | `"Người áo trắng xuất hiện ở cửa trước"` | `upper_clothing: white`, Khóa camera: `Cam02` (Cửa trước) |
| | `"Người đeo balo đi qua khu vực cửa sau"` | `backpack: true`, Khóa camera: `Cam03` (Cửa sau) |
| **Truy vấn loại trừ / Phủ định** | `"Tìm người không đội mũ mặc áo xanh"` | `hat: false`, `upper_clothing: blue/green` |
| | `"Người mặc áo thun không đeo balo"` | `backpack: false`, `upper_clothing: present` |

---

### 7.2. Trải nghiệm kết quả tìm kiếm trên giao diện:

1. **Thẻ kết quả trực quan (Evidence Card):**
   * Hiển thị ảnh chụp toàn thân duy nhất của đối tượng mục tiêu (không lẫn người xung quanh, không cắt cụt thân người).
   * Ghi rõ tên Camera (`Cam01`, `Cam04`,...), mã định danh (`Cam04_track_0080`), khoảng thời gian xuất hiện (ví dụ: `9.1s - 10.6s`) và độ khớp điểm số (Score).
2. **Cửa sổ Bằng chứng & Phát lại video thông minh (Evidence Modal):**
   * **Tab Ảnh bằng chứng:** Hiển thị ảnh chụp crop đối tượng, ảnh toàn khung góc rộng với hộp giới hạn (Bounding Box) vàng/cyan nổi bật, kèm đoạn mô tả chi tiết in đậm rõ nét.
   * **Tab Video phát lại:** Trình phát video tự động tải đúng video nguồn, tua ngay lập tức đến giây phát hiện đối tượng và hiển thị khung bám đuôi theo thời gian thực (Real-time tracking).

---

## 8. Cấu Trúc Thư Mục Dự Án (Project Structure)

```text
P-002/
├── data/                               # Dữ liệu phục vụ kiểm thử và vận hành
│   ├── attributes/                     # Metadata thuộc tính đối tượng gán nhãn bởi VLM
│   │   ├── workspace_attributes.auto.json
│   │   ├── street_attributes.auto.json
│   │   └── demo_attributes.auto.json
│   ├── index/                          # Chỉ mục cơ sở dữ liệu và fixtures
│   │   ├── qdrant/                     # Vector Database Qdrant (SQLite storage)
│   │   └── search_ui/workspace/        # Video workspace, thư mục originals và playback
│   ├── processed/demo/videos/          # Video mẫu demo định dạng chuẩn
│   └── tracking/workspace_3videos/     # Thư mục lưu trữ ảnh crop đối tượng theo từng Camera
├── docs/                               # Tài liệu hướng dẫn kiến trúc & thiết kế
│   ├── architecture_diagram.md         # Sơ đồ kiến trúc toàn trình
│   └── CAMSEARCH_GUIDE.md              # Đặc tả chi tiết 4 module
├── scripts/                            # Các script tiện ích vận hành & kiểm thử
│   ├── chat_cli.py                     # Giao diện CLI tra cứu nhanh trong terminal
│   └── index_qdrant.py                 # Script nạp vector embedding vào Qdrant
├── src/                                # Mã nguồn chính của hệ thống CamSearch
│   ├── agents/                         # Tầng AI Agent điều phối (LangGraph & Gemini)
│   │   ├── frontend/                   # Ứng dụng Web React (Vite + TypeScript)
│   │   ├── search_graph.py             # Đồ thị xử lý hội thoại LangGraph
│   │   ├── search_parser.py            # Bộ phân tích trích xuất thực thể & ý định
│   │   └── tools/search_tool.py        # Tool tìm kiếm dữ liệu tích hợp vào Agent
│   ├── api/                            # Tầng RESTful API (FastAPI)
│   │   ├── app.py                      # Khởi tạo FastAPI Application
│   │   ├── search_routes.py            # API tìm kiếm, media stream và trích xuất ảnh
│   │   └── workspace_routes.py         # API upload video và nạp dữ liệu workspace
│   ├── attributes/                     # Module gán nhãn thuộc tính VLM (Qwen3-VL)
│   │   ├── vlm_demo.py                 # Ghép ảnh composite và gọi suy luận VLM
│   │   └── vlm_config.json             # Cấu hình các profile VLM endpoint
│   ├── services/search/                # Nghiệp vụ tìm kiếm, lập chỉ mục và xếp hạng
│   │   ├── auto_ingest_service.py      # Tự động tracking, trích xuất VLM và nạp Qdrant
│   │   ├── qdrant_service.py           # Quản lý kết nối và truy vấn Qdrant Vector DB
│   │   └── workspace_repository.py     # Quản lý kho video và ánh xạ camera
│   ├── tracking/                       # Module thị giác máy tính
│   │   ├── YOLOv8_ByteTrack.py         # Pipeline bám vết đối tượng thời gian thực
│   │   ├── select_frames.py            # Thuật toán chọn khung hình sắc nét tối ưu
│   │   └── yolov8n.pt                  # Trọng số mô hình nhận diện người YOLOv8
│   ├── config.py                       # Quản lý cấu hình Settings Pydantic
│   └── main.py                         # Điểm khởi chạy chính của Backend
├── tests/                              # Bộ kiểm thử tự động (Unit Tests & Integration Tests)
├── .env.example                        # File mẫu khai báo biến môi trường
├── requirements.txt                    # Danh sách thư viện Python phụ thuộc
└── README_T002.md                      # Hướng dẫn kỹ thuật và vận hành chuẩn CamSearch
```

---

## 9. Danh Sách API Endpoints Chính

| Phương thức | Đường dẫn API | Mô tả chức năng |
|:---:|---|---|
| `GET` | `/health` | Kiểm tra trạng thái hoạt động của hệ thống Backend |
| `POST` | `/api/v1/search/interpret` | AI Agent phân tích câu lệnh tiếng Việt thành bộ lọc JSON có cấu trúc |
| `POST` | `/api/v1/search/query` | Thực thi tìm kiếm đối tượng người theo thuộc tính và phạm vi camera |
| `GET` | `/api/v1/search/catalog` | Liệt kê danh sách các Camera, Video và tính năng tìm kiếm khả dụng |
| `GET` | `/api/v1/search/cameras/{cam_id}/videos/{vid}/media` | Phát luồng video giám sát chuẩn H.264 MP4 cho trình duyệt |
| `GET` | `/api/v1/search/cameras/{cam_id}/videos/{vid}/runs/{run}/tracks/{tid}/samples/{sid}/media` | Cung cấp ảnh crop đối tượng đơn lẻ hoặc ảnh toàn cảnh kèm bounding box |
| `GET` | `/api/v1/search/tracks/{track_id}/boxes` | Lấy danh sách toàn bộ tọa độ bounding box chuyển động theo từng mili-giây |
| `POST` | `/api/v1/workspace/assets` | Upload video camera mới và tự động kích hoạt tiến trình Ingest nền |

---

## 10. Kiểm Thử Hệ Thống (Testing & Quality Assurance)

Hệ thống được bảo đảm chất lượng bởi hơn 250 test cases tự động:
```bash
# Chạy toàn bộ test suite
pytest tests/

# Chạy riêng kiểm thử API và Search UI
pytest tests/test_search_ui/ -v
```

---

## 11. Thành Viên Dự Án (Team P-002)

Dự án được thực hiện bởi Nhóm **P-002** — VinUni AI20K Build Phase (Cohort 4):

| Thành viên | Vai trò phụ trách |
|---|---|
| **Châu Tùng Dương** | Agent Development, Full-stack UI/UX & Backend Integration |
| **Nguyễn Đình Tuấn Anh** | VLM Attribute Extraction, Qdrant Hybrid Search & Reranking |
| **Vũ Quốc Huy** | Video Ingestion, Privacy Anonymization & Data Pipeline |
| **Đỗ Mạnh Nghĩa** | Computer Vision: YOLOv8 Detection & ByteTrack Re-ID |

---

## 12. Giấy Phép (License)

Dự án được phân phối dưới giấy phép [MIT License](LICENSE) — Sử dụng tự do cho mục đích nghiên cứu và giáo dục.
