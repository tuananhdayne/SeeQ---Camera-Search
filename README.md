<div align="center">

<img src="src/agents/frontend/public/seeq-favicon.svg" alt="SEEQ" height="72" />

# SEEQ · Camera Search

**Tìm đúng dấu vết trong nhiều giờ video bằng một câu mô tả tiếng Việt.**

Hệ thống AI tìm kiếm người và phương tiện trên nhiều camera giám sát: mô tả bằng ngôn ngữ tự nhiên → hệ thống trả về đúng camera, đúng thời điểm và tua video đến khung hình có đối tượng.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20search-DC244C)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ByteTrack-00FFFF)
![Qwen3-VL](https://img.shields.io/badge/VLM-Qwen3--VL-615CED)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

<p align="center">
  <img src="docs/screenshots/01-landing.jpg" alt="Trang giới thiệu SEEQ" width="100%" />
</p>

---

## Mục lục

- [Bài toán](#bài-toán)
- [Giao diện](#giao-diện)
- [Tính năng chính](#tính-năng-chính)
- [Kiến trúc](#kiến-trúc)
- [Kết quả đánh giá](#kết-quả-đánh-giá)
- [Cài đặt & chạy](#cài-đặt--chạy)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Đội ngũ](#đội-ngũ)

---

## Bài toán

Khi có sự cố an ninh hoặc thất lạc tài sản, nhân viên vận hành phải tua lại hàng chục giờ video từ nhiều camera — thường mất **45–90 phút** cho một vụ việc. Các hệ thống NVR/VMS truyền thống chỉ lọc được theo mốc giờ, không hiểu được yêu cầu kiểu:

> *"Tìm người mặc áo khoác đỏ, đeo balo đen đi qua cửa sau sáng nay."*

**SEEQ** tự động phát hiện, theo dõi và mô tả từng người/phương tiện trong video, lập chỉ mục bằng vector, rồi để một AI Agent hiểu câu hỏi tiếng Việt và trả về bằng chứng có thể kiểm chứng: ảnh crop, camera, thời điểm và đoạn video gốc có bounding box.

---

## Giao diện

### Trang giới thiệu

| Lưới camera giám sát | Mô phỏng luồng tìm kiếm |
|:---:|:---:|
| <img src="docs/screenshots/02-camera-grid.jpg" alt="Lưới camera" /> | <img src="docs/screenshots/03-search-demo.jpg" alt="Demo tìm kiếm" /> |

### Đăng nhập & tìm kiếm

| Đăng nhập nhân viên | Màn hình tìm kiếm bằng ngôn ngữ tự nhiên |
|:---:|:---:|
| <img src="docs/screenshots/04-login.jpg" alt="Đăng nhập" /> | <img src="docs/screenshots/05-search.jpg" alt="Tìm kiếm" /> |

Ô tìm kiếm cho phép chọn **phạm vi camera**, **khoảng thời gian**, **ngôn ngữ** (Tiếng Việt / English) và **tìm bằng giọng nói** (Whisper).

### Quản trị

| Nhập video vào kho | Quản lý tài khoản nhân viên |
|:---:|:---:|
| <img src="docs/screenshots/06-import-video.jpg" alt="Nhập video" /> | <img src="docs/screenshots/07-accounts.jpg" alt="Tài khoản nhân viên" /> |

> Ảnh chụp từ bản chạy cục bộ với workspace trống (chưa nạp video, chưa bật VLM). Khi có dữ liệu, màn hình tìm kiếm hiển thị thẻ kết quả, ảnh bằng chứng và trình phát video tua đúng thời điểm kèm bounding box.

---

## Tính năng chính

| | Tính năng | Mô tả |
|---|---|---|
| 🎯 | **Phát hiện & theo dõi** | YOLOv8n + ByteTrack (~140 FPS trên RTX 3050 Laptop), chọn frame nét nhất theo độ sắc Laplacian; bản v3 có OSNet Re-ID đa camera. |
| 👁️ | **Trích xuất thuộc tính bằng VLM** | Qwen3-VL (LM Studio / Kaggle qua Cloudflare Tunnel) nhận một ảnh ghép nhiều frame của mỗi track, trả JSON **Schema 1.0**: mũ, áo, quần, túi xách, balo, giày — có màu chuẩn hoá và kiểm tra tính nhất quán. |
| 🔎 | **Tìm kiếm lai 2 tầng** | Tầng 1 lọc cứng khớp đủ thuộc tính; tầng 2 kết hợp **BM25 + dense embedding** (multilingual MiniLM-L12, 384d), gộp bằng **RRF**, tuỳ chọn rerank bằng **cross-encoder** `bge-reranker`. Cổng kiểm tra tương thích chặn lỗi "hỏi áo trắng ra áo đen". |
| 🤖 | **AI Agent tiếng Việt** | LangGraph `analyze → search → respond`, hiểu ý định và phạm vi camera, hỗ trợ hội thoại nhiều lượt (thêm / sửa / bỏ điều kiện), hỏi lại khi kết quả quá rộng; có regex fallback và timeout an toàn. |
| 🛡️ | **Guardrails** | Chặn prompt injection, câu hỏi ngoài phạm vi và yêu cầu xâm phạm riêng tư; kiểm tra output chống bịa mã track. |
| 🙈 | **Bảo vệ quyền riêng tư** | Làm mờ khuôn mặt (SCRFD + YOLO head) và biển số (YOLOX) bằng worker nền; API chỉ phát bản đã làm mờ. |
| 🎬 | **Trình phát bằng chứng** | Tua video gốc đến `start_ms`, vẽ bounding box bám theo đối tượng ở 60 FPS. |
| 👥 | **Phân quyền** | Tài khoản Quản trị viên / Nhân viên, quản lý yêu cầu truy cập video, phiên đăng nhập lưu SQLite. |

---

## Kiến trúc

```mermaid
graph LR
    subgraph Ingest["1 · Xử lý video"]
        V["Video camera<br/>MP4 / AVI"] --> Y["YOLOv8n + ByteTrack"]
        Y --> F["Chọn frame nét"]
        Y --> P["Làm mờ mặt & biển số<br/>SCRFD · YOLOX"]
    end

    subgraph Attr["2 · Thuộc tính"]
        F --> C["Ảnh ghép nhiều frame"]
        C --> VLM["Qwen3-VL"]
        VLM --> J["JSON Schema 1.0"]
    end

    subgraph Index["3 · Chỉ mục"]
        J --> D["Dense · MiniLM-L12"]
        J --> S["Sparse · BM25"]
        D --> Q[("Qdrant")]
        S --> Q
    end

    subgraph Query["4 · Truy vấn"]
        U["Câu hỏi tiếng Việt"] --> G["Guardrails"]
        G --> A["LangGraph Agent"]
        A --> H["Lọc cứng → Hybrid RRF → Rerank"]
        H --> Q
        H --> R["Kết quả + bằng chứng"]
    end

    R --> UI["React UI<br/>tua video + bbox"]
```

| Lớp | Công nghệ |
|---|---|
| Frontend | React 18, TypeScript, Vite, HLS.js |
| Backend | FastAPI, Pydantic v2, Uvicorn |
| Agent | LangGraph, LLM tương thích OpenAI (Gemini / GPT) |
| Thị giác | Ultralytics YOLOv8n, ByteTrack, OSNet, OpenCV, FFmpeg |
| VLM | Qwen3-VL-4B / 2B qua LM Studio hoặc Kaggle |
| Tìm kiếm | Qdrant, sentence-transformers, BM25, BAAI/bge-reranker |
| Hạ tầng | Docker Compose, Redis + RQ worker, GitHub Actions (ruff + pytest) |

Chi tiết xem [ARCHITECTURE.md](ARCHITECTURE.md) và [docs/architecture_diagram.md](docs/architecture_diagram.md).

---

## Kết quả đánh giá

Đo trên bộ dữ liệu demo nội bộ của dự án (không phải môi trường production).

**Thuộc tính VLM** — 403 track được gán nhãn độc lập bởi 2 annotator, chấm trên 348 người hợp lệ:

| Chỉ số | Kết quả |
|---|---:|
| Độ chính xác presence (micro) | **96,7%** |
| Độ chính xác màu sắc (micro) | **95,1%** |
| Áo / Quần (presence & màu) | 100% |
| Khớp toàn bộ thuộc tính trên một người | 78,2% |

**Truy xuất** — 25 truy vấn tiếng Việt có phân cấp mức liên quan (đơn/đa thuộc tính, phụ kiện, xe, hành vi, kiểm tra ảo giác, truy vấn âm tính):

| Hit@1 | MRR | NDCG@5 | Recall@5 | Precision@5 |
|:---:|:---:|:---:|:---:|:---:|
| **92,0%** | **0,953** | **0,921** | **92,7%** | 69,6% |

**Hiệu năng** (đo trên tập demo, khoảng 16 track):

| Bước | Thời gian |
|---|---:|
| Tracking YOLOv8n + ByteTrack | ~141 FPS |
| Truy xuất hybrid (dense + BM25, RRF) | ~12 ms |
| Hybrid + cross-encoder rerank (CPU) | ~0,6 s |
| Guardrail kiểm tra câu hỏi | ~0,3 s |
| **Toàn trình một câu hỏi trên web** | **~14 s**, chủ yếu do 2 lượt gọi LLM |

So sánh VLM trên 27 track: Qwen3-VL-2B 0,8 s/track · Qwen3-VL-4B 4,3 s/track · Gemma-4-E2B 10,7 s/track.

---

## Cài đặt & chạy

### Yêu cầu

- Python 3.11, Node.js 18+ (khuyến nghị 20 LTS), `ffmpeg` trong PATH
- Tuỳ chọn: GPU NVIDIA cho tracking, LM Studio để chạy VLM, Docker

### 1. Backend

```bash
git clone https://github.com/tuananhdayne/SeeQ---Camera-Search.git
cd SeeQ---Camera-Search

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # điền OPENAI_API_KEY / GEMINI_API_KEY, VLM_ENDPOINT_URL...
uvicorn src.main:app --reload --port 8000
```

Swagger UI: <http://localhost:8000/docs> · Health check: <http://localhost:8000/health>

### 2. Frontend

```bash
cd src/agents/frontend
npm install
npm run dev                        # http://localhost:5173
```

### 3. Tài khoản

```bash
# Tạo tài khoản demo cố định + admin lấy từ ADMIN_EMAIL / ADMIN_PASSWORD trong .env
python scripts/seed_demo_data.py

# Hoặc tạo admin thủ công (sẽ hỏi mật khẩu, tối thiểu 12 ký tự)
python -m src.services.access_control create-admin admin@example.com
```

Tài khoản demo nhân viên: `demo@camsearch.vn` / `Demo@2026` — đăng nhập tại `/login`, quản trị tại `/login/admin`.

### 4. Docker (đầy đủ Redis, Qdrant, worker)

```bash
docker compose up -d --build
docker compose run --rm backend python /app/scripts/seed_demo_data.py
```

### Kiểm thử

```bash
pip install -r requirements-dev.txt
ruff check .
pytest tests/
```

Hướng dẫn chi tiết các biến môi trường, câu truy vấn mẫu và API: [README_T002.md](README_T002.md) · [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md).

---

## Cấu trúc thư mục

```text
src/
├── agents/            # LangGraph agent, guardrails, search parser, tools
│   └── frontend/      # Giao diện React + Vite + TypeScript
├── api/               # FastAPI routes: search, workspace, access control
├── attributes/        # Trích xuất thuộc tính bằng VLM (Schema 1.0)
├── tracking/          # YOLOv8 + ByteTrack, chọn frame, OSNet Re-ID
├── data/              # Ingest video, pipeline làm mờ khuôn mặt / biển số
├── services/          # Qdrant, LLM client, hybrid search, auto-ingest
├── models/            # Pydantic schemas
└── main.py            # Điểm khởi chạy backend
benchmarks/            # Benchmark tracking, privacy, prompt injection, agent
scripts/               # Seed dữ liệu, index Qdrant, xử lý video, deploy
tests/                 # pytest
presentation/          # Slide Demo Day & bộ nhận diện thương hiệu
```

---

## Đội ngũ

Dự án **P-002** thuộc chương trình **VinUni AI20K Build Phase — Cohort 4**.

| Thành viên | Phụ trách |
|---|---|
| Châu Tùng Dương | AI Agent, Full-stack UI/UX, tích hợp backend |
| **Nguyễn Đình Tuấn Anh** | Trích xuất thuộc tính VLM, Qdrant hybrid search & reranking, guardrails, đánh giá |
| Vũ Quốc Huy | Ingest video, pipeline làm mờ quyền riêng tư, dữ liệu |
| Đỗ Mạnh Nghĩa | Computer Vision: YOLOv8 detection, ByteTrack, Re-ID |

## Giấy phép

[MIT](LICENSE)
