# HƯỚNG DẪN KHỞI CHẠY VÀ SỬ DỤNG HỆ THỐNG TÌM KIẾM GIÁM SÁT THÔNG MINH (AI20K SURVEILLANCE SEARCH)

Tài liệu này cung cấp hướng dẫn đầy đủ về cách cài đặt, khởi chạy và sử dụng hệ thống tìm kiếm đối tượng thông minh qua video giám sát đa camera, kết hợp **AI Agent (Gemini)**, **Bộ lọc quy chuẩn (Rule Filter)**, và **Trình tua lại video bám đối tượng thời gian thực**.

---

## 1. Yêu Cầu Môi Trường (Prerequisites)

* **Hệ điều hành:** Linux (khuyến nghị Ubuntu 22.04+), macOS, hoặc Windows (WSL2).
* **Python:** Phiên bản 3.10 trở lên.
* **Node.js:** Phiên bản 18+ (khuyến nghị Node 20 LTS) và `npm`.
* **FFmpeg:** Đã cài đặt `ffmpeg` và `ffprobe` trong biến môi trường PATH để phục vụ trích xuất và phát media.
  ```bash
  sudo apt-get update && sudo apt-get install -y ffmpeg
  ```

---

## 2. Cài Đặt (Installation)

### 2.1. Cài đặt Backend (Python)
Từ thư mục gốc dự án:
```bash
# Khởi tạo môi trường ảo (khuyến nghị)
python3 -m venv venv
source venv/bin/activate

# Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

### 2.2. Cấu hình biến môi trường
Tạo file `.env` từ file mẫu:
```bash
cp .env.example .env
```
Mở file `.env` và thiết lập các biến quan trọng:
```env
APP_ENV=development
API_HOST=0.0.0.0
API_PORT=8000
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

# Cấu hình AI Agent (Gemini)
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 2.3. Cài đặt Frontend (React + Vite + TypeScript)
```bash
cd src/agents/frontend
npm install
cd ../../..
```

---

## 3. Khởi Chạy Hệ Thống (Running the Application)

Hệ thống bao gồm 2 thành phần chính: **FastAPI Backend (Port 8000)** và **Vite Frontend (Port 5173)**.

### Bước 1: Khởi chạy Backend
Mở Terminal 1:
```bash
uvicorn src.main:app --reload --port 8000
```
* Backend sẽ chạy tại: `http://localhost:8000`
* Kiểm tra trạng thái hoạt động: `http://localhost:8000/health` (trả về `{"status":"ok"}`)

### Bước 2: Khởi chạy Frontend
Mở Terminal 2:
```bash
cd src/agents/frontend
npm run dev
```
* Frontend sẽ sẵn sàng tại: **`http://localhost:5173`**

---

## 4. Hướng Dẫn Sử Dụng Giao Diện Web

### 4.1. Màn hình giám sát trực quan (Live Camera Wall)
* Khi mở `http://localhost:5173`, bạn sẽ thấy lưới camera hiển thị các luồng video giám sát thực tế (cầu thang, cửa trước, cửa sau,...).
* Có thể phóng to bất kỳ camera nào để theo dõi chi tiết.

### 4.2. Mở khung tìm kiếm (Search Drawer)
* Nhấp vào biểu tượng kính lúp trên thanh điều hướng trên cùng hoặc nút chat tròn màu xanh ngọc ở góc dưới bên phải màn hình.
* Bảng tìm kiếm sẽ trượt ra từ bên phải màn hình.

### 4.3. Tìm kiếm bằng 🤖 AI Agent (Gemini)
1. Đảm bảo nút chế độ đang chọn là **`🤖 AI Agent (Gemini)`**.
2. Nhập câu hỏi hoặc mô tả bằng tiếng Việt tự nhiên vào khung chat, ví dụ:
   * *"Tìm người mặc áo đen"*
   * *"Tìm người mặc áo xanh lá đeo balo"*
   * *"người mặc áo trắng túi xách nâu"*
3. Nhấn **Gửi** hoặc nhấn `Enter`.
4. AI Agent sẽ tự động phân tích ngữ nghĩa, bóc tách thuộc tính trang phục, phụ kiện và vị trí thời gian để truy vấn hệ thống dữ liệu.

### 4.4. Tìm kiếm bằng 🔍 Bộ lọc quy chuẩn (Filter)
1. Nhấp chuyển sang nút **`🔍 Bộ lọc quy chuẩn (Filter)`**.
2. Chọn phạm vi:
   * **Camera:** Chọn camera cụ thể hoặc chọn *Tất cả camera*.
   * **Thời gian:** Nhập mốc thời gian bắt đầu và kết thúc (ví dụ: `00:00` đến `05:00`).
3. Nhập câu truy vấn thuộc tính chuẩn hóa và nhấn **Gửi**.

### 4.5. Xem kết quả đối tượng & Tua lại Video nguồn
1. **Khung ảnh đối tượng:**
   * Mỗi kết quả tìm kiếm hiển thị dạng thẻ card gọn gàng.
   * Hình ảnh đại diện hiển thị **trọn vẹn toàn thân từ đầu đến chân của DUY NHẤT đối tượng đó** (ảnh sắc nét, không bị phóng to cắt mất nửa thân, không lẫn người khác trên phố).
   * Huy hiệu hiển thị tên camera thực tế (Cầu thang, Cửa trước, Cửa sau) và mốc thời gian phát hiện.
2. **Tua lại video thông minh:**
   * Bấm vào nút **`▶ Bấm để tua lại đoạn có người này`** (hoặc nhấp trực tiếp vào thẻ).
   * Cửa sổ xem bằng chứng (Evidence Modal) sẽ bật lên với trình phát video nằm ở trung tâm:
     * Video **tự động tua ngay lập tức đến đúng giây xuất hiện người đó** và **tự động phát**.
     * Khung vàng **`Target`** bám sát từng chuyển động của người đó theo thời gian thực (real-time bounding box tracking).
     * Tỷ lệ video chuẩn xác 100%, không bị méo mó hay co rúm.
     * Nút **`↺ Tua lại (X.XXs)`** giúp bạn xem lại mốc phát hiện bất cứ lúc nào chỉ với 1 click.
     * Cột bên phải hiển thị ảnh đối tượng cùng danh sách thuộc tính nhận diện chi tiết (mũ, áo, quần, balo, túi xách).

---

## 5. Kiểm Thử & Đánh Giá Benchmark (Testing & Benchmarks)

### 5.1. Chạy Unit Test
Toàn bộ 258 bài test của hệ thống được thực thi tự động qua `pytest`:
```bash
pytest tests/
```
*Kết quả: 258/258 passed (100%).*

### 5.2. Chạy Benchmark đánh giá hệ thống
Để đo lường hiệu năng pipeline VLM, Qdrant và Search:
```bash
python3 benchmarks/system_benchmark.py
```
* Báo cáo đánh giá chi tiết được lưu tại: [`benchmarks/SYSTEM_BENCHMARK_REPORT.md`](benchmarks/SYSTEM_BENCHMARK_REPORT.md).
