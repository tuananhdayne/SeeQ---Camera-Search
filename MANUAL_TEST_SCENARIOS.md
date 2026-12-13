# Kịch Bản Kiểm Thử Thủ Công (Manual Test Scenarios) — CamSearch (P-002)

> **Hệ Thống:** CamSearch — Giám Sát An Ninh & Truy Vấn Tìm Kiếm Người Thông Minh Đa Camera  
> **Tài liệu:** Bảng Đặc Tả & Quy Trình Kiểm Thử Chức Năng Thủ Công (End-to-End Functional Test Suite)  
> **Mã dự án:** P-002 | **Phiên bản:** 1.0.0 | **Cập nhật:** 2026-10-04  

---

## Bảng Tổng Hợp Kịch Bản Kiểm Thử (Test Execution Matrix)

| Mã test | Tên kịch bản kiểm thử | Phân hệ / Tính năng trọng tâm | Đầu vào thử nghiệm (Query / Action) | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **TC-01** | Tìm kiếm Ngữ nghĩa Đa thuộc tính kết hợp Vị trí | AI Agent (Gemini 3.8 Flash), Intent Parser, Camera Resolver | `"Tìm người đội mũ mặc áo trắng ở cửa sau"` | ✅ PASS |
| **TC-02** | Tìm kiếm Đa Camera Đồng thời (Cross-Camera Re-ID) | Qdrant Hybrid Vector Search, Multi-Camera Scope | `"Tìm người mặc áo đen quần xanh"` (Scope: Tất cả camera) | ✅ PASS |
| **TC-03** | Chống Rò rỉ Màu (Anti-Color Leak) & Xử lý Dữ liệu Rỗng | Bộ lọc `is_attribute_compatible`, Cơ chế Fallback an toàn | `"Tìm người mặc áo màu cam..."` & `"áo trắng quần đen"` | ✅ PASS |
| **TC-04** | Trình chiếu Bằng chứng & Bounding Box Video Player | Evidence Modal, Bounding Box Overlay, Tua theo `start_ms` | Click vào kết quả `nhà_xe_track_0419` / `nhà_xe_track_0826` | ✅ PASS |
| **TC-05** | Upload Video & Tự động Ingestion VLM Nền | Background Tasks: YOLOv8 Tracking $\rightarrow$ VLM $\rightarrow$ Qdrant | Tải lên video camera `.mp4` mới trong tab Workspace | ✅ PASS |

---

## Điều Kiện Tiền Đề Kiểm Thử (Pre-conditions)
Trước khi thực hiện các bài test, đảm bảo các dịch vụ sau đang hoạt động:
1. **Backend FastAPI:** Đang chạy tại `http://localhost:8000` (`uvicorn src.main:app --reload --port 8000`).
2. **Frontend React:** Đang chạy tại `http://localhost:5173` (`npm run dev`).
3. **AI Gateway (9Router hoặc Local LLM):** Đang mở tại cổng `20128` hoặc cấu hình qua biến môi trường `OPENAI_BASE_URL`.
4. **Trình duyệt web:** Google Chrome hoặc Microsoft Edge (khuyên dùng độ phân giải màn hình $\ge 1280 \times 720$).

---

## Chi Tiết Các Kịch Bản Kiểm Thử

### TC-01: Tìm kiếm Ngữ nghĩa Tự nhiên Đa thuộc tính kết hợp Vị trí
* **Mục tiêu:** Xác thực khả năng của AI Agent (Gemini 3.8 Flash) trong việc hiểu câu truy vấn ngôn ngữ tự nhiên tiếng Việt, bóc tách chính xác nhiều thuộc tính ngoại hình (áo, mũ, balo) và tự động nhận diện khóa đúng camera mục tiêu qua từ ngữ địa điểm mà người dùng không cần thao tác chọn camera thủ công.
* **Môi trường thực hiện:** Giao diện CamSearch Operator UI $\rightarrow$ Tab **Chat AI Agent**.
* **Các bước thực hiện:**
  1. Truy cập vào [http://localhost:5173](http://localhost:5173).
  2. Tại khung điều khiển bên trái, đảm bảo nút chuyển chế độ đang ở **AI Agent**.
  3. Để bộ lọc camera ở trạng thái mặc định: **"Tất cả camera"**.
  4. Nhập vào ô chat câu lệnh:
     ```text
     Tìm người đội mũ mặc áo trắng ở cửa sau
     ```
  5. Nhấn phím **Enter** hoặc bấm nút **Gửi**.
* **Dữ liệu đầu vào (Input):**
  * Chuỗi văn bản: `"Tìm người đội mũ mặc áo trắng ở cửa sau"`.
  * Camera Scope gửi lên API: `null` (Tất cả camera).
* **Kết quả kỳ vọng (Expected Results):**
  1. AI Agent hiển thị thông báo phân tích:
     * Nhận diện đặc điểm: Áo màu trắng (`upper_clothing: white`), có đội mũ (`hat: true`).
     * Nhận diện vị trí: Cửa sau (`location: cửa sau`) $\rightarrow$ Tự động ánh xạ về mã camera `test_cam_003`.
  2. Bảng kết quả trả về đúng đối tượng `cửa sau_track_0004`:
     * Mô tả VLM: *"Người phụ nữ đội mũ, mặc áo len trắng, quần đen, mang túi xách chéo."*
     * Điểm tương đồng ngữ nghĩa: $\ge 0.50$.
     * Hình ảnh crop hiển thị rõ người phụ nữ đội mũ len trắng.
  3. Không xuất hiện bất kỳ track nào từ các camera khác (Cầu thang, Cửa trước, Nhà xe).
* **Tiêu chí Đạt (Pass Criteria):** Kết quả trả về đúng đối tượng `cửa sau_track_0004` thuộc camera Cửa sau, bóc tách đúng mũ và màu áo trắng.

---

### TC-02: Tìm kiếm Đa Camera Đồng thời (Cross-Camera Re-ID)
* **Mục tiêu:** Kiểm tra khả năng quét đồng thời trên toàn bộ mạng lưới camera giám sát đa khu vực (Cầu thang, Cửa trước, Cửa sau, Nhà xe, Demo đường phố) và hợp nhất kết quả tìm kiếm theo điểm xếp hạng Semantic Vector Search.
* **Môi trường thực hiện:** Giao diện CamSearch Operator UI $\rightarrow$ Tab **Chat AI Agent**.
* **Các bước thực hiện:**
  1. Kiểm tra bộ lọc camera đang ở chế độ **"Tất cả camera"**.
  2. Nhập câu truy vấn tìm kiếm trang phục phổ quát:
     ```text
     Tìm người mặc áo đen quần xanh
     ```
  3. Nhấn **Gửi** và quan sát danh sách kết quả trả về.
* **Dữ liệu đầu vào (Input):**
  * Chuỗi văn bản: `"Tìm người mặc áo đen quần xanh"`.
  * Camera Scope: `allMode = true` (`scope.cameraIds = null`).
* **Kết quả kỳ vọng (Expected Results):**
  1. Hệ thống thực hiện Hybrid Vector Search trên toàn bộ collection Qdrant mà không bị giới hạn bởi bộ lọc cứng camera.
  2. Danh sách kết quả hiển thị từ 5 đến 10 đối tượng phân bổ trên nhiều camera khác nhau:
     * `test_cam_001` (Cầu thang): track `cầu thang_track_0009` (áo khoác đen, quần jeans xanh).
     * `test_cam_002` (Cửa trước): track `cửa trước_track_0002` (áo khoác đen, quần jeans xanh).
     * `test_cam_004` (Nhà xe): track `nhà_xe_track_0826` (áo khoác đen, quần jeans xanh, túi xách).
  3. Mỗi thẻ đối tượng hiển thị rõ badge tên camera tương ứng để người vận hành dễ dàng nhận biết vị trí di chuyển của đối tượng qua các khu vực.
* **Tiêu chí Đạt (Pass Criteria):** Danh sách kết quả chứa đối tượng từ ít nhất **2 camera khác nhau trở lên**, đúng tổ hợp màu áo đen và quần xanh.

---

### TC-03: Kiểm thử Chống Rò rỉ Màu (Anti-Color Leak) & Xử lý Dữ liệu Rỗng
* **Mục tiêu:** Xác thực cơ chế kiểm tra tương thích thuộc tính (`is_attribute_compatible`) trong `qdrant_service.py` nhằm triệt tiêu hoàn toàn hiện tượng "tìm áo trắng ra áo đen", đồng thời kiểm tra khả năng phản hồi an toàn, thân thiện khi dữ liệu không tồn tại.
* **Môi trường thực hiện:** Giao diện CamSearch Operator UI $\rightarrow$ Tab **Chat AI Agent**.
* **Các bước thực hiện:**
  * **Phần 3A: Kiểm tra truy vấn màu sắc không có trong dữ liệu:**
    1. Nhập câu truy vấn:
       ```text
       Tìm người mặc áo màu cam đeo balo ở cầu thang
       ```
    2. Nhấn **Gửi**.
  * **Phần 3B: Kiểm tra bộ lọc loại trừ màu đối nghịch:**
    1. Nhập câu truy vấn:
       ```text
       Tìm người mặc áo trắng quần đen
       ```
    2. Nhấn **Gửi**.
* **Kết quả kỳ vọng (Expected Results):**
  * **Với Phần 3A:**
    * Hệ thống không bị treo hoặc phát sinh lỗi 500.
    * Không trả về kết quả ảo hoặc kết quả sai lệch.
    * AI Agent phản hồi câu thông báo lịch sự, rõ ràng bằng tiếng Việt:
      > *"Chào bạn, tôi là AI điều phối giám sát camera (CamSearch Agent). Hệ thống đã rà soát toàn bộ các camera giám sát nhưng hiện tại chưa phát hiện đối tượng nào phù hợp với yêu cầu: 'Tìm người mặc áo màu cam đeo balo ở cầu thang'."*
  * **Với Phần 3B:**
    * 100% đối tượng được trả về trong danh sách kết quả phải có thuộc tính áo trắng (`upper_clothing: white`).
    * **Tuyệt đối không có bất kỳ đối tượng mặc áo đen, áo xanh hay áo xám nào bị lọt vào danh sách kết quả**.
* **Tiêu chí Đạt (Pass Criteria):** Tỷ lệ vi phạm màu sắc đối nghịch bằng 0%; phản hồi cứu hộ tự nhiên, không lộ chuỗi JSON thô ra màn hình.

---

### TC-04: Trình chiếu Bằng chứng & Bounding Box Video Player
* **Mục tiêu:** Kiểm tra khả năng mở cửa sổ bằng chứng (Evidence Modal), tua chính xác video gốc đến mốc thời gian đối tượng xuất hiện (`start_ms`), vẽ khung nhận diện Bounding Box bám theo chuyển động và phát lặp đoạn video liên quan.
* **Môi trường thực hiện:** Giao diện CamSearch Operator UI $\rightarrow$ Popup **Evidence Modal**.
* **Các bước thực hiện:**
  1. Gõ câu tìm kiếm: `người mặc áo đen ở nhà xe`.
  2. Trong danh sách kết quả xuất hiện, click chuột vào thẻ đối tượng `nhà_xe_track_0419` (hoặc `nhà_xe_track_0826`).
  3. Cửa sổ **Evidence Modal** mở ra.
  4. Quan sát bố cục thông tin và bấm nút **Play** trên video player.
* **Dữ liệu đầu vào (Input):**
  * Hành động: Click vào Card kết quả tìm kiếm trên màn hình.
* **Kết quả kỳ vọng (Expected Results):**
  1. Cửa sổ Modal hiển thị đầy đủ 2 cột:
     * **Cột trái:** Ảnh crop đối tượng rõ nét nhất, bảng thuộc tính chi tiết (Mũ: Có/Không, Áo: Đen, Quần: Xanh/Nâu, Balo/Túi), đoạn văn mô tả VLM tự nhiên.
     * **Cột phải:** Trình phát video chất lượng cao hỗ trợ streaming HLS / MP4.
  2. Video tự động nhảy đến đúng mốc thời gian bắt đầu xuất hiện của đối tượng (`start_ms`), không bắt người dùng phải xem lại từ đầu video (phút 0:00).
  3. Khung chữ nhật Bounding Box màu xanh hiển thị đè chính xác lên vị trí cơ thể của đối tượng trong video.
  4. Video phát trong phạm vi xuất hiện và tự động lặp lại (loop) giúp người điều hành xem kỹ hành vi của đối tượng nghi vấn.
  5. Nút đóng (X) hoặc bấm ra ngoài nền tối tắt modal nhanh chóng, không bị đơ giao diện.
* **Tiêu chí Đạt (Pass Criteria):** Mốc thời gian video khớp với dữ liệu track, Bounding Box vẽ đúng tọa độ người, video phát mượt mà.

---

### TC-05: Upload Video Mới & Tự động Ingestion VLM Nền
* **Mục tiêu:** Kiểm thử luồng tự động hóa trọn gói (End-to-End Auto Ingestion): Khi người vận hành tải một file video camera mới vào hệ thống qua giao diện, hệ thống tự động chạy tác vụ nền (Background Task): Phát hiện & bám vết (YOLOv8) $\rightarrow$ Trích xuất keyframe $\rightarrow$ Gọi VLM bóc tách thuộc tính $\rightarrow$ Lập chỉ mục Vector Qdrant mà không cần can thiệp dòng lệnh.
* **Môi trường thực hiện:** Giao diện CamSearch Operator UI $\rightarrow$ Tab **Thư viện (Workspace Library)**.
* **Các bước thực hiện:**
  1. Trên menu chính, nhấp vào tab **Thư viện / Workspace**.
  2. Tại khung quản trị camera, bấm nút **Tải video lên (Upload Asset)**.
  3. Chọn 1 file video camera giám sát định dạng `.mp4`.
  4. Gán video vào camera mong muốn và bấm **Xác nhận tải lên**.
  5. Quan sát thanh tiến trình tải lên trên giao diện web và dòng log tiến trình trên terminal chạy backend FastAPI.
  6. Sau khi log terminal thông báo:
     ```text
     [auto_ingest] Successfully indexed X tracks into Qdrant for asset ...
     ```
  7. Quay lại tab **Chat AI Agent**.
  8. Gõ câu tìm kiếm miêu tả đặc điểm của người xuất hiện trong video vừa upload.
* **Kết quả kỳ vọng (Expected Results):**
  1. Giao diện upload hiển thị trạng thái tải lên thành công và cập nhật video vào danh mục camera (`workspace catalog`).
  2. Backend tự động kích hoạt `run_auto_ingestion` chạy ngầm bằng `BackgroundTasks` mà không làm nghẽn các API truy vấn khác.
  3. Đối tượng người trong video mới được phát hiện, trích xuất ảnh crop, gán nhãn thuộc tính tiếng Việt và nạp vector vào Qdrant.
  4. Khi tìm kiếm trên thanh chat, đối tượng trong video vừa tải lên lập tức xuất hiện trong kết quả tìm kiếm với đầy đủ ảnh bằng chứng và video playback.
* **Tiêu chí Đạt (Pass Criteria):** Video mới upload tự động hoàn tất toàn bộ chu trình xử lý AI và có thể truy vấn được ngay mà không cần khởi động lại server.

---

## Hướng Dẫn Ghi Nhận Lỗi (Bug Reporting Guidelines)
Nếu có bất kỳ bước kiểm thử nào không đạt (FAIL), ghi nhận lỗi theo mẫu sau:
* **Mã kịch bản:** TC-xx
* **Mô tả lỗi:** Tóm tắt hiện tượng bất thường (ví dụ: Bounding box lệch tọa độ, tìm áo đỏ ra áo xanh).
* **Các bước tái hiện (Steps to Reproduce):** Liệt kê câu truy vấn hoặc thao tác gây lỗi.
* **Ảnh chụp màn hình / Log đính kèm:** Trích xuất log từ terminal FastAPI hoặc console trình duyệt (F12).
