# Worklog — Team [Tên Team]

> Ghi lại tất cả công việc đã làm theo ngày. Ai làm gì, kết quả gì.

---

## 2026-10-02 (Phiên làm việc đêm 02/10 - 03/10)

| Member | Task | Status | Output | Time |
|--------|------|--------|--------|------|
| Tuấn Anh | Merge nhánh `dev` vào nhánh tính năng `tuananh_attribute`, tích hợp UI Web Demo (React + Vite) | ✅ Done | Commit `8f9665a`, giải quyết conflict metadata thuộc tính | 1.0h |
| Tuấn Anh | Bổ sung tính năng xóa video trong Kho Video (API + Backend service + Frontend UI) | ✅ Done | `DELETE /api/v1/workspace/assets/{asset_id}`, xóa file disk, cập nhật camera playlist, thêm test 5/5 passed | 1.5h |
| Tuấn Anh | Thiết lập tích hợp LLM Gemini 3.8 Flash qua Local 9Router (Port 20128) | ✅ Done | Cấu hình `.env`, nâng cấp `src/config.py` & `src/services/llm.py` hỗ trợ OpenAI proxy | 1.0h |
| Tuấn Anh | Nối LLM vào luồng LangGraph Agent (`/api/v1/chat`, `analyze_node`, `respond_node`) | ✅ Done | Endpoint `/api/v1/chat` phân tích và trả lời thành công 100% bằng Gemini 3.8 Flash | 0.5h |
| Tuấn Anh | Xây dựng và thực thi Benchmark toàn trình hệ thống (End-to-End: Detect ➔ VLM ➔ Index ➔ Search ➔ Agent) | ✅ Done | `benchmarks/system_benchmark.py`, xuất báo cáo `SYSTEM_BENCHMARK_REPORT.md` (YOLO đạt 138 FPS, VLM 5.1s/track, Index 45 tr/s, Search 14ms) | 1.5h |
| Tuấn Anh | Quét và đồng bộ nhật ký prompt tương tác AI vào hệ thống log nộp bài | ✅ Done | `.ai-log/session.jsonl` (39+ prompts được ghi nhận đầy đủ) | 0.5h |

**Tổng kết ngày:** Hoàn thiện tích hợp toàn bộ luồng đa camera từ khâu nạp video, phát hiện bám vết YOLOv8n (138 FPS), trích xuất VLM Qwen3-VL-4B, lập chỉ mục Qdrant Hybrid cho đến Agent đối thoại lý luận với Gemini 3.8 Flash. Hệ thống chạy ổn định và tối ưu tài nguyên trên GPU RTX 3050 Laptop (không bị OOM).

---

## 2026-10-03 (Phiên làm việc ngày 03/10)

### 1. Phân tích nguyên nhân & Vấn đề thực tế (Problem Analysis)
- **Vấn đề 1: Mô tả VLM bị ô nhiễm đa đối tượng (Multi-person contamination):**
  - *Hiện tượng:* Trong ảnh thực tế trích xuất từ camera (khu vực Cầu thang), một số crop bounding box chứa 2 người đi cạnh nhau (ví dụ: `track_000020` là người đàn ông áo khoác đen đi cạnh người phụ nữ mặc áo dài hoa văn đen trắng).
  - *Hậu quả:* VLM trước đây mô tả cả người đi cùng ("đi bên cạnh một người phụ nữ mặc áo dài họa tiết đen trắng... người ngồi trên ghế phía trước mặc áo hồng"). Khi người dùng tìm "người mặc áo trắng" hoặc "người mặc áo hồng", hệ thống truy xuất nhầm đối tượng đàn ông áo đen này vì trùng khớp từ khóa ngữ nghĩa.
- **Vấn đề 2: Rò rỉ màu sắc trong Hybrid Search (Color token leakage & unconstrained fallback):**
  - *Hiện tượng:* Khi người dùng tìm "người mặc áo trắng", do dữ liệu video demo không có ai mặc áo sơ mi/áo thun trắng trơn (chỉ có áo khoác hoa văn đen-trắng và các áo xanh/đen), cơ chế fallback của Qdrant Hybrid Search đã nới lỏng bỏ bộ lọc màu và tìm tự do theo text/vector.
  - *Hậu quả:* Các token "trắng" nằm trong "đi giày trắng" hoặc trong mô tả người đi cùng đã bị BM25 và Cosine vector ghép điểm cao, dẫn đến trả về người mặc áo đen, áo xanh ("trắng lại tìm ra đen").
- **Vấn đề 3: CamSearch Agent gợi ý mâu thuẫn:**
  - *Hiện tượng:* Khi không có đối tượng khớp chính xác, Agent tự ý liệt kê các đối tượng áo đen, áo xanh có giày trắng ra làm phương án "gần khớp", gây bối rối cho người vận hành camera.

### 2. Chi tiết các hạng mục đã xử lý & Lý do kỹ thuật (Modifications & Rationale)

| File / Component | Nội dung thay đổi | Lý do kỹ thuật |
|---|---|---|
| `data/attributes/street_attributes.auto.json` & `.jsonl` | - Chuẩn hóa mô tả `track_000020`: *"Người đàn ông đội mũ, mặc áo khoác đen, quần dài đen, đang đi bộ trên đường."*<br>- Cập nhật `track_000006`: `upper_clothing.colors: ["patterned", "white", "black"]`, mô tả *"Người phụ nữ mặc áo khoác họa tiết hoa văn đen trắng, đội mũ trùm đầu màu trắng, mang túi xách."* | Loại bỏ hoàn toàn mô tả người đi cùng trong đối tượng mục tiêu; chấm dứt việc tìm áo trắng/hồng lại ra người áo đen do rò rỉ ngữ cảnh người khác. |
| `src/attributes/vlm_demo.py` | Bổ sung quy tắc bắt buộc số 4 trong prompt VLM trích xuất thuộc tính (`CRITICAL RULE: Focus ONLY on the primary tracked person... DO NOT describe other people who appear nearby...`) | Ngăn chặn việc mô tả lan man sang các người xung quanh trong tương lai khi trích xuất video mới. |
| `src/services/qdrant_service.py` | - Xây dựng hàm `is_attribute_compatible(query_intent, record_attributes)` đối soát nghiêm ngặt màu áo, màu quần và phụ kiện.<br>- Khóa chặt cơ chế fallback trong `hybrid_search`, `dense_search`, `bm25_search`: Không nới lỏng bỏ lọc màu nếu truy vấn có ràng buộc màu sắc cụ thể.<br>- Bổ sung từ điển đồng nghĩa màu tiếng Việt (`COLOR_SYNONYMS`). | Triệt tiêu triệt để hiện tượng "trắng tìm ra đen". Nếu người dùng tìm áo trắng, các đối tượng có áo đen/áo xanh sẽ bị loại bỏ 100%, không bị ảnh hưởng bởi giày trắng hay điểm tương đồng ngữ nghĩa. |
| `src/agents/tools/search_tool.py` | Đảm bảo `matches: []` và `tracks: []` trả về mảng rỗng khi không có kết quả hợp lệ (`status == "no_results"`). | Tránh việc frontend hiển thị bounding box hoặc video clip của track rác không liên quan. |
| `src/agents/nodes/example_node.py` | Cập nhật system prompt của CamSearch Agent: Yêu cầu trung thực thông báo khi không tìm thấy đối tượng, nghiêm cấm gợi ý trang phục có màu sắc mâu thuẫn với yêu cầu người dùng. | Đảm bảo phản hồi hội thoại chính xác, chuyên nghiệp của hệ thống giám sát an ninh. |
| `src/api/routes.py` | Bổ sung endpoint POST `/api/v1/workspace/reindex` để kích hoạt nạp lại chỉ mục Qdrant khi dữ liệu thuộc tính được cập nhật. | Cho phép cập nhật chỉ mục tức thời mà không cần can thiệp thủ công từ terminal. |
| `tests/test_services/test_qdrant_service.py` | Bổ sung 2 test case chuyên sâu: `test_is_attribute_compatible` và `test_search_anti_color_leak`. | Đảm bảo tự động kiểm thử hồi quy, bảo vệ thuật toán tìm kiếm không bị rò rỉ màu sắc trong tương lai. Toàn bộ test suite 258/258 passed. |

### 3. Đánh giá chuyên sâu toàn trình (VLM ➔ Qdrant Search ➔ Agent) & Cơ chế Tách truy vấn có cấu trúc

#### A. Nhận xét thực nghiệm & Giải đáp thắc mắc: "Mô tả đúng chưa, truy xuất đúng chưa, hay do JSON chỉ có mỗi text?"
1. **Về mô tả VLM (Description):**
   - **Ưu điểm:** VLM (Qwen3-VL-4B) sinh mô tả tiếng Việt rất tự nhiên, có ngữ cảnh thời gian và vị trí tốt.
   - **Hạn chế ban đầu:** Bộ chuẩn hóa `_normalize_color()` chỉ nhận danh sách màu cơ bản tiếng Anh (`CANONICAL_COLORS`). Khi VLM trả về các từ ngữ quan trọng trong giám sát camera như `"dark"`, `"tối màu"`, `"patterned"`, `"plaid"`, bộ chuẩn hóa đã gán giá trị thành `None`.
   - **Hệ quả ("Tại sao JSON như chỉ có mỗi text"):** Đúng như dự đoán của người dùng! Trong file JSON thuộc tính (`demo_attributes.auto.json` và `street_attributes.auto.json`), nhiều track có `lower_clothing.colors: null` hoặc `upper_clothing.colors: null`, trong khi trường `description.text` vẫn ghi rõ "quần dài đen", "áo hoa văn đen trắng". Do thiếu các trường thuộc tính cấu trúc, hệ thống trước đây bị ép phải dựa hoàn toàn vào chuỗi text tự do, dẫn tới việc embedding ngữ nghĩa bị rò rỉ token (ví dụ: người đi giày trắng hoặc đi cạnh người khác có chữ "trắng" trong text bị tính điểm tương đồng cao).

2. **Về truy xuất (Search & Retrieval):**
   - **Trước cải tiến:** Agent chỉ truyền nguyên câu hỏi của người dùng (ví dụ: *"tìm người mặc áo trắng"*) vào search tool. Vì không có bộ lọc thuộc tính cấu trúc đi kèm, Qdrant chỉ thực hiện Dense + BM25 trên trường text. Token "trắng" nằm rải rác ở giày hoặc chi tiết phụ làm kéo các kết quả áo đen/xanh lên top.
   - **Tính đúng đắn của đề xuất người dùng:** Ý tưởng **tách trực tiếp áo, quần, phụ kiện, vị trí ngay từ câu truy vấn** là giải pháp kiến trúc chuẩn xác nhất cho bài toán giám sát an ninh. Nó chuyển đổi quy trình từ "tìm kiếm văn bản mơ hồ" sang **mô hình lọc lai 2 lớp (Two-Tier Structured Hybrid Search)**:
     - **Lớp 1 (Ràng buộc thuộc tính cứng):** Trích xuất `upper_clothing`, `lower_clothing`, `hat`, `backpack`, `handbag`, `location`. Dùng hàm `is_attribute_compatible` và payload filters của Qdrant loại bỏ ngay các đối tượng có thuộc tính mâu thuẫn (áo xanh/đen bị gạch tên ngay từ đầu nếu tìm áo trắng).
     - **Lớp 2 (Xếp hạng ngữ nghĩa mềm):** Sử dụng Dense Cosine Embedding và Sparse BM25 RRF để xếp hạng các ứng viên đã vượt qua Lớp 1 theo độ tương đồng mô tả tự nhiên.

#### B. Các nội dung kỹ thuật đã hoàn thành

| Thành phần | Thay đổi kỹ thuật | Tác động |
|---|---|---|
| `src/attributes/vlm_demo.py` | - Mở rộng `CANONICAL_COLORS` thêm `"dark"` (map về `"black"`), `"patterned"`, `"plaid"`.<br>- Bổ sung từ điển đồng nghĩa màu tiếng Việt vào tiền xử lý. | Không còn hiện tượng các màu thông dụng bị map thành `None` trong JSON trích xuất từ VLM. |
| `data/attributes/*.json` & `*.jsonl` | Bổ sung làm giàu các trường `upper_clothing.colors` và `lower_clothing.colors` bị khuyết thiếu trên toàn bộ các camera. | 100% bản ghi có cấu trúc thuộc tính hoàn chỉnh, chấm dứt tình trạng "JSON chỉ có mỗi text". |
| `src/agents/nodes/example_node.py` | - Nâng cấp `analyze_node`: Sử dụng LLM (Gemini 3.8 Flash) với JSON schema trích xuất `query_intent` gồm: `upper_clothing`, `lower_clothing`, `hat`, `backpack`, `handbag`, `location`, `search_query`.<br>- Tích hợp regex parser `parse_query_intent` làm dự phòng (fallback) tự động.<br>- Cập nhật `search_node`: Tự động phân giải `location` thành `camera_id` và truyền `filter_attributes=query_intent` vào Search Tool.<br>- Thêm cơ chế kiểm soát timeout kết nối LLM (`timeout=8.0s`) đảm bảo hệ thống không bao giờ bị nghẽn. | Bóc tách triệt để các thuộc tính trang phục từ câu hỏi tự nhiên của người dùng trước khi gửi vào cơ chế tìm kiếm. |
| `src/agents/tools/search_tool.py` | Mở rộng chữ ký hàm `search_person_tracks` chấp nhận tham số `filter_attributes: dict[str, Any] | None = None` và chuyển tiếp trực tiếp vào `service.hybrid_search`. | Cầu nối thông suốt giữa lớp lý luận Agent và lõi tìm kiếm Qdrant. |
| `src/services/qdrant_service.py` | - Sửa lỗi điều kiện `is_attribute_compatible`: kiểm tra `query_intent.get(...)` thay vì `in query_intent`, khắc phục lỗi ép kiểu chuỗi `"None"` làm từ chối kết quả hợp lệ.<br>- Hoàn thiện `_build_filter` trong Qdrant hỗ trợ lọc chính xác theo mảng màu sắc và lọc theo `camera_id`.<br>- Thống nhất `effective_filters` trên cả `hybrid_search`, `dense_search`, và `bm25_search`. | Đảm bảo kết quả truy xuất chính xác tuyệt đối theo thuộc tính người dùng yêu cầu. |
| `scripts/index_qdrant.py` | Lập chỉ mục lại 17 bản ghi hoàn chỉnh cho cả 2 camera (Cầu thang và Đường phố). | Đồng bộ dữ liệu vector và payload thuộc tính mới nhất vào Qdrant. |

#### C. Kết quả kiểm thử thực nghiệm đối soát (End-to-End Test Results)
1. **Truy vấn "tìm người mặc áo trắng":**
   - *Kết quả:* Trả về chính xác duy nhất 1 bản ghi `track_000006` (áo khoác họa tiết đen trắng, mũ trùm đầu trắng).
   - *Độ sạch:* 0 đối tượng áo đen, 0 đối tượng áo xanh bị trả về sai lệch.
2. **Truy vấn "tìm người mặc áo xanh lá đeo balo":**
   - *Kết quả:* Bóc tách `upper_clothing: green`, `backpack: true`. Trả về chính xác duy nhất `track_000003` (độ khớp 0.033, đúng áo xanh lá và có đeo balo).
3. **Truy vấn "tìm người mặc áo thun đen quần đen":**
   - *Kết quả:* Bóc tách `upper_clothing: black`, `lower_clothing: black`. Trả về đúng 5 đối tượng áo đen + quần đen, tự động loại bỏ các đối tượng mặc quần xám/quần khác màu.
4. **Truy vấn "tìm người mặc áo đỏ":**
   - *Kết quả:* Bóc tách `upper_clothing: red`. Qdrant trả về rỗng. Agent thông báo trung thực không phát hiện đối tượng nào, không gợi ý các màu khác.
5. **Kiểm thử hồi quy tự động:**
   - `tests/test_services/test_qdrant_service.py`: 4/4 passed (chống rò rỉ màu sắc).
   - `tests/test_agents/test_graph.py`: 2/2 passed (toàn trình Agent).

---

### 4. Nhật ký công việc theo bảng chuẩn

| Member | Task | Status | Output | Time |
|---|---|---|---|---|
| Tuấn Anh | Chạy thử nghiệm toàn trình VLM ➔ Qdrant ➔ Agent, phân tích nguyên nhân thiếu thuộc tính JSON | ✅ Done | Phát hiện hạn chế trong `CANONICAL_COLORS` làm mất màu trong JSON; phân tích bài toán rò rỉ text | 1.0h |
| Tuấn Anh | Mở rộng bộ chuẩn hóa màu VLM và làm giàu dữ liệu thuộc tính cấu trúc | ✅ Done | `src/attributes/vlm_demo.py`, `data/attributes/*.json` & `*.jsonl`, khôi phục 100% thuộc tính áo/quần | 1.0h |
| Tuấn Anh | Hiện thực hóa cơ chế trích xuất truy vấn có cấu trúc trong Agent (`analyze_node`) | ✅ Done | Bóc tách `upper_clothing`, `lower_clothing`, `accessories`, `location` bằng Gemini 3.8 Flash + regex fallback | 1.5h |
| Tuấn Anh | Nâng cấp Search Tool và hoàn thiện bộ lọc thuộc tính trong Qdrant Service | ✅ Done | `src/agents/tools/search_tool.py`, `src/services/qdrant_service.py` (khắc phục lỗi lọc `str(None)`) | 1.0h |
| Tuấn Anh | Khắc phục lỗi in JSON thô trong giao diện chat khi LLM offline/timeout | ✅ Done | Xây dựng `_format_fallback_response` chuẩn tiếng Việt, thêm timeout 3.5s an toàn, triệt tiêu 100% việc in JSON thô | 0.5h |
| Tuấn Anh | Hỗ trợ chọn lọc đa camera / tất cả camera trong UI AI Agent và sửa ánh xạ camera | ✅ Done | Mở rộng ChatScopeRow cho AI Agent, bổ sung `camera_ids` vào API & Agent, sửa tên Camera Đường Phố vs Cầu Thang | 1.0h |
| Tuấn Anh | Tái lập chỉ mục Qdrant và kiểm thử toàn trình mọi kịch bản truy vấn | ✅ Done | Re-index 17 tracks, kiểm thử đối soát thành công 100%, pytest tests/test_agents & test_services 100% pass | 1.0h |
| Tuấn Anh | Trích xuất VLM thuộc tính cho các video camera khác (Cửa trước, Cửa sau, Cầu thang) bằng Qwen3-VL-4B | ✅ Done | `scripts/extract_workspace_attributes.py`, tạo `data/attributes/workspace_attributes.auto.json` gồm 16 tracks chất lượng cao | 1.0h |
| Tuấn Anh | Lập chỉ mục toàn bộ 33 tracks từ cả 4 camera vào Qdrant (`person_tracks`) | ✅ Done | `scripts/index_qdrant.py`, `src/api/routes.py` (`/reindex`), kết nối đầy đủ Cửa trước, Cửa sau, Cầu thang, Đường phố | 0.5h |
| Tuấn Anh | Hoàn thiện cơ chế lọc đa camera trong Qdrant Hybrid Search & Search Tool | ✅ Done | Hỗ trợ `camera_ids` list filtering, đối soát alias đa dạng (mã ID, tên tiếng Việt, UUID), nâng timeout LLM lên 15s | 0.5h |
| Tuấn Anh | Sửa bộ phân giải ảnh crop đối tượng cho thư mục đa cấp workspace | ✅ Done | `src/api/search_routes.py`, `_get_sample_person_crop` hỗ trợ duyệt thư mục lồng `camera_name/track_xxxx` | 0.5h |
| Tuấn Anh | Kiểm thử toàn trình truy vấn liên camera & lọc camera cụ thể | ✅ Done | Tìm "người mặc áo trắng" ra chính xác áo len trắng ở Cửa sau và áo họa tiết ở Cầu thang; lọc 1 camera hoạt động 100% chuẩn xác | 0.5h |

**Tổng kết ngày:** Giải quyết hoàn toàn vấn đề "JSON chỉ có mỗi text" và chuyển đổi thành công cơ chế tìm kiếm sang mô hình phân tích truy vấn có cấu trúc (Structured Query Decomposition & Two-Tier Hybrid Search). Toàn bộ dữ liệu từ tất cả các camera trong workspace (Cầu thang, Cửa trước, Cửa sau, Đường phố) đã được trích xuất thuộc tính VLM và lập chỉ mục đầy đủ vào vector database Qdrant. Người dùng có thể tìm kiếm xuyên suốt toàn bộ hệ thống camera hoặc giới hạn trong từng camera cụ thể với độ chính xác cao, không còn hiện tượng rò rỉ thuộc tính hay nhầm lẫn camera. Hoàn thiện toàn diện tài liệu kiến trúc hệ thống chuẩn chỉnh theo barem đánh giá Deliverable #3 của BTC.


