# Agent và tìm kiếm — người 4

Thư mục này đã chứa khung LangGraph (`graph.py`, `state.py`, `nodes/`, `tools/`). Dùng nó để chuyển câu hỏi tự nhiên thành truy vấn có cấu trúc và điều phối tìm kiếm.

Logic lập chỉ mục, lọc và xếp hạng nên nằm ở `src/services/`; schema truy vấn/kết quả dùng chung đặt tại `src/models/`; endpoint HTTP đặt tại `src/api/`. API trả kết quả theo `track_id` cùng camera, thời gian và điểm xếp hạng.

**Dữ liệu tìm kiếm:** service lập chỉ mục đọc metadata trong `data/tracking/metadata/` và thuộc tính trong `data/attributes/attributes.jsonl`, rồi lưu chỉ mục tại `data/index/`. Agent truy vấn chỉ mục qua service, không đọc dữ liệu từ `src/tracking/` hay `src/attributes/`.
