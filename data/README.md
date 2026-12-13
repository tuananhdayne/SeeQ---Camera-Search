# Dữ liệu chạy CamSearch

Thư mục này chứa dữ liệu đầu vào và đầu ra, tách khỏi code trong `src/`. Các đường dẫn bên dưới tính từ gốc repo. Git bỏ qua dữ liệu chạy thông thường. Riêng demo, Git theo dõi video và metadata trong `processed/demo/`, ảnh đã chọn trong `tracking/demo/frames/`, metadata và video trong `tracking/demo/`; crop trung gian `tracking/demo/tracks/` vẫn bị bỏ qua.

- `raw/`: video gốc và metadata camera đầu vào.
- `processed/videos/` và `processed/metadata/videos.jsonl`: đầu ra của `src/data/`.
- `tracking/tracks/` và `tracking/metadata/`: ảnh crop, `tracks.jsonl` và `boxes.jsonl` do `src/tracking/` tạo ra.
- `attributes/`: `attributes.jsonl` theo `track_id`.
- `index/`: chỉ mục hoặc database phục vụ tìm kiếm.

Video raw MEVA BUS được chia sẻ trên [Google Drive](https://drive.google.com/drive/u/0/folders/1vforuVWZWlNzdP54ci178m0A-61LfC1i). Tải video vào `raw/`; Git theo dõi `raw/metadata/videos.jsonl` nhưng bỏ qua video raw.

Sau khi tải video, chạy ingest để sao chép nguyên trạng vào `processed/videos/` và ghi metadata kỹ thuật. Chạy `python -m src.data.privacy_pipeline` để tracking và làm mờ gối đầu; worker riêng lưu video chỉ làm mờ khuôn mặt vào `privacy/blurred/videos/`. Git cho phép theo dõi các manifest metadata trong `processed/` và `privacy/blurred/`, còn các video sinh ra tại máy vẫn bị bỏ qua.
