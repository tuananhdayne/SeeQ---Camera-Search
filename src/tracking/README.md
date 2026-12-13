# Tracking — người 2

Code Python ở thư mục này phát hiện đối tượng, theo dõi qua các frame, gán `track_id`, lưu bbox và ảnh crop đại diện.

**Đầu vào:** video trong `data/processed/videos/` và metadata trong `data/processed/metadata/videos.jsonl`. Chúng do code `src/data/` tạo ra.

**Đầu ra tracking:** ảnh crop trong `data/tracking/tracks/`, cùng `data/tracking/metadata/tracks.jsonl` và `data/tracking/metadata/boxes.jsonl`. Mỗi track liên kết với `video_id` và `camera_id`.

**Đầu ra chọn lọc cho attributes:** ảnh đối tượng ở các frame đại diện trong `data/tracking/frames/` và metadata `data/tracking/metadata/frames.jsonl`. Mỗi đối tượng được chọn tối đa 3 frame, liên kết với `track_id`. Số đối tượng trong `frames.jsonl` có thể ít hơn `tracks.jsonl` vì các track chỉ có bbox quá nhỏ hoặc quá ít frame đạt chuẩn sẽ bị loại. Module `src/attributes/` dùng ảnh và metadata này để phân tích thuộc tính.
**Đầu vào demo:** video trong `data/processed/demo/videos/` và metadata trong `data/processed/demo/metadata/videos.jsonl`. Chúng do tracking tự tạo để test.

**Đầu ra tracking demo:** ảnh crop trong `data/tracking/demo/tracks/`, cùng `data/tracking/demo/metadata/tracks.jsonl` và `data/tracking/demo/metadata/boxes.jsonl`.

**Đầu ra chọn lọc demo cho attributes:** ảnh đối tượng ở các frame đại diện trong `data/tracking/demo/frames/` và metadata `data/tracking/demo/metadata/frames.jsonl`. Quy tắc chọn lọc và liên kết `track_id` giống luồng thường.

**Chạy demo từ gốc repo** (cài dependencies trong `requirements.txt` trước):

```powershell
python src/tracking/YOLOv8_ByteTrack.py --demo
python src/tracking/select_frames.py --demo
```

`YOLOv8_ByteTrack.py` đọc từng dòng trong `data/processed/demo/metadata/videos.jsonl`, đối chiếu FPS và kích thước với video, rồi xuất ảnh crop định kỳ từ frame gốc (mặc định cách nhau ít nhất 30 frame cho mỗi track), video có bbox trong `data/tracking/demo/videos/`, cùng `tracks.jsonl` và `boxes.jsonl`. `track_id` ghép từ `camera_id`, `video_id` và số thứ tự track được xuất ra (liên tiếp theo thứ tự xuất hiện). Trường `bytetrack_id` giữ ID nội bộ của ByteTrack để đối chiếu; các ID này có thể nhảy số. `--target-id` lọc theo `bytetrack_id`. Các đường dẫn `crop_dir`, `representative_crop`, `crop_path` trong JSONL tính từ `data/tracking/demo/`. Có thể chọn một video bằng cách truyền đường dẫn video làm đối số đầu tiên; mỗi lần chạy sẽ ghi lại các file JSONL đầu ra.

`select_frames.py` đọc `videos.jsonl`, `tracks.jsonl`, `boxes.jsonl` và lấy ảnh đối tượng trực tiếp từ video gốc. Mặc định script bỏ bbox nhỏ hơn 48×96 px hoặc dưới 0,5% diện tích frame; một track cần ít nhất 5 frame đạt điều kiện. Các frame còn lại được chấm theo confidence, diện tích bbox, độ rõ (phương sai Laplacian) và độ sáng; chọn tối đa 3 frame có điểm cao, cách nhau ít nhất 12 frame. Có thể chỉnh các ngưỡng bằng `--min-width`, `--min-height`, `--min-area-ratio`, `--min-candidates`, `--max-frames` và `--min-gap`. Chạy không có `--demo` để dùng các đường dẫn của luồng thường.

Mỗi dòng `frames.jsonl` có `track_id`, `camera_id`, `video_id`, `frame_id`, `timestamp`, `bbox`, `confidence`, `rank`, các chỉ số chất lượng và `frame_path` tính từ thư mục `data/tracking/` (hoặc `data/tracking/demo/`). `rank: 1` là ảnh được đánh giá tốt nhất của track. Một track bị loại hoàn toàn sẽ không có dòng nào trong `frames.jsonl`.

Metadata của `video1.mp4` là dữ liệu giả lập để thử luồng demo: `camera_id` và `start_time` không phản ánh nguồn/thời gian ghi hình thật; `anonymized: null` nghĩa là chưa xác minh. FPS và kích thước được đọc từ video. Git theo dõi video và metadata đầu vào demo, các ảnh đã chọn trong `tracking/demo/frames/`, metadata và video đầu ra demo; crop trung gian trong `tracking/demo/tracks/` vẫn bị bỏ qua.
