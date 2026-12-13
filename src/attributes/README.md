# Attributes — người 3

Code Python ở thư mục này nhận ảnh đã được tracking chọn, gửi ảnh cho VLM và trả JSON thuộc tính theo `track_id`.

**Đầu vào:** danh sách ảnh crop của một track và metadata tương ứng (`sample_id`, thời gian, bbox, camera/video/run/track ID). Module tracking cung cấp đầu vào này; module attributes không chọn frame hoặc theo dõi đối tượng.

**Đầu ra:** một JSON theo schema 1.0 gồm metadata, `attributes`, `description` và `evidence`. Demo ghi JSONL vào `data/attributes/`.

Hàm tích hợp là `analyze_track(envelope, image_paths, url=..., api_type="predict")`
trong `vlm_demo.py`. `envelope` chứa các trường metadata và `evidence` theo schema
1.0; `image_paths` là các đường dẫn ảnh theo cùng thứ tự. Hàm trả một JSON đầy
đủ theo schema 1.0 cho track. Công cụ CLI lưu response riêng từng ảnh để kiểm tra. API demo
chỉ nhận một ảnh mỗi lần, nên hàm gọi VLM từng ảnh rồi gộp trong cùng `track_id`.

## Chạy thử VLM với ảnh tracking demo

Điền URL HTTP và tên model vào [`vlm_config.json`](vlm_config.json). Với server
demo, đặt `api_type` là `predict`; URL gốc sẽ tự nối `/predict`. Nếu dùng API
OpenAI-compatible, đặt `api_type` là `openai` và URL đầy đủ tới
`/v1/chat/completions`. Nếu cần API key, đặt biến môi
trường `VLM_API_KEY`; đừng ghi key vào file cấu hình.

Từ gốc repo, chạy một track trước:

```bash
python -m src.attributes.vlm_demo --track-id demo_cam_001_demo_video1_track_000001
```

Bỏ `--track-id` để chạy cả bảy track có frame đại diện. Kết quả tự động theo schema 1.0
được ghi vào `data/attributes/demo_attributes.auto.jsonl`; response riêng từng ảnh
được ghi vào `data/attributes/demo_attributes.auto.raw.jsonl`. Script ghi từng
track ngay khi xong, nên các track đã xử lý vẫn còn nếu lượt chạy dài bị ngắt.
Script lấy camera, video,
thời gian, bbox và đường dẫn ảnh trực tiếp từ tracking metadata; VLM chỉ trả
thuộc tính và mô tả. Các trường không chắc chắn phải là `null`, và mọi nhận
định phải dẫn đúng `sample_id`. Có thể dùng `--url`, `--model` hoặc `--config`
để ghi đè cấu hình khi chạy.

Sau khi xem lại các ảnh, chỉnh `demo_review.json` để loại frame sai track hoặc
ghi nhận kết quả hỏi lại VLM trên một thuộc tính cụ thể. Tái tạo kết quả cuối từ
response đã lưu vào `data/attributes/demo_attributes.jsonl` mà không gọi API thêm:

```bash
python -m src.attributes.review_demo
```
