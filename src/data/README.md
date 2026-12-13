# Data — người 1

Ingest sao chép video raw nguyên trạng vào `data/processed/videos/` và tạo metadata. Detect/tracking giữ nguyên logic của commit `395b6c85c26235d14651858784280145510fd866`.

```bash
python -m src.data.ingest
python -m src.data.download_scrfd  # Cài model đã pin và kiểm tra checksum
python -m src.data.download_plate  # YOLOX biển số, Apache-2.0, kiểm tra checksum
python -m src.data.privacy_pipeline
# Dữ liệu demo:
python -m src.data.privacy_pipeline --demo
```

## Làm mờ chạy gối đầu

Bộ điều phối chạy tracking tuần tự từng video bằng script hiện có. Khi video 1 hoàn tất, một process riêng làm mờ video 1 trong lúc tracking video 2. Chỉ có một worker làm mờ; hàng đợi chứa đường dẫn, không chứa frame. Worker đọc snapshot bbox riêng nên không phụ thuộc file metadata đang bị lượt tracking tiếp theo ghi lại. Kết thúc pipeline, `tracks.jsonl` và `boxes.jsonl` chứa kết quả của tất cả video đã tracking hoàn tất. Không chạy hai pipeline cùng lúc trên cùng thư mục đầu ra.

Với video tải lên qua workspace, Compose chạy hai tiến trình RQ riêng (`tracking`, `privacy`), mỗi loại một job tại một thời điểm. API chỉ đưa asset ID vào Redis; hai worker đọc video độc lập. Privacy dùng SCRFD 960 (ngưỡng 0,3) quét toàn frame mỗi 10 frame, YOLO head 640 (ngưỡng 0,2) bổ sung mỗi 15 frame, và optical flow theo dõi vùng giữa các lần quét; YOLOX tìm biển số toàn frame mỗi 10 frame. Biển số mới được dò ngược tối đa 60 frame để che những frame trước lượt phát hiện đầu tiên. Trạng thái phân tích và làm mờ lưu riêng trong asset. API video chỉ trả bản đã làm mờ; khi chưa xong trả HTTP 409. Redis bật AOF; backend rà soát job thiếu sau khởi động và mỗi 60 giây. `library.json` được khóa giữa các tiến trình khi ghi. Qdrant chạy thành dịch vụ nội bộ để API và tracking worker không cùng mở kho embedded.

Trên VPS 2 core/6 GB, Compose giới hạn số luồng nội bộ của OpenCV/BLAS và tracking, nhưng hai worker vẫn có thể tranh CPU khi cùng chạy. Chạy một worker mỗi loại và chỉ đưa tối đa 3 job tracking đang chạy/chờ vào hàng đợi; privacy xử lý theo thứ tự upload. Cần đo lại trên chính VPS trước khi đặt CPU quota cứng. Các chỉ mục Qdrant embedded cũ không tự chuyển sang dịch vụ Qdrant mới: cần nạp lại từ dữ liệu nguồn sau khi triển khai.

Triển khai mới: `docker compose up -d --build`. [YOLO head](../../data/models/HEAD_MODEL.md) được lưu trong repo và kiểm tra SHA-256 khi privacy worker khởi động. [OpenLPR YOLOX](https://huggingface.co/faisalthaheem/open-lpr-models) được tải và kiểm tra SHA-256 khi worker khởi động; worker không nhận job nếu thiếu model hoặc checksum sai. Redis và Qdrant chỉ mở trên mạng Compose nội bộ. Nếu VPS đã có chỉ mục Qdrant embedded ở `data/index/qdrant`, hãy sao lưu và nạp lại chỉ mục vào dịch vụ Qdrant trước khi chuyển lưu lượng tìm kiếm.

Lệnh `python -m src.data.privacy_pipeline` ở trên vẫn là luồng SCRFD cũ để xử lý tập video có metadata tracking. Các tùy chọn `--face-*` dưới đây chỉ áp dụng cho lệnh đó, không áp dụng cho video upload qua workspace.

Các tùy chọn: `--face-input-size 640`, `--face-score 0.3`, `--face-threads 1`, `--full-scan-every 15`, `--pixel-block-size 18`, `--face-margin 0.1`, `--face-model PATH`, `--tracking-model PATH`. Giới hạn luồng SCRFD và encoder để giảm tranh CPU; mức ảnh hưởng hiệu năng chưa được benchmark. Không thay đổi tham số detect/tracking mặc định. Cần `ffmpeg` trong PATH và dependencies trong `requirements.txt`. Model SCRFD không tự tải khi pipeline đang chạy. Cài trước bằng `python -m src.data.download_scrfd`; lệnh này tải riêng theo yêu cầu và chỉ cài model khi SHA-256 khớp giá trị đã pin. Máy chạy pipeline cần có sẵn file model tại `data/models/scrfd_2.5g.onnx` hoặc truyền `--face-model`.

## Video và ảnh phục vụ tìm kiếm

Video H.264 lưu tại `data/privacy/blurred/videos/<source-key>.mp4`, giữ số frame, FPS và kích thước; audio nếu có được mã hóa AAC. Source key dựa trên đường dẫn, kích thước và mtime file nguồn. File chỉ được công bố sau khi encoder hoàn tất và kiểm tra số frame. Dữ liệu công việc riêng ở `data/privacy/jobs/<source-key>/`.

API video kết quả tìm kiếm chỉ trả bản làm mờ đã hoàn tất, trả HTTP 409 nếu chưa có; không tự trả video gốc. Player dùng `start_ms`–`end_ms` của đối tượng thay cho khoảng ±15 giây quanh bằng chứng. Đây là giới hạn phát trên video chung, chưa tạo file clip riêng cho từng track.

API ảnh kết quả chạy YOLO head 640 và YOLOX toàn ảnh trên ảnh bằng chứng rồi cache tại `data/privacy/blurred/images/<source-key>.jpg`. Ảnh đã cache được trả ngay; tối đa một ảnh mới được xử lý cùng lúc. Các yêu cầu cùng một ảnh chia sẻ kết quả cache. Ảnh gốc vẫn phục vụ attributes/index. Nếu thiếu model hoặc xử lý ảnh lỗi, API trả 503. Source key đã tăng phiên bản để không dùng lại cache của cách làm mờ cũ.

Video và ảnh sinh ra được bỏ qua bởi Git. Không thêm trường vào metadata raw/processed.
