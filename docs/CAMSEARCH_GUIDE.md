# CamSearch - Hướng dẫn cấu trúc 4 module chính

Tài liệu này mô tả ngắn gọn trách nhiệm, đầu vào, đầu ra và cách sử dụng cơ bản của 4 thư mục chính trong dự án CamSearch.

---

## 1. `data/`

### Mục tiêu
Chuẩn bị dữ liệu video đầu vào cho toàn bộ hệ thống.

### Input
- Video thô từ camera
- Thông tin camera:
  - `camera_id`
  - vị trí hoặc tên camera
  - thời gian ghi hình
- Cấu hình xử lý dữ liệu

### Xử lý chính
- Thu thập / import video
- Gán `camera_id`
- Chuẩn hóa tên file và metadata
- Ẩn danh dữ liệu nếu cần:
  - blur khuôn mặt
  - che thông tin nhạy cảm
- Chuẩn hóa video trước khi đưa sang tracking

### Output
Ví dụ:

```text
data_output/
├── videos/
│   ├── cam_001/
│   │   └── 2026-09-30_08-00-00.mp4
│   └── cam_002/
└── metadata/
    └── videos.jsonl
```

Ví dụ metadata:

```json
{
  "video_id": "cam001_20260930_080000",
  "camera_id": "cam_001",
  "start_time": "2026-09-30T08:00:00",
  "fps": 25,
  "width": 1920,
  "height": 1080,
  "path": "videos/cam_001/2026-09-30_08-00-00.mp4",
  "anonymized": true
}
```

### Quy ước
- Mỗi video phải có `video_id`
- Mỗi camera phải có `camera_id`
- Không để module sau tự suy luận camera hoặc thời gian

---

## 2. `tracking/`

### Mục tiêu
Phát hiện và theo dõi đối tượng trong video, gán `track_id` cho từng đối tượng.

### Input
- Video đã chuẩn hóa từ `data/`
- Metadata video
- Cấu hình detector / tracker

### Xử lý chính
- Object detection
- Multi-object tracking
- Gán `track_id`
- Lưu bounding box theo frame
- Cắt frame / crop đại diện cho từng track nếu cần

### Output
Ví dụ:

```text
tracking_output/
├── tracks/
│   └── cam_001/
│       ├── track_000001/
│       │   ├── 000001.jpg
│       │   ├── 000020.jpg
│       │   └── 000040.jpg
│       └── track_000002/
└── metadata/
    ├── tracks.jsonl
    └── boxes.jsonl
```

Ví dụ track metadata:

```json
{
  "track_id": "cam001_000001",
  "camera_id": "cam_001",
  "video_id": "cam001_20260930_080000",
  "object_type": "person",
  "start_frame": 120,
  "end_frame": 530,
  "start_time": 4.8,
  "end_time": 21.2
}
```

Ví dụ bbox:

```json
{
  "track_id": "cam001_000001",
  "frame_id": 125,
  "timestamp": 5.0,
  "bbox": [320, 180, 510, 620],
  "confidence": 0.91
}
```

### Quy ước
- `track_id` nên chứa `camera_id`
- Không dùng `person_id` như global ID nếu chưa có cross-camera re-identification
- Output phải đủ để module `detect/` đọc trực tiếp

---

## 3. `attributes/`

### Mục tiêu
Phân tích ảnh/crop từ `tracking/` để lấy các thuộc tính của đối tượng.

### Input
- Ảnh / crop theo từng `track_id`
- Metadata tracking
- Bounding box nếu cần
- Model phân tích thuộc tính

### Xử lý chính
- Chọn frame đại diện
- Phân tích thuộc tính
- Tổng hợp kết quả từ nhiều frame
- Lưu confidence cho từng thuộc tính

Ví dụ thuộc tính:

```text
person:
- upper_color
- lower_color
- clothing
- backpack
- hat

vehicle:
- vehicle_type
- color
- license_plate
```

### Output
Ví dụ:

```text
detect_output/
└── attributes.jsonl
```

Ví dụ:

```json
{
  "track_id": "cam001_000001",
  "attributes": {
    "upper_color": "black",
    "lower_color": "blue",
    "backpack": true,
    "hat": false
  },
  "confidence": {
    "upper_color": 0.93,
    "lower_color": 0.87,
    "backpack": 0.91,
    "hat": 0.88
  }
}
```

### Quy ước
- Luôn liên kết kết quả bằng `track_id`
- Ưu tiên lưu confidence
- Không tự đổi tên field giữa các module

---

## 4. `agent/`

### Mục tiêu
Cung cấp giao diện tìm kiếm và chuyển câu hỏi tự nhiên của người dùng thành truy vấn có cấu trúc.

### Input
- Câu hỏi người dùng
- Metadata từ tracking
- Attributes từ `detect/`
- Search index / database

Ví dụ câu hỏi:

```text
Tìm người mặc áo đen, quần xanh xuất hiện ở camera 3 khoảng 8h sáng.
```

### Xử lý chính
- Parse câu hỏi tự nhiên
- Mapping câu hỏi sang query có cấu trúc
- Filter dữ liệu
- Ranking kết quả
- Trả kết quả cho giao diện

Ví dụ structured query:

```json
{
  "object_type": "person",
  "filters": {
    "camera_id": "cam_003",
    "upper_color": "black",
    "lower_color": "blue"
  },
  "time_range": {
    "from": "07:30",
    "to": "08:30"
  }
}
```

### Output
Ví dụ:

```json
{
  "query": "người áo đen quần xanh camera 3",
  "results": [
    {
      "track_id": "cam003_000142",
      "score": 0.91,
      "camera_id": "cam_003",
      "start_time": "08:04:12",
      "end_time": "08:04:28"
    }
  ]
}
```

### Quy ước
- LLM chỉ nên dùng để hiểu câu hỏi / tạo query
- Search engine chịu trách nhiệm filter và ranking
- Không nên để LLM trực tiếp đọc toàn bộ JSON và tự chọn kết quả
- Nên có search index / database ở giữa `detect/` và `agent/`

---

# Luồng dữ liệu tổng thể

```text
data/
  ↓
tracking/
  ↓
detect/
  ↓
search index / database
  ↓
agent/
```

---

# Field dùng chung

Các module nên thống nhất các field chính:

```text
camera_id
video_id
track_id
frame_id
timestamp
bbox
object_type
attributes
confidence
```

Không nên có tình trạng cùng một giá trị nhưng mỗi module đặt một tên khác nhau.

Ví dụ KHÔNG nên:

```text
tracking: track_id
detect: id
agent: person_id
```

Nên thống nhất:

```text
track_id
```

---

# Trách nhiệm từng thành viên

| Thành viên | Thư mục | Trách nhiệm chính |
|---|---|---|
| Người 1 | `data/` | Video, camera metadata, anonymization, preprocessing |
| Người 2 | `tracking/` | Detection, tracking, ID, bbox, crop |
| Người 3 | `attributes/` | Phân tích thuộc tính, confidence, aggregation |
| Người 4 | `agent/` | Query parser, search, ranking, API, UI |

---

# Nguyên tắc làm việc

1. Mỗi module phải có README riêng nếu có cách chạy đặc biệt.
2. Mỗi module phải ghi rõ:
   - Input
   - Output
   - Cách chạy
   - Config cần thiết
3. Không thay đổi schema output mà không báo cho các thành viên còn lại.
4. Ưu tiên JSONL cho dữ liệu lớn thay vì một file JSON duy nhất.
5. Luôn giữ khả năng chạy từng module độc lập.
6. Nên có một video mẫu ngắn để test end-to-end toàn pipeline.

