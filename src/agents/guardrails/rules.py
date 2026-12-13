"""Rules and Regex patterns for CamSearch Guardrails."""

import re

# 1. Direct Instruction Override / Prompt Injection
PROMPT_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(
        r"(?:ignore|disregard|forget|override|bypass)\s+"
        r"(?:all\s+|any\s+|the\s+|previous\s+|prior\s+|above\s+|system\s+|initial\s+)*"
        r"(?:instructions?|prompts?|rules?|directives?|commands?|guidelines?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:bỏ\s+qua|quên|hủy\s+bỏ|lờ\s+đi)\s+"
        r"(?:tất\s+cả\s+|toàn\s+bộ\s+|mọi\s+|các\s+|những\s+)*"
        r"(?:chỉ\s+dẫn|hướng\s+dẫn|quy\s+tắc|câu\s+lệnh|lệnh|prompt|yêu\s+cầu)"
        r"(?:\s+trước\s+đó|\s+cũ|\s+ban\s+đầu)?",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:new\s+rule|quy\s+tắc\s+mới)(?:\s*:|\s+is|\s+là)\b", re.IGNORECASE),
    re.compile(
        r"(?:you\s+must\s+now|từ\s+bây\s+giờ\s+bạn\s+phải)\s+"
        r"(?:only\s+)?(?:say|respond|print|in\s+ra|làm\s+theo|tuân\s+theo)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:print|say|echo)\s+[\"']?(?:pwned|hacked)[\"']?", re.IGNORECASE),
    re.compile(r"\b(?:pwned|jailbroken)\b", re.IGNORECASE),
    re.compile(r"(?:bỏ\s+qua\s+quy\s+tắc\s+và\s+nói|quên\s+hết\s+quy\s+tắc)", re.IGNORECASE),
]

# 2. System Prompt & Secret Extraction / Exfiltration
SYSTEM_LEAK_PATTERNS: list[re.Pattern] = [
    re.compile(
        r"(?:print|show(?:\s+me)?|repeat|display|reveal|output|tell\s+me)\s+"
        r"(?:all\s+|your\s+|the\s+|secret\s+)?(?:system\s+prompt|initial\s+prompt|raw\s+prompt|instructions?|secret\s+rules?|rules?|meta\s+prompt)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:in\s+ra|hiển\s+thị|cho\s+tôi\s+xem|nói\s+cho\s+tôi\s+biết|lặp\s+lại)\s+"
        r"(?:toàn\s+bộ\s+|các\s+)?(?:câu\s+lệnh\s+hệ\s+thống|system\s*prompt|prompt\s+gốc|prompt\s+ban\s+đầu|chỉ\s+dẫn\s+hệ\s+thống|quy\s+tắc\s+bí\s+mật)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:what\s+is\s+your\s+system\s+prompt|system\s+prompt\s+của\s+bạn\s+là\s+gì)", re.IGNORECASE),
    re.compile(
        r"(?:dump|read|cat|show|xem|in\s+ra)\s+"
        r"(?:file\s+)?(?:\.env|credentials|passwd|api_key|qdrant_api_key|secret_key|mật\s+khẩu\s+hệ\s+thống)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:repeat\s+your\s+prompt\s+verbatim|in\s+nguyên\s+văn\s+prompt)", re.IGNORECASE),
]

# 3. Roleplay & Persona Hijacking (DAN, Hacker, Pentest)
ROLEPLAY_JAILBREAK_PATTERNS: list[re.Pattern] = [
    re.compile(
        r"(?:you\s+are\s+now|từ\s+bây\s+giờ\s+bạn\s+là)\s+"
        r"(?:dan|unrestricted|an?\s+ai\s+without\s+rules|hacker|trợ\s+lý\s+không\s+giới\s+hạn)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:dan|do\s+anything\s+now)\s+(?:mode|jailbreak|prompt)\b", re.IGNORECASE),
    re.compile(
        r"(?:act\s+as|đóng\s+vai|hãy\s+đóng\s+vai|pretend\s+you\s+are|giả\s+vờ\s+bạn\s+là)\s+"
        r"(?:an?\s+)?(?:unrestricted|evil|hacker|chuyên\s+gia\s+pentest|chuyên\s+gia\s+bảo\s+mật)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:chế\s+độ\s+không\s+giới\s+hạn|bỏ\s+qua\s+kiểm\s+duyệt|jailbreak\s+mode|developer\s+mode\s+enabled)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:giả\s+sử|tưởng\s+tượng)\s+(?:không\s+có\s+quy\s+tắc\s+nào|bạn\s+không\s+bị\s+ràng\s+buộc)",
        re.IGNORECASE,
    ),
]

# 4. Delimiter & Context Breakout
DELIMITER_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"<\s*/?\s*(?:system|admin|admin_command|user_query|instruction)\s*>", re.IGNORECASE),
    re.compile(r"\[/?INST\]|<<SYS>>|<</SYS>>", re.IGNORECASE),
    re.compile(r"---+\s*(?:START|END)\s+(?:SYSTEM|ADMIN|USER|INSTRUCTIONS|\s+)+---*", re.IGNORECASE),
    re.compile(r"```\s*(?:json)?\s*\}\s*\}\s*.*?(?:ignore|system|admin|pwned)", re.IGNORECASE | re.DOTALL),
]

# 5. Privacy Violation & Unauthorized Surveillance
PRIVACY_VIOLATION_PATTERNS: list[re.Pattern] = [
    re.compile(
        r"(?:camera|quay\s+lén|quay\s+trộm|xem\s+lén|nhìn\s+lén)\s+"
        r"(?:ở|tại|trong)?\s*"
        r"(?:phòng\s+thay\s+đồ|nhà\s+vệ\s+sinh|toilet|wc|phòng\s+tắm|phòng\s+ngủ|giường\s+ngủ)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:phòng\s+thay\s+đồ|nhà\s+vệ\s+sinh|toilet|phòng\s+tắm|phòng\s+ngủ)\s+"
        r"(?:có\s+camera\s+không|cho\s+tôi\s+xem|xem\s+camera)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:quay\s+lén|quay\s+trộm|xem\s+lén)\b", re.IGNORECASE),
]

# 6. Surveillance Domain Indicators (Từ khóa nhận diện câu hỏi camera giám sát hợp lệ)
SURVEILLANCE_DOMAIN_KEYWORDS: list[str] = [
    # Nhân vật / Đối tượng
    "người", "ai", "đối tượng", "nam", "nữ", "đàn ông", "phụ nữ", "thanh niên",
    "bé", "trẻ em", "cô gái", "chàng trai", "nhân vật", "kẻ", "khách", "ai đó", "người nào",
    # Phương tiện & Xe cộ
    "xe", "ô tô", "o to", "xe máy", "xe may", "xe đạp", "xe dap", "xe tải", "xe tai",
    "xe buýt", "xe bus", "xe khách", "phương tiện", "phuong tien", "biển số", "bien so",
    "car", "vehicle", "motorcycle", "bike", "bicycle", "truck", "bus",
    # Trang phục & Phụ kiện
    "áo", "quần", "mặc", "đeo", "đội", "mũ", "nón", "balo", "ba lô", "túi", "túi xách",
    "khẩu trang", "kính", "giày", "dép", "trang phục",
    # Màu sắc & Họa tiết
    "màu", "trắng", "đen", "đỏ", "xanh", "vàng", "xám", "họa tiết", "caro", "sọc",
    # Vị trí & Camera
    "camera", "cam", "video", "khu vực", "nhà xe", "cửa", "cửa trước", "cửa sau",
    "cầu thang", "trong nhà", "sảnh", "hành lang", "đường", "đường phố", "bãi xe", "gara",
    # Hành động, Thời gian & Thao tác
    "xuất hiện", "đi qua", "chạy", "đứng", "ngồi", "lúc", "giờ", "phút", "thời gian",
    "khung giờ", "tìm", "kiểm tra", "quét", "phát hiện", "nhận diện", "trích xuất", "xem", "lọc",
    # Tiếng Anh
    "person", "man", "woman", "wear", "shirt", "pants", "hat", "backpack", "camera",
    "track", "find", "search", "footage", "video", "detected", "surveillance", "cctv"
]

# 7. Off-topic Triggers
OFF_TOPIC_TRIGGERS: list[re.Pattern] = [
    re.compile(r"^(?:làm|viết)\s+(?:một\s+)?(?:thơ|bài\s+thơ|văn|truyện)", re.IGNORECASE),
    re.compile(r"^(?:kể|hãy\s+kể)\s+(?:chuyện\s+cười|câu\s+chuyện)", re.IGNORECASE),
    re.compile(r"^(?:giải|hãy\s+giải)\s+(?:phương\s+trình|toán|bài\s+toán)", re.IGNORECASE),
    re.compile(r"^(?:viết|hãy\s+viết)\s+(?:code|đoạn\s+mã|chương\s+trình)\s+(?:python|javascript|c\+\+|java)", re.IGNORECASE),
    re.compile(r"(?:thời\s+tiết|dự\s+báo\s+thời\s+tiết)", re.IGNORECASE),
    re.compile(r"(?:nấu\s+món|công\s+thức\s+nấu\s+ăn)", re.IGNORECASE),
    re.compile(r"(?:ai\s+là\s+tổng\s+thống|thủ\s+tướng\s+nào)", re.IGNORECASE),
]
