import asyncio
import json
import logging
import re
from typing import Any

from src.agents.state import AgentState
from src.services.llm import get_llm
from src.services.qdrant_service import parse_query_intent

logger = logging.getLogger(__name__)


def _clean_json_markdown(text: str) -> str:
    """Loại bỏ markdown code fences ```json ... ``` nếu LLM trả về."""
    clean = text.strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        clean = "\n".join(lines).strip()
    return clean


COLOR_VI: dict[str, str] = {
    "black": "đen",
    "dark": "tối màu",
    "white": "trắng",
    "blue": "xanh dương",
    "green": "xanh lá",
    "red": "đỏ",
    "yellow": "vàng",
    "gray": "xám",
    "orange": "cam",
    "pink": "hồng",
    "purple": "tím",
    "brown": "nâu",
    "beige": "be",
    "plaid": "kẻ caro",
    "patterned": "họa tiết",
}


def _color_to_vi(c: Any) -> str:
    if not c:
        return ""
    if isinstance(c, list):
        return " - ".join(COLOR_VI.get(str(item).lower().strip(), str(item)) for item in c if item)
    val = str(c).lower().strip()
    if "," in val:
        parts = [p.strip() for p in val.split(",") if p.strip()]
        return " - ".join(COLOR_VI.get(p, p) for p in parts)
    if "-" in val:
        parts = [p.strip() for p in val.split("-") if p.strip()]
        return " - ".join(COLOR_VI.get(p, p) for p in parts)
    return COLOR_VI.get(val, val)



def extract_remove_fields(query: str) -> list[str]:
    """Trích xuất các trường thuộc tính cần xóa khi intent là REMOVE."""
    q_l = query.lower()
    fields: list[str] = []
    if re.search(r"\b(?:áo|upper|ao)\b", q_l):
        fields.append("upper_clothing")
    if re.search(r"\b(?:quần|lower|quan)\b", q_l):
        fields.append("lower_clothing")
    if re.search(r"\b(?:mũ|nón|hat|mu|non)\b", q_l):
        fields.append("hat")
    if re.search(r"\b(?:balo|ba\s*lô|backpack)\b", q_l):
        fields.append("backpack")
    if re.search(r"\b(?:túi|túi\s*xách|handbag|bag)\b", q_l):
        fields.append("handbag")
    if re.search(r"\b(?:giày|dép|shoes)\b", q_l):
        fields.append("shoes")
    if re.search(r"\b(?:bến\s*xe|trong\s*nhà|sau\s*nhà|cổng|cửa|camera|địa\s*điểm|vị\s*trí|khu\s*vực)\b", q_l):
        fields.append("camera_ids")
    return fields


SHOW_ALL_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(?:cứ\s+)?(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?(?:xem|coi|hiển\s+thị|show|mở|liệt\s+kê)\b", re.IGNORECASE),
    re.compile(r"\b(?:xem|coi|hiển\s+thị|show)\s+(?:hết|all|tất\s+cả|toàn\s+bộ|đi|luôn|ra|với|nào|kết\s+quả|danh\s+sách)\b", re.IGNORECASE),
    re.compile(r"\b(?:tất\s+cả|toàn\s+bộ|hết\s+luôn|xem\s+hết\s+đi)\b", re.IGNORECASE),
    re.compile(r"\b(?:ok|oke|okie|được|đồng\s+ý|tiếp\s+tục|vẫn\s+xem|vẫn\s+tìm|cứ\s+tìm|cứ\s+xem)\b", re.IGNORECASE),
]

REMOVE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(?:bỏ|xóa|xoá|hủy|huỷ|loại\s+bỏ|thôi\s+không)\s+(?:(?:điều\s+kiện|đặc\s+điểm|bộ\s+lọc|tiêu\s+chí)\s+)?(.+)", re.IGNORECASE),
    re.compile(r"\b(?:không\s+cần|bỏ\s+qua)\s+(?:điều\s+kiện|áo|quần|mũ|nón|balo|ba\s+lô|giày|túi|kính|xe|bến\s+xe|trong\s+nhà|sau\s+nhà|camera)\b", re.IGNORECASE),
    re.compile(r"\b(?:bỏ|xóa|xoá)\s+(?:áo|quần|mũ|nón|balo|ba\s+lô|giày|túi|kính|xe|bến\s+xe|trong\s+nhà|sau\s+nhà|camera)\b", re.IGNORECASE),
]

UPDATE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(?:đổi|thay|chuyển|sửa)\s+(?:(?:áo|quần|mũ|nón|balo|ba\s+lô|giày|túi|màu|điều\s+kiện)\s+)?(.+?)\s+(?:sang|thành|bằng|qua)\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:không\s+phải|chứ\s+không\s+phải)\s+(.+?)\s+mà\s+là\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:áo|quần|mũ|nón|balo|giày|túi)\s+(.+?)\s+(?:cơ|chứ|nhé|nha|ạ)\b", re.IGNORECASE),
]

EXPLICIT_ADD_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b(?:thêm|bổ\s+sung)\s+(?:(?:điều\s+kiện|đặc\s+điểm|thuộc\s+tính|tiêu\s+chí)\s+)?(.+)", re.IGNORECASE),
    re.compile(r"\b(?:lọc\s+tiếp|lọc\s+thêm|tìm\s+tiếp|tìm\s+thêm)\s+(?:(?:những\s+người|người|kết\s+quả)\s+)?(.+)", re.IGNORECASE),
    re.compile(r"^(?:và|với|cùng|kèm\s+theo|đồng\s+thời|với\s+lại)\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:còn|có\s+thêm)\s+(?:(?:đội|mặc|đeo|mang|đi)\s+)?(.+?)\s*(?:không|nữa\s+không|nữa)\b", re.IGNORECASE),
]

SPECIFIC_ATTR_PATTERN: re.Pattern = re.compile(
    r"\b(?:quần|áo|mũ|nón|giày|balo|ba\s+lô|túi|kính|xe|ô\s+tô|xe\s+máy)\b", re.IGNORECASE
)


def classify_turn_intent(query: str, state: AgentState) -> tuple[str, list[str]]:
    """Xác định turn_intent và danh sách trường cần xóa (nếu là REMOVE).

    Quy tắc phân loại:
    1. SHOW_ALL: Người dùng yêu cầu xem hết / xem tất cả kết quả trước đó.
    2. REMOVE: Người dùng yêu cầu bỏ/xóa một điều kiện ('Bỏ điều kiện áo đỏ', 'Bỏ mũ đỏ', 'Không cần balo nữa', 'Bỏ điều kiện bến xe').
    3. UPDATE: Người dùng yêu cầu thay đổi/đổi điều kiện ('Đổi áo đỏ thành áo xanh', 'Thay áo đỏ bằng áo trắng', 'Áo xanh cơ').
    4. ADD (Explicit): Có từ khóa bổ sung rõ ràng ('Thêm điều kiện đội mũ đỏ', 'Lọc tiếp những người đội mũ đỏ', 'Và đội mũ đỏ', 'Người đó còn đội mũ đỏ không?').
    5. NEW_SEARCH (Standalone / Independent Search):
       Bất kỳ câu truy vấn tìm kiếm đầy đủ, độc lập nào ('Tìm người đội mũ đỏ', 'Thôi tìm cho tôi người đi giày trắng', 'Kiếm ai mặc áo xanh', 'Cho tôi xem người đi giày đen', 'Có ai đeo balo đỏ không').
       Nguyên tắc: Một câu truy vấn tìm kiếm đầy đủ, độc lập thì MẶC ĐỊNH là NEW_SEARCH, trừ khi có dấu hiệu rõ ràng của ADD/UPDATE/REMOVE.
    6. ADD (Contextual Follow-up):
       Nếu trước đó có thuộc tính (prev_attrs) HOẶC Agent đang chờ bổ sung (awaiting_clarification=True),
       và người dùng đưa ra câu cụt/ngắn gọn bổ sung đặc điểm ('Mũ đỏ', 'Đội mũ đỏ', 'Quần xanh', 'Đeo balo', 'Giày trắng').
    """
    q_lower = query[:500].lower().strip()

    # 1. SHOW_ALL
    has_specific_attr = bool(SPECIFIC_ATTR_PATTERN.search(q_lower))
    if any(pat.search(q_lower) for pat in SHOW_ALL_PATTERNS) and not has_specific_attr:
        return ("SHOW_ALL", [])

    # 2. REMOVE
    if any(pat.search(q_lower) for pat in REMOVE_PATTERNS):
        return ("REMOVE", extract_remove_fields(q_lower))

    # 3. UPDATE
    if any(pat.search(q_lower) for pat in UPDATE_PATTERNS):
        return ("UPDATE", [])

    # 4. ADD (Explicit)
    if any(pat.search(q_lower) for pat in EXPLICIT_ADD_PATTERNS):
        return ("ADD", [])

    # 5. NEW_SEARCH (Standalone / Independent Search hoặc Domain Switch)
    # Đổi chủ đề phải xóa bộ lọc cũ, tránh trộn điều kiện người và xe.
    active_domain = state.get("active_domain") or "person"
    is_vehicle_query = bool(
        re.search(r"\b(?:xe|ô\s*tô|oto|xe\s*máy|xe\s*tải|xe\s*buýt|xe\s*đạp|phương\s*tiện)\b", q_lower)
    )
    is_person_query = bool(
        re.search(r"\b(?:người|ai|đàn\s*ông|phụ\s*nữ|cô\s*gái|chàng\s*trai)\b", q_lower)
    )
    if active_domain == "person" and is_vehicle_query and not any(
        word in q_lower for word in ("lái", "chở", "dắt")
    ):
        return ("NEW_SEARCH", [])
    if active_domain == "vehicle" and is_person_query and not is_vehicle_query:
        return ("NEW_SEARCH", [])

    # Hỗ trợ cả các từ đệm hội thoại tự nhiên: "Thôi tìm...", "Thế tìm...", "Vậy tìm...", "Tìm cho tôi..."
    standalone_search_patterns = [
        r"^(?:thôi\s+|thôi\s*thì\s+|thế\s+|thế\s*thì\s+|vậy\s+|vậy\s*thì\s+|à\s+|ừ\s+|vậy\s+cho\s+)?(?:hãy\s+)?(?:tìm|kiếm|tìm\s*kiếm|truy\s*tìm|cho\s+(?:tôi|mình|em|anh|chị)\s+xem|cho\s+xem|xem|check|kiểm\s*tra|soi|tìm\s*giúp|tìm\s*hộ)\s+(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?(?:người|ai|đối\s*tượng|kẻ|hình\s*ảnh|xe|ô\s*tô|xe\s*máy|phương\s*tiện)\b",
        r"^(?:có\s+ai|ai|có\s+người\s+nào|người\s+nào|thấy\s+ai|thấy\s+người)\b",
        r"\b(?:tìm|kiếm)\s+(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?(?:người|ai|đối\s*tượng|xe)\s+(?:mặc|đội|đeo|đi|mang|lái|chạy|màu)\b",
        r"\b(?:tìm|kiếm)\s+(?:cho\s+(?:tôi|mình|em|anh|chị)\s+)?(?:người|ai|đối\s*tượng)\s+(?:khác|mới)\b",
        r"\b(?:tìm|kiếm|check|soi|xem|cho\s+(?:tôi|mình|em|anh|chị)\s+xem)\s+(?:giúp|hộ)?\s*(?:xem\s+)?(?:có\s+)?(?:xe|ô\s*tô|xe\s*máy|người|ai|đối\s*tượng)\b",
        r"\b(?:thôi|để\s*sau|bỏ\s*qua|chuyển\s*sang|thay\s*vì)\s*(?:người|xe)\b",
    ]
    if any(re.search(pat, q_lower) for pat in standalone_search_patterns):
        return ("NEW_SEARCH", [])

    # 6. ADD (Contextual Follow-up)
    # Nếu câu KHÔNG phải câu độc lập đầy đủ (không có 'tìm người...', 'kiếm ai...'),
    # mà chỉ là cụm đặc điểm ngắn gọn trả lời cho Agent ('Mũ đỏ', 'Đội mũ đỏ', 'Quần xanh', 'Đeo balo')
    is_awaiting = bool(state.get("awaiting_clarification"))
    prev_attrs = state.get("search_attributes") or {}
    if (is_awaiting or prev_attrs) and has_specific_attr:
        return ("ADD", [])

    # 7. Default: NEW_SEARCH
    return ("NEW_SEARCH", [])


async def analyze_node(state: AgentState) -> dict:
    """Phân tích câu hỏi người dùng bằng LLM: bóc tách cấu trúc (người vs phương tiện) và phân tích ngữ nghĩa đa lượt."""
    query = state.get("query", "")
    q_lower = query.lower().strip()

    prev_attrs = state.get("search_attributes") or {}
    prev_intent = (state.get("metadata", {}).get("query_intent") if state.get("metadata") else {}) or {}

    rule_intent, rule_remove_fields = classify_turn_intent(query, state)

    # 1. Kiểm tra intent SHOW_ALL nếu người dùng yêu cầu xem toàn bộ danh sách kết quả trước đó
    if rule_intent == "SHOW_ALL" and (
        prev_attrs
        or prev_intent
        or state.get("awaiting_clarification")
        or state.get("last_search_query")
    ):
        updated_intent = dict(prev_intent) if prev_intent else {}
        if prev_attrs:
            if not updated_intent.get("upper_clothing") and prev_attrs.get("upper_clothing"):
                uc = prev_attrs["upper_clothing"]
                updated_intent["upper_clothing"] = uc.get("colors", [None])[0] if isinstance(uc, dict) and uc.get("colors") else (uc[0] if isinstance(uc, list) else uc)
            if not updated_intent.get("lower_clothing") and prev_attrs.get("lower_clothing"):
                lc = prev_attrs["lower_clothing"]
                updated_intent["lower_clothing"] = lc.get("colors", [None])[0] if isinstance(lc, dict) and lc.get("colors") else (lc[0] if isinstance(lc, list) else lc)
            for acc in ("hat", "backpack", "handbag", "shoes"):
                if updated_intent.get(acc) is None and prev_attrs.get(acc) is not None:
                    ac_val = prev_attrs[acc]
                    if isinstance(ac_val, dict):
                        updated_intent[acc] = (ac_val.get("colors") or [ac_val.get("present", True)])[0]
                    else:
                        updated_intent[acc] = ac_val
        updated_intent.setdefault("object_type", state.get("active_domain", "person"))
        updated_intent["show_all_confirmed"] = True
        last_q = state.get("last_search_query") or query
        last_search_q = (state.get("metadata") or {}).get("search_query") or last_q
        return {
            "analysis": f"Người dùng yêu cầu hiển thị toàn bộ kết quả cho truy vấn: '{last_q}'.",
            "active_domain": state.get("active_domain", "person"),
            "search_attributes": prev_attrs,
            "last_search_query": last_q,
            "awaiting_clarification": False,
            "show_all_confirmed": True,
            "turn_intent": "SHOW_ALL",
            "search_results": {},
            "metadata": {
                **(state.get("metadata") or {}),
                "original_query": last_q,
                "attributes": prev_attrs,
                "query_intent": updated_intent,
                "search_query": last_search_q,
                "show_all_confirmed": True,
            },
        }

    try:
        guard_info = state.get("guardrail_info") or {}
        guard_details = guard_info.get("details") or {}
        target_class = guard_details.get("target_class")
        fallback_intent = parse_query_intent(query)
        if not target_class:
            if fallback_intent.get("object_type") == "vehicle" or fallback_intent.get("object_classes"):
                target_class = "vehicle"
            elif fallback_intent.get("object_type") == "person":
                target_class = "person"
            else:
                target_class = state.get("active_domain", "person")

        llm = get_llm()
        if target_class == "vehicle" or fallback_intent.get("object_type") == "vehicle" or fallback_intent.get("object_classes"):
            prompt = (
                f"Bạn là chuyên gia phân tích truy vấn phương tiện an ninh giám sát camera (SEEQ Vehicle Intent Parser).\n"
                f"Yêu cầu tìm kiếm của người dùng: '{query}'\n\n"
                f"Nhiệm vụ của bạn là bóc tách chính xác các thuộc tính phương tiện (loại xe, màu xe, biển số, vị trí) để truy xuất dữ liệu camera.\n"
                f"Trả về DUY NHẤT một chuỗi JSON hợp lệ (không kèm văn bản nào khác ngoài JSON) có cấu trúc sau:\n"
                f"{{\n"
                f'  "analysis": "Đoạn văn ngắn gọn (1-2 câu) tóm tắt yêu cầu nhận dạng phương tiện, nêu rõ loại xe/màu sắc/vị trí nếu có",\n'
                f'  "query_intent": {{\n'
                f'    "object_type": "vehicle",\n'
                f'    "object_classes": ["danh sách các loại xe tiếng Anh: car, motorcycle, bicycle, bus, truck"],\n'
                f'    "vehicle_colors": ["danh sách màu tiếng Anh: black, dark, white, red, blue, green, gray, yellow, brown, beige, orange, purple, pink"] hoặc null,\n'
                f'    "plate_text": "biển số nếu người dùng nêu rõ hoặc null",\n'
                f'    "location": "tên khu vực (ví dụ: ngoài đường, đường phố, nhà xe, bãi xe, cổng) hoặc null"\n'
                f'  }},\n'
                f'  "search_query": "câu truy vấn ngắn gọn đặc trưng phương tiện phục vụ tìm kiếm vector/BM25"\n'
                f"}}"
            )
        else:
            prev_context_hint = ""
            if prev_attrs and state.get("active_domain") == "person":
                prev_context_hint = (
                    f"\n--- NGỮ CẢNH TÌM KIẾM TRƯỚC ĐÓ ---\n"
                    f"Các thuộc tính đang lọc: {json.dumps(prev_attrs, ensure_ascii=False)}\n"
                    f"Xác định 'turn_intent' của câu mới '{query}':\n"
                    f"- 'NEW_SEARCH': Một câu truy vấn tìm kiếm đầy đủ, độc lập (ví dụ: 'Tìm người đội mũ đỏ', 'Kiếm ai mặc áo xanh', 'Tìm người khác'). BẮT BUỘC coi là NEW_SEARCH và xóa hết thuộc tính cũ!\n"
                    f"- 'ADD': Nếu người dùng bổ sung thêm đặc điểm (ví dụ: 'Thêm điều kiện đội mũ đỏ', 'Lọc tiếp những người đội mũ đỏ', hoặc bổ sung ngắn gọn 'Mũ đỏ', 'Quần xanh').\n"
                    f"- 'UPDATE': Nếu người dùng muốn sửa đổi/thay thế đặc điểm đã có (ví dụ: 'Đổi áo đỏ thành áo xanh', 'Thay áo đỏ bằng áo trắng', 'Áo xanh cơ').\n"
                    f"- 'REMOVE': Nếu người dùng muốn bỏ bớt điều kiện (ví dụ: 'Bỏ điều kiện áo đỏ', 'Bỏ mũ đỏ', 'Không cần balo nữa'). Liệt kê các trường cần bỏ vào 'remove_fields'.\n"
                )

            prompt = (
                f"Bạn là chuyên gia phân tích truy vấn an ninh giám sát camera (SEEQ Intent Parser).\n"
                f"Yêu cầu tìm kiếm của người dùng: '{query}'\n"
                f"{prev_context_hint}\n"
                f"Nhiệm vụ của bạn là bóc tách chính xác các thuộc tính ngoại hình (áo, quần, giày, mũ, balo, túi xách, vị trí) để truy xuất dữ liệu camera.\n"
                f"Quy tắc nghiêm ngặt:\n"
                f"- Sử dụng bộ 13 màu chuẩn tiếng Anh: black, dark, white, gray, red, orange, yellow, green, blue, purple, pink, brown, beige.\n"
                f"- Nếu mô tả tối màu không rõ cụ thể, bắt buộc trả về 'dark', KHÔNG được đoán mò là 'black'.\n"
                f"- Áo hỗ trợ thêm: patterned (họa tiết, hoa văn), plaid (kẻ caro, sọc).\n"
                f"- Hiểu từ đồng nghĩa linh hoạt nhưng phải trả nhãn chuẩn tiếng Anh.\n"
                f"- QUY TẮC BẮT BUỘC: Nếu người dùng KHÔNG nhắc đến mũ, balo, túi xách, giày, hoặc màu quần thì BẮT BUỘC để giá trị là null. Tuyệt đối KHÔNG gán false trừ khi người dùng nói rõ 'không đội mũ', 'không đeo balo', 'không mang túi xách'.\n"
                f"- Giữ nguyên câu truy vấn gốc trong original_query.\n\n"
                f"Trả về DUY NHẤT một chuỗi JSON hợp lệ (không kèm văn bản nào khác ngoài JSON) có cấu trúc sau:\n"
                f"{{\n"
                f'  "turn_intent": "NEW_SEARCH / ADD / UPDATE / REMOVE",\n'
                f'  "remove_fields": ["danh sách trường cần bỏ nếu turn_intent là REMOVE, ví dụ upper_clothing, hat, backpack"],\n'
                f'  "original_query": "{query}",\n'
                f'  "analysis": "Đoạn văn ngắn gọn (1-2 câu) tóm tắt yêu cầu nhận dạng",\n'
                f'  "attributes": {{\n'
                f'    "upper_clothing": {{"colors": ["tên màu"]}} hoặc null,\n'
                f'    "lower_clothing": {{"colors": ["tên màu"]}} hoặc null,\n'
                f'    "hat": {{"present": true, "colors": ["tên màu"] hoặc null}} hoặc null,\n'
                f'    "backpack": {{"present": true, "colors": ["tên màu"] hoặc null}} hoặc null,\n'
                f'    "handbag": {{"present": true, "colors": ["tên màu"] hoặc null}} hoặc null,\n'
                f'    "shoes": {{"present": true, "colors": ["tên màu"] hoặc null}} hoặc null\n'
                f'  }},\n'
                f'  "query_intent": {{\n'
                f'    "object_type": "person",\n'
                f'    "upper_clothing": "màu áo hoặc null",\n'
                f'    "lower_clothing": "màu quần hoặc null",\n'
                f'    "shoes": true/false/tên màu hoặc null,\n'
                f'    "hat": true/false/tên màu hoặc null,\n'
                f'    "backpack": true/false/tên màu hoặc null,\n'
                f'    "handbag": true/false/tên màu hoặc null,\n'
                f'    "location": "tên khu vực hoặc null"\n'
                f'  }},\n'
                f'  "search_query": "câu truy vấn ngắn gọn đặc trưng phục vụ tìm kiếm vector/BM25"\n'
                f"}}"
            )

        res = await asyncio.wait_for(llm.ainvoke(prompt), timeout=8.0)
        content_text = _clean_json_markdown(res.content)
        parsed = json.loads(content_text)

        turn_intent = parsed.get("turn_intent") or "NEW_SEARCH"
        # Áp dụng heuristic rule_intent để đảm bảo tính nhất quán tuyệt đối
        if rule_intent in ("NEW_SEARCH", "ADD", "UPDATE", "REMOVE", "SHOW_ALL"):
            turn_intent = rule_intent

        remove_fields = list(rule_remove_fields)
        if turn_intent == "REMOVE":
            parsed_rem = parsed.get("remove_fields") or []
            for rf in parsed_rem:
                if rf not in remove_fields:
                    remove_fields.append(rf)

        analysis = parsed.get("analysis") or f"Phân tích yêu cầu: {query}"
        intent = parsed.get("query_intent") or {}
        parsed_attrs = parsed.get("attributes") or {}
        search_query = parsed.get("search_query") or query

        # Loại bỏ các thuộc tính false mà LLM tự suy diễn nếu người dùng không dùng từ phủ định
        has_negative = any(neg in q_lower for neg in ("không", "chẳng", "k ", "ko ", "without", "no "))
        if not has_negative:
            for acc in ("hat", "backpack", "handbag", "shoes"):
                if intent.get(acc) is False:
                    intent[acc] = None
                if parsed_attrs.get(acc) and isinstance(parsed_attrs[acc], dict) and parsed_attrs[acc].get("present") is False:
                    parsed_attrs[acc] = None

        # Kết hợp với fallback regex nếu không phải lệnh REMOVE
        if turn_intent != "REMOVE":
            if fallback_intent.get("object_classes") or fallback_intent.get("object_type") == "vehicle":
                for k, v in fallback_intent.items():
                    if k not in intent or intent[k] is None:
                        intent[k] = v
                intent["object_type"] = "vehicle"
            else:
                for k, v in fallback_intent.items():
                    if k not in intent or intent[k] is None:
                        intent[k] = v
                intent.setdefault("object_type", fallback_intent.get("object_type", "person"))

        # Chuẩn hóa cấu trúc attributes theo đúng quy chuẩn Schema
        standard_attributes = dict(parsed_attrs)
        if intent.get("upper_clothing") and not standard_attributes.get("upper_clothing"):
            uc = intent["upper_clothing"]
            standard_attributes["upper_clothing"] = {"colors": [uc] if isinstance(uc, str) else uc}
        if intent.get("lower_clothing") and not standard_attributes.get("lower_clothing"):
            lc = intent["lower_clothing"]
            standard_attributes["lower_clothing"] = {"colors": [lc] if isinstance(lc, str) else lc}
        for acc in ("hat", "backpack", "handbag", "shoes"):
            if intent.get(acc) is not None and not standard_attributes.get(acc):
                ac_val = intent[acc]
                if isinstance(ac_val, bool):
                    standard_attributes[acc] = {"present": ac_val, "colors": None}
                elif isinstance(ac_val, str) and ac_val.lower() not in ("true", "false", "yes", "no"):
                    standard_attributes[acc] = {"present": True, "colors": [ac_val]}
                else:
                    standard_attributes[acc] = {"present": True, "colors": None}

        # Áp dụng logic sáp nhập đa lượt (Multi-turn Merging / Reset)
        if turn_intent == "NEW_SEARCH":
            # 1. Reset sạch toàn bộ thuộc tính và intent cũ
            final_attributes = dict(standard_attributes)
            final_intent = dict(intent)
            # 2. Giữ lại bộ lọc toàn cục (camera_ids, time_range) nếu user đã chọn từ popover / UI filter
            if (state.get("metadata") or {}).get("camera_ids"):
                final_intent["camera_ids"] = state["metadata"]["camera_ids"]
            if (state.get("metadata") or {}).get("time_range"):
                final_intent["time_range"] = state["metadata"]["time_range"]
            last_search_query = query
        elif turn_intent == "REMOVE":
            final_attributes = dict(prev_attrs)
            final_intent = dict(prev_intent)
            for f in remove_fields:
                final_attributes.pop(f, None)
                final_intent.pop(f, None)
                if f in ("camera_ids", "camera_name"):
                    final_intent.pop("camera_ids", None)
                    final_intent.pop("camera_name", None)
                    if state.get("metadata"):
                        state["metadata"].pop("camera_ids", None)
            last_search_query = f"Bỏ {', '.join(remove_fields)}"
            rem_parts = []
            for k, v in final_attributes.items():
                if isinstance(v, dict):
                    cols = v.get("colors")
                    if cols:
                        col_str = " ".join(COLOR_VI.get(c, c) for c in cols)
                        vn_field = "áo" if "upper" in k else ("quần" if "lower" in k else k)
                        rem_parts.append(f"{vn_field} {col_str}")
                    elif v.get("present"):
                        vn_acc = "đội mũ" if k == "hat" else ("đeo balo" if k == "backpack" else ("túi xách" if k == "handbag" else "đi giày"))
                        rem_parts.append(vn_acc)
            search_query = "người " + " ".join(rem_parts) if rem_parts else "người"
        elif turn_intent in ("ADD", "UPDATE") and prev_attrs:
            final_attributes = dict(prev_attrs)
            for k, v in standard_attributes.items():
                if v is not None:
                    final_attributes[k] = v
            final_intent = dict(prev_intent)
            for k, v in intent.items():
                if v is not None:
                    final_intent[k] = v

            base_q = state.get("last_search_query", "")
            if turn_intent == "ADD" and base_q:
                if query.lower() not in base_q.lower():
                    last_search_query = f"{base_q}, {query}".strip(", ")
                    search_query = f"{base_q} {query}".strip()
                else:
                    last_search_query = base_q
                    search_query = base_q
            else:
                last_search_query = f"{base_q}, {query}".strip(", ") if base_q else query
        else:
            final_attributes = dict(standard_attributes)
            final_intent = dict(intent)
            last_search_query = query

        final_intent["original_query"] = query
        final_intent["attributes"] = final_attributes

        return {
            "analysis": analysis,
            "active_domain": target_class,
            "search_attributes": final_attributes,
            "last_search_query": last_search_query,
            "awaiting_clarification": False,
            "show_all_confirmed": False,
            "turn_intent": turn_intent,
            "search_results": {},
            "metadata": {
                **(state.get("metadata") or {}),
                "original_query": query,
                "attributes": final_attributes,
                "query_intent": final_intent,
                "search_query": search_query,
                "show_all_confirmed": False,
            },
        }
    except Exception as e:
        logger.warning(f"analyze_node LLM error ({type(e).__name__}): {e or 'timeout'}, falling back to regex")
        turn_intent = rule_intent or "NEW_SEARCH"
        query_for_attrs = query
        if turn_intent == "UPDATE":
            m_update = re.search(r"\b(?:đổi|thay|chuyển|sửa)\s+(?:.+?)\s*(?:sang|thành|bằng|qua)\s*(.+)", query, re.I)
            if m_update:
                query_for_attrs = m_update.group(1).strip()
        elif turn_intent == "ADD":
            m_add = re.search(r"\b(?:thêm|bổ\s*sung|lọc\s*tiếp|lọc\s*thêm|tìm\s*tiếp|tìm\s*thêm)\s+(?:điều\s*kiện|đặc\s*điểm|thuộc\s*tính|tiêu\s*chí|những\s*người|người)?\s*(.+)", query, re.I)
            if m_add:
                query_for_attrs = m_add.group(1).strip()

        fallback_intent = parse_query_intent(query_for_attrs)
        standard_attributes = {}
        if fallback_intent.get("upper_clothing"):
            standard_attributes["upper_clothing"] = {"colors": [fallback_intent["upper_clothing"]]}
        if fallback_intent.get("lower_clothing"):
            standard_attributes["lower_clothing"] = {"colors": [fallback_intent["lower_clothing"]]}
        for acc in ("hat", "backpack", "handbag", "shoes"):
            if fallback_intent.get(acc) is not None:
                ac_v = fallback_intent[acc]
                if isinstance(ac_v, bool):
                    standard_attributes[acc] = {"present": ac_v, "colors": None}
                elif isinstance(ac_v, str) and ac_v.lower() not in ("true", "false", "yes", "no"):
                    standard_attributes[acc] = {"present": True, "colors": [ac_v]}
                else:
                    standard_attributes[acc] = {"present": True, "colors": None}

        if turn_intent == "NEW_SEARCH":
            final_attributes = dict(standard_attributes)
            final_intent = dict(fallback_intent)
            if (state.get("metadata") or {}).get("camera_ids"):
                final_intent["camera_ids"] = state["metadata"]["camera_ids"]
            if (state.get("metadata") or {}).get("time_range"):
                final_intent["time_range"] = state["metadata"]["time_range"]
            last_search_query = query
            search_query = query
        elif turn_intent == "REMOVE":
            final_attributes = dict(prev_attrs)
            final_intent = dict(prev_intent)
            for f in rule_remove_fields:
                final_attributes.pop(f, None)
                final_intent.pop(f, None)
            last_search_query = f"Bỏ {', '.join(rule_remove_fields)}"
            search_query = query
        elif turn_intent in ("ADD", "UPDATE") and prev_attrs:
            final_attributes = dict(prev_attrs)
            for k, v in standard_attributes.items():
                if v is not None:
                    final_attributes[k] = v
            final_intent = dict(prev_intent)
            for k, v in fallback_intent.items():
                if v is not None:
                    final_intent[k] = v
            base_q = state.get("last_search_query", "")
            last_search_query = f"{base_q}, {query}".strip(", ") if base_q else query
            search_query = f"{base_q} {query}".strip() if base_q else query
        else:
            final_attributes = dict(standard_attributes)
            final_intent = dict(fallback_intent)
            last_search_query = query
            search_query = query

        final_intent["original_query"] = query
        final_intent["attributes"] = final_attributes

        return {
            "analysis": f"Yêu cầu tìm kiếm đối tượng có đặc điểm: {query}",
            "active_domain": fallback_intent.get("object_type", "person"),
            "search_attributes": final_attributes,
            "last_search_query": last_search_query,
            "awaiting_clarification": False,
            "show_all_confirmed": False,
            "turn_intent": turn_intent,
            "search_results": {},
            "metadata": {
                **(state.get("metadata") or {}),
                "original_query": query,
                "attributes": final_attributes,
                "query_intent": final_intent,
                "search_query": search_query,
                "show_all_confirmed": False,
            },
        }


async def search_node(state: AgentState) -> dict:
    """Gọi công cụ search_person_tracks để truy vấn vector database Qdrant với bộ lọc thuộc tính đã bóc tách."""
    query = state.get("query", "")
    metadata = state.get("metadata") or {}
    query_intent = metadata.get("query_intent") or parse_query_intent(query)
    search_query = metadata.get("search_query") or query

    error = state.get("error")
    if error:
        return {"search_results": {"status": "error", "message": error}}

    try:
        from src.agents.tools.search_tool import resolve_workspace_camera_ids, search_person_tracks

        # 1. Nhận diện camera nếu user chọn từ UI filter popover
        selected_camera_ids = metadata.get("camera_ids")
        resolved_cams = resolve_workspace_camera_ids(selected_camera_ids) if selected_camera_ids else None
        selected_time_range = metadata.get("time_range")

        # 2. Phân tích địa điểm từ câu hỏi nếu không có lựa chọn camera từ UI
        camera_id = None
        camera_ids = None
        if resolved_cams:
            if len(resolved_cams) == 1:
                camera_id = resolved_cams[0]
            else:
                camera_ids = resolved_cams
        else:
            loc = str(query_intent.get("location") or "").lower().strip()
            q_lower = query.lower()

            # Dynamic camera matching from workspace library catalog
            matched_cams = []
            try:
                from src.config import get_workspace_library_path
                lib_path = get_workspace_library_path()
                if lib_path.is_file():
                    lib_data = json.loads(lib_path.read_text(encoding="utf-8"))
                    for cam in lib_data.get("cameras", []):
                        c_name = str(cam.get("name", "")).strip().lower()
                        if not c_name:
                            continue
                        if c_name in loc or c_name in q_lower or (loc and loc in c_name):
                            matched_cams.append(c_name)
            except Exception:
                pass

            if matched_cams:
                resolved = resolve_workspace_camera_ids(matched_cams)
                if resolved:
                    if len(resolved) == 1:
                        camera_id = resolved[0]
                    else:
                        camera_ids = resolved
            elif "cầu thang" in loc or "thang" in loc or "cầu thang" in q_lower:
                camera_id = "test_cam_001"
            elif "cửa trước" in loc or "cửa trước" in q_lower:
                camera_id = "test_cam_002"
            elif "cửa sau" in loc or "cửa sau" in q_lower:
                camera_id = "test_cam_003"
            elif "nhà xe" in loc or "nhà xe" in q_lower:
                camera_id = "test_cam_004"
            elif "trong nhà" in loc or "trong nhà" in q_lower or "trong_nhà" in loc or "trong_nhà" in q_lower:
                camera_id = "test_cam_005"
            elif "đường phố" in loc or "đường" in loc or "demo" in loc:
                camera_id = "demo_cam_001"

        is_show_all = bool(state.get("show_all_confirmed") or query_intent.get("show_all_confirmed"))
        search_text = search_query if is_show_all else query
        search_limit = 100 if is_show_all else 20

        res_str = await asyncio.to_thread(
            search_person_tracks.invoke,
            {
                "query": search_text,
                "limit": search_limit,
                "camera_id": camera_id,
                "camera_ids": camera_ids,
                "time_range": selected_time_range,
                "filter_attributes": query_intent,
            },
        )
        res_json = json.loads(res_str) if isinstance(res_str, str) else res_str
        is_clarify = isinstance(res_json, dict) and res_json.get("status") == "needs_clarification"
        total_found = res_json.get("total_found", len(res_json.get("tracks", []))) if isinstance(res_json, dict) else 0
        return {
            "search_results": res_json,
            "awaiting_clarification": is_clarify,
            "total_results": total_found,
        }
    except Exception as e:
        logger.exception("search_node error: %s", e)
        return {"search_results": {"status": "error", "message": str(e)}}


def _format_fallback_response(query: str, query_intent: dict[str, Any], search_results: dict[str, Any]) -> str:
    """Tạo phản hồi cứu hộ tự nhiên, chuẩn chỉnh tiếng Việt khi LLM offline hoặc timeout. TUYỆT ĐỐI không in JSON thô."""
    if isinstance(search_results, dict) and search_results.get("status") == "needs_clarification":
        total_found = search_results.get("total_found", 0)
        criteria_parts = []
        if query_intent.get("object_type") == "vehicle" or query_intent.get("vehicle_colors") or query_intent.get("object_classes"):
            if query_intent.get("object_classes"):
                criteria_parts.append(f"loại xe {', '.join(query_intent['object_classes'])}")
            if query_intent.get("vehicle_colors"):
                v_cols = [_color_to_vi(c) for c in query_intent['vehicle_colors']]
                criteria_parts.append(f"màu {', '.join(v_cols)}")
            if query_intent.get("plate_text"):
                criteria_parts.append(f"biển số {query_intent['plate_text']}")
        if query_intent.get("upper_clothing"):
            criteria_parts.append(f"áo màu {_color_to_vi(query_intent['upper_clothing'])}")
        if query_intent.get("lower_clothing"):
            criteria_parts.append(f"quần màu {_color_to_vi(query_intent['lower_clothing'])}")
        if query_intent.get("hat"):
            criteria_parts.append(f"mũ {_color_to_vi(query_intent['hat'])}" if isinstance(query_intent['hat'], str) and query_intent['hat'].lower() not in ("true", "false", "yes", "no") else "đội mũ")
        if query_intent.get("backpack"):
            criteria_parts.append(f"balo {_color_to_vi(query_intent['backpack'])}" if isinstance(query_intent['backpack'], str) and query_intent['backpack'].lower() not in ("true", "false", "yes", "no") else "đeo balo")
        if query_intent.get("handbag"):
            criteria_parts.append(f"túi xách {_color_to_vi(query_intent['handbag'])}" if isinstance(query_intent['handbag'], str) and query_intent['handbag'].lower() not in ("true", "false", "yes", "no") else "mang túi xách")
        if query_intent.get("shoes"):
            criteria_parts.append(f"giày {_color_to_vi(query_intent['shoes'])}" if isinstance(query_intent['shoes'], str) and query_intent['shoes'].lower() not in ("true", "false", "yes", "no") else "đi giày")
        criteria_str = ", ".join(criteria_parts) if criteria_parts else f"'{query}'"
        is_vehicle = (
            query_intent.get("object_type") == "vehicle"
            or bool(query_intent.get("object_classes"))
            or bool(query_intent.get("vehicle_colors"))
        )
        entity_noun = "phương tiện" if is_vehicle else "người"
        suggestions = "(màu xe, vị trí camera/thời gian)" if is_vehicle else "(màu quần, giày, mũ/nón, balo/túi xách, hoặc vị trí camera/thời gian)"

        return (
            "Chào bạn, tôi là AI điều phối giám sát camera (SEEQ Agent).\n\n"
            f"Sau khi rà soát dữ liệu camera, hệ thống phát hiện **{total_found} {entity_noun}** có đặc điểm **{criteria_str}**.\n\n"
            "👉 **Bạn có thể lựa chọn:**\n"
            f"1. **Bổ sung thêm đặc điểm** {suggestions} để thu hẹp kết quả.\n"
            "2. Hoặc yêu cầu: **'Cho tôi xem hết'** (hoặc *'Xem tất cả'*) để xem toàn bộ danh sách kết quả."
        )

    if not isinstance(search_results, dict) or search_results.get("status") != "success":
        msg = search_results.get("message") if isinstance(search_results, dict) else ""
        return f"Chào bạn, tôi là AI điều phối giám sát camera (SEEQ Agent).\n\nHệ thống đã rà soát toàn bộ các camera giám sát nhưng hiện tại chưa phát hiện đối tượng nào phù hợp với yêu cầu: '{query}'. {msg}".strip()

    tracks = search_results.get("tracks", [])
    criteria_parts = []
    if query_intent.get("object_type") == "vehicle" or query_intent.get("vehicle_colors") or query_intent.get("object_classes"):
        if query_intent.get("object_classes"):
            criteria_parts.append(f"loại xe {', '.join(query_intent['object_classes'])}")
        if query_intent.get("vehicle_colors"):
            v_cols = [_color_to_vi(c) for c in query_intent['vehicle_colors']]
            criteria_parts.append(f"màu {', '.join(v_cols)}")
        if query_intent.get("plate_text"):
            criteria_parts.append(f"biển số {query_intent['plate_text']}")
    if query_intent.get("upper_clothing"):
        criteria_parts.append(f"áo màu {_color_to_vi(query_intent['upper_clothing'])}")
    if query_intent.get("lower_clothing"):
        criteria_parts.append(f"quần màu {_color_to_vi(query_intent['lower_clothing'])}")
    if query_intent.get("backpack") is True:
        criteria_parts.append("đeo balo")
    elif query_intent.get("backpack") is False:
        criteria_parts.append("không đeo balo")
    if query_intent.get("hat") is True:
        criteria_parts.append("đội mũ")
    elif query_intent.get("hat") is False:
        criteria_parts.append("không đội mũ")
    if query_intent.get("handbag") is True:
        criteria_parts.append("mang túi xách")
    if query_intent.get("shoes"):
        if isinstance(query_intent["shoes"], str) and query_intent["shoes"].lower() not in ("true", "false", "yes", "no"):
            criteria_parts.append(f"giày màu {query_intent['shoes']}")
        elif query_intent.get("shoes") is True:
            criteria_parts.append("đi giày")
    elif query_intent.get("shoes") is False:
        criteria_parts.append("không đi giày")
    criteria_str = ", ".join(criteria_parts) if criteria_parts else f"'{query}'"
    if not tracks:
        return (
            "Chào bạn, tôi là AI điều phối giám sát camera (SEEQ Agent).\n\n"
            f"Sau khi rà soát dữ liệu từ hệ thống camera giám sát, hiện tại **KHÔNG** phát hiện đối tượng nào có đặc điểm {criteria_str}."
        )

    hard_filter_tracks = [t for t in tracks if t.get("match_group") == "hard_filter"]
    hybrid_tracks = [t for t in tracks if t.get("match_group") != "hard_filter"]

    lines = [
        "Chào bạn, tôi là AI điều phối giám sát camera (SEEQ Agent).\n",
        f"Sau khi rà soát dữ liệu từ hệ thống camera giám sát, hệ thống đã phát hiện **{len(tracks)} trường hợp** phù hợp với yêu cầu của bạn như sau:\n",
    ]

    if hard_filter_tracks:
        lines.append(f"### 🎯 Nhóm 1: Trùng khớp 100% thuộc tính (Hard Filter N/N) — {len(hard_filter_tracks)} đối tượng:")
        for idx, t in enumerate(hard_filter_tracks, 1):
            cam = t.get("camera_name") or t.get("camera_id", "Camera")
            time_range = t.get("time_range", "")
            desc = t.get("description", "")
            time_str = f" (Thời gian: {time_range})" if time_range else ""
            lines.append(f"{idx}. **Camera {cam.title()}**{time_str} | Trùng khớp: `{t.get('match_ratio', 'N/N')}`")
            lines.append(f"   • **Đặc điểm:** {desc}\n")

    if hybrid_tracks:
        lines.append(f"### 🔍 Nhóm 2: Khớp (N-1)/N thuộc tính được xác thực (Hybrid + Rerank) — {len(hybrid_tracks)} đối tượng:")
        for idx, t in enumerate(hybrid_tracks, len(hard_filter_tracks) + 1):
            cam = t.get("camera_name") or t.get("camera_id", "Camera")
            time_range = t.get("time_range", "")
            desc = t.get("description", "")
            score = t.get("rerank_score") or t.get("score")
            score_str = f" | Điểm Rerank: `{score:.4f}`" if score is not None else ""
            time_str = f" (Thời gian: {time_range})" if time_range else ""
            lines.append(f"{idx}. **Camera {cam.title()}**{time_str} | Khớp: `{t.get('match_ratio', '(N-1)/N')}`{score_str}")
            lines.append(f"   • **Đặc điểm:** {desc}\n")

    lines.append("Bạn có thể nhấp vào các khung hình phía dưới để xem lại video chi tiết từng mốc thời gian.")
    return "\n".join(lines)


async def respond_node(state: AgentState) -> dict:
    """Tạo câu trả lời từ analysis và kết quả tìm kiếm thực tế từ Qdrant."""
    query = state.get("query", "")
    analysis = state.get("analysis", "")
    search_results = state.get("search_results", {})
    metadata = state.get("metadata") or {}
    query_intent = metadata.get("query_intent") or {}
    error = state.get("error")

    if error:
        return {"response": f"Lỗi: {error}"}

    # Nếu kết quả yêu cầu làm rõ (ví dụ chỉ có 1 thuộc tính và kết quả > 20 người)
    if isinstance(search_results, dict) and search_results.get("status") == "needs_clarification":
        return {"response": _format_fallback_response(query, query_intent, search_results)}

    try:
        llm = get_llm()
        results_context = ""
        if isinstance(search_results, dict) and search_results.get("status") == "success":
            tracks = search_results.get("tracks", [])
            if tracks:
                results_context = "Các đối tượng tìm thấy trong hệ thống camera:\n"
                for idx, t in enumerate(tracks, 1):
                    cam_display = t.get("camera_name") or t.get("camera_id", "Camera")
                    results_context += (
                        f"{idx}. Track ID: `{t.get('track_id')}` | Camera: {cam_display} | Thời gian: {t.get('time_range')}\n"
                        f"   - Mô tả: {t.get('description')}\n"
                        f"   - Độ khớp (Score): {t.get('score')}\n"
                    )
            else:
                results_context = "Không tìm thấy bất kỳ đối tượng nào khớp với yêu cầu trong dữ liệu camera giám sát."
        else:
            msg = search_results.get("message") if isinstance(search_results, dict) else ""
            results_context = f"Hệ thống không tìm thấy đối tượng nào khớp trong dữ liệu camera. {msg}".strip()

        # Tóm tắt các tiêu chí bóc tách để LLM bám sát (dùng tiếng Việt chuẩn)
        criteria_parts = []
        if query_intent.get("upper_clothing"):
            criteria_parts.append(f"áo màu {_color_to_vi(query_intent['upper_clothing'])}")
        if query_intent.get("lower_clothing"):
            criteria_parts.append(f"quần màu {_color_to_vi(query_intent['lower_clothing'])}")
        if query_intent.get("backpack"):
            if isinstance(query_intent["backpack"], str) and query_intent["backpack"].lower() not in ("true", "false", "yes", "no"):
                criteria_parts.append(f"đeo balo màu {_color_to_vi(query_intent['backpack'])}")
            elif query_intent.get("backpack") is True:
                criteria_parts.append("đeo balo")
        elif query_intent.get("backpack") is False:
            criteria_parts.append("không đeo balo")

        if query_intent.get("hat"):
            if isinstance(query_intent["hat"], str) and query_intent["hat"].lower() not in ("true", "false", "yes", "no"):
                criteria_parts.append(f"đội mũ màu {_color_to_vi(query_intent['hat'])}")
            elif query_intent.get("hat") is True:
                criteria_parts.append("đội mũ")
        elif query_intent.get("hat") is False:
            criteria_parts.append("không đội mũ")

        if query_intent.get("handbag"):
            if isinstance(query_intent["handbag"], str) and query_intent["handbag"].lower() not in ("true", "false", "yes", "no"):
                criteria_parts.append(f"mang túi xách màu {_color_to_vi(query_intent['handbag'])}")
            elif query_intent.get("handbag") is True:
                criteria_parts.append("mang túi xách")
        elif query_intent.get("handbag") is False:
            criteria_parts.append("không mang túi xách")

        if query_intent.get("shoes"):
            if isinstance(query_intent["shoes"], str) and query_intent["shoes"].lower() not in ("true", "false", "yes", "no"):
                criteria_parts.append(f"đi giày màu {_color_to_vi(query_intent['shoes'])}")
            elif query_intent.get("shoes") is True:
                criteria_parts.append("đi giày")
        elif query_intent.get("shoes") is False:
            criteria_parts.append("không đi giày")
        criteria_str = ", ".join(criteria_parts) if criteria_parts else "đặc điểm mô tả"

        tracks = search_results.get("tracks", []) if isinstance(search_results, dict) else []
        if tracks:
            results_context = "Các đối tượng tìm thấy trong hệ thống camera:\n"
            sample_tracks = tracks[:25]
            for idx, t in enumerate(sample_tracks, 1):
                cam_display = t.get("camera_name") or t.get("camera_id", "Camera")
                results_context += (
                    f"{idx}. Track ID: `{t.get('track_id')}` | Camera: {cam_display} | Thời gian: {t.get('time_range')}\n"
                    f"   - Mô tả: {t.get('description')}\n"
                    f"   - Độ khớp (Score): {t.get('score')}\n"
                )

            extra_count_note = ""
            if len(tracks) > len(sample_tracks):
                extra_count_note = (
                    f"\nLƯU Ý QUAN TRỌNG: Hệ thống đã phát hiện chính xác tổng cộng {len(tracks)} đối tượng phù hợp ({criteria_str}). "
                    f"Trên đây là {len(sample_tracks)} đối tượng tiêu biểu đầu tiên; "
                    f"toàn bộ {len(tracks)} đối tượng và video phát hiện đều đã hiển thị đầy đủ trên giao diện để người dùng bấm xem lại.\n"
                )

            prompt = (
                f"Bạn là AI điều phối giám sát camera thông minh (SEEQ Agent).\n"
                f"Yêu cầu của người dùng: '{query}'\n\n"
                f"Phân tích yêu cầu: {analysis}\n"
                f"Tiêu chí tìm kiếm: {criteria_str}\n\n"
                f"HỆ THỐNG ĐÃ TÌM THẤY TỔNG CỘNG {len(tracks)} ĐỐI TƯỢNG PHÙ HỢP:\n"
                f"(Lưu ý: trong camera an ninh, 'áo đen' và 'áo tối màu' là đồng nghĩa và khớp hoàn toàn).\n\n"
                f"{results_context}\n"
                f"{extra_count_note}\n"
                f"Quy tắc phản hồi bằng tiếng Việt:\n"
                f"1. Khẳng định rõ ràng hệ thống đã tìm thấy {len(tracks)} đối tượng phù hợp với yêu cầu ({criteria_str}).\n"
                f"2. Nêu tóm tắt tên Camera, mốc thời gian xuất hiện CHÍNH XÁC theo trường 'Thời gian' được cung cấp, và đặc điểm nhận diện chính xác.\n"
                f"3. TUYỆT ĐỐI KHÔNG được nói rằng 'KHÔNG phát hiện đối tượng nào' vì hệ thống đã tìm thấy {len(tracks)} đối tượng bên trên."
            )
        else:
            prompt = (
                f"Bạn là AI điều phối giám sát camera thông minh (SEEQ Agent).\n"
                f"Yêu cầu của người dùng: '{query}'\n\n"
                f"Phân tích yêu cầu: {analysis}\n"
                f"Tiêu chí tìm kiếm: {criteria_str}\n\n"
                f"Kết quả: Không tìm thấy đối tượng nào khớp trong dữ liệu camera.\n\n"
                f"Hãy thông báo lịch sự bằng tiếng Việt rằng hệ thống đã rà soát toàn bộ camera nhưng hiện tại chưa phát hiện đối tượng nào có đặc điểm {criteria_str}."
            )
        res = await asyncio.wait_for(llm.ainvoke(prompt), timeout=15.0)
        return {"response": res.content}
    except Exception as e:
        logger.warning(f"respond_node LLM error ({type(e).__name__}): {e or 'timeout'}, falling back to formatted response")
        return {"response": _format_fallback_response(query, query_intent, search_results)}
