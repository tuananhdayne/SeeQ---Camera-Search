"""Qdrant Vector Database Service with Hybrid Search (BM25 + Cosine).

Supports:
- Dense Vector: Cosine similarity via SentenceTransformer.
- Sparse Vector: BM25 keyword matching with term-frequency and Qdrant Modifier.IDF.
- Hybrid Search: Reciprocal Rank Fusion (RRF) combining dense and sparse results.
- Embedded local storage (:memory: or ./data/index/qdrant) or remote Qdrant server.
"""

from __future__ import annotations

import functools
import logging
import re
import threading
import time
import uuid
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import get_settings
from src.models.schemas import SearchResultItem
from src.models.vehicle import CLASS_FIELDS, CLASS_LABELS, VEHICLE_CLASSES

logger = logging.getLogger(__name__)

ATTRIBUTE_OBJECT_MISMATCH = -1
MAX_PRIORITIZED_CANDIDATES = 150


def SentenceTransformer(*args, **kwargs):  # noqa: N802 - compatible constructor hook used by integrations/tests
    """Load the encoder library only for embedding work, never structured reads."""
    import torch
    from sentence_transformers import SentenceTransformer as Encoder

    torch.set_num_threads(get_settings().embedding_threads)

    return Encoder(*args, **kwargs)


VI_COLOR_MAP: dict[str, str] = {
    "black": "đen",
    "dark": "tối màu",
    "white": "trắng",
    "blue": "xanh xanh dương",
    "dark blue": "xanh xanh dương đậm xanh",
    "light blue": "xanh nhạt",
    "navy": "xanh navy xanh đậm",
    "green": "xanh lá",
    "gray": "xám grey",
    "grey": "xám gray",
    "plaid": "caro kẻ caro kẻ sọc",
    "patterned": "họa tiết hoa văn",
    "red": "đỏ",
    "yellow": "vàng",
    "pink": "hồng",
    "purple": "tím",
    "orange": "cam",
    "brown": "nâu",
    "beige": "be kem",
}

COLOR_SYNONYMS: dict[str, list[str]] = {
    "blue": [
        "blue",
        "dark blue",
        "light blue",
        "navy",
        "dark_blue",
        "light_blue",
        "xanh",
        "xanh dương",
        "xanh nước biển",
        "xanh lam",
    ],
    "green": ["green", "dark green", "light green", "xanh lá", "xanh lá cây"],
    "black": ["black", "đen"],
    "dark": ["dark", "tối màu", "tối", "sẫm màu"],
    "gray": ["gray", "grey", "dark gray", "light gray", "xám", "ghi"],
    "white": ["white", "trắng"],
    "red": ["red", "đỏ", "dark red", "đỏ đậm", "đỏ tươi", "đỏ thẫm", "hồng đỏ", "maroon", "burgundy"],
    "yellow": ["yellow", "vàng"],
    "pink": ["pink", "hồng"],
    "purple": ["purple", "tím"],
    "orange": ["orange", "cam"],
    "brown": ["brown", "nâu", "nâu đậm", "nâu nhạt", "nâu đất", "da bò"],
    "beige": ["beige", "be", "kem", "màu be"],
    "plaid": ["plaid", "caro", "kẻ caro", "kẻ sọc"],
    "patterned": ["patterned", "họa tiết", "hoa văn", "plaid", "caro"],
}

# black và dark là 2 nhãn độc lập hoàn toàn, không tự động trộn lẫn (dark != black)
SOFT_COLOR_MAP: dict[str, set[str]] = {}

ACC_KEYWORDS: dict[str, str] = {
    "hat": r"(?:mũ|nón|cap|beanie|hat)",
    "backpack": r"(?:ba\s*lô|balo|ba-lô|backpack)",
    "handbag": r"(?:túi\s*xách|túi|handbag)",
    "shoes": r"(?:giày|dép|sneaker|shoes|shoe)",
}

COLOR_PATTERNS: dict[str, str] = {
    "red": r"(?:đỏ|red|đỏ\s+tươi|đỏ\s+thẫm|đỏ\s+đậm)",
    "black": r"(?:đen|black)",
    "dark": r"(?:tối\s+màu|sẫm\s+màu|dark|tối)",
    "white": r"(?:trắng|white)",
    "blue": r"(?:xanh(?![\s-]+(?:lá|lá\s*cây))\s*(?:dương|nước\s*biển|lam)?|blue|navy)",
    "green": r"(?:xanh\s*lá(?:\s*cây)?|green)",
    "yellow": r"(?:vàng|yellow)",
    "gray": r"(?:xám|ghi|gray|grey)",
    "pink": r"(?:hồng|pink)",
    "purple": r"(?:tím|purple)",
    "orange": r"(?:cam|orange)",
    "brown": r"(?:nâu|brown|nâu\s+đậm|nâu\s+nhạt|da\s+bò)",
    "beige": r"(?:be|kem|beige)",
}


class QueryIntent(dict[str, Any]):
    """Attribute mapping with a derived object type for legacy callers.

    Object type is implied by vehicle classes/colors or person attributes, so
    it is exposed through mapping access without becoming an extra serialized
    filter field.
    """

    def __init__(self, *args, inferred_object_type: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._inferred_object_type = inferred_object_type

    def _object_type(self) -> str | None:
        if self._inferred_object_type:
            return self._inferred_object_type
        if dict.get(self, "object_classes") or dict.get(self, "vehicle_colors"):
            return "vehicle"
        person_keys = ("upper_clothing", "lower_clothing", "hat", "backpack", "handbag", "shoes")
        if any(dict.get(self, key) is not None for key in person_keys):
            return "person"
        return None

    def __getitem__(self, key: str) -> Any:
        if key == "object_type" and key not in self:
            value = self._object_type()
            if value is not None:
                return value
        return dict.__getitem__(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "object_type" and key not in self:
            return self._object_type() or default
        return dict.get(self, key, default)


_VEHICLE_CLASS_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("bicycle", re.compile(r"\b(?:xe\s*đạp|bicycle)\b", re.IGNORECASE)),
    ("motorcycle", re.compile(r"\b(?:xe\s*máy|mô\s*tô|motorcycle|xe\s*ga|xe\s*số)\b", re.IGNORECASE)),
    ("bus", re.compile(r"\b(?:xe\s*buýt|xe\s*bus|xe\s*khách|bus)\b", re.IGNORECASE)),
    ("truck", re.compile(r"\b(?:xe\s*tải|truck)\b", re.IGNORECASE)),
    ("car", re.compile(r"\b(?:ô\s*tô|oto|xe\s*hơi|car)\b", re.IGNORECASE)),
]
_VEHICLE_GENERIC_PATTERN = re.compile(r"\b(?:phương\s*tiện)\b", re.IGNORECASE)
_VEHICLE_BARE_XE = re.compile(r"\bxe\b", re.IGNORECASE)
_VEHICLE_EXCLUDED_XE = re.compile(
    r"\b(?:nhà\s+xe|bến\s+xe|xe\s+đạp|xe\s+máy|lái\s+xe|đi\s+xe)\b", re.IGNORECASE
)

_VEHICLE_COLOR_COMPILED: list[tuple[str, re.Pattern]] = [
    (cname, re.compile(rf"(?:màu\s+)?{cpat}\b", re.IGNORECASE))
    for cname, cpat in COLOR_PATTERNS.items()
]

_PERSON_TERMS: tuple[str, ...] = (
    "người", "đàn ông", "phụ nữ", "nam", "nữ", "cô gái", "chàng trai", "thanh niên",
    "bé", "trẻ em", "em bé", "ai đó", "bác", "chú", "anh", "chị", "ông", "bà",
    "áo", "quần", "mũ", "nón", "balo", "ba lô", "túi xách", "giày", "dép",
    "mặc", "đeo", "mang", "đội", "đi giày",
)

_VEHICLE_TERMS: tuple[str, ...] = (
    "xe", "ô tô", "oto", "xe hơi", "xe tải", "xe máy", "xe buýt", "xe bus", "xe đạp",
)


def _matches_any_term(text: str, terms: tuple[str, ...]) -> bool:
    """Linear non-backtracking keyword scanner to prevent ReDoS and CPU spikes."""
    padded = f" {text} "
    for term in terms:
        idx = padded.find(term)
        while idx != -1:
            before_ok = not padded[idx - 1].isalnum()
            after_ok = not padded[idx + len(term)].isalnum()
            if before_ok and after_ok:
                return True
            idx = padded.find(term, idx + 1)
    return False


_PERSON_TERMS_PATTERN: re.Pattern = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(_PERSON_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_VEHICLE_TERMS_PATTERN: re.Pattern = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(_VEHICLE_TERMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_UPPER_PLAID_PATTERN = re.compile(
    r"áo\s+(?:thun|phông|sơ\s*mi|khoác|len|polo|dài\s*tay|ngắn\s*tay)?\s*(?:màu\s+)?(?:kẻ caro|caro|plaid|kẻ sọc)",
    re.IGNORECASE,
)
_UPPER_PATTERNED_PATTERN = re.compile(
    r"áo\s+(?:thun|phông|sơ\s*mi|khoác|len|polo|dài\s*tay|ngắn\s*tay)?\s*(?:màu\s+)?(?:họa tiết|hoa văn|patterned)",
    re.IGNORECASE,
)
_UPPER_COLOR_COMPILED: list[tuple[str, re.Pattern]] = [
    (
        cname,
        re.compile(
            rf"áo\s+(?:thun|phông|sơ\s*mi|khoác|len|polo|dài\s*tay|ngắn\s*tay|gile|chui\s*đầu)?\s*(?:màu\s+)?{cpat}\b",
            re.IGNORECASE,
        ),
    )
    for cname, cpat in COLOR_PATTERNS.items()
]

_LOWER_COLOR_COMPILED: list[tuple[str, re.Pattern]] = [
    (
        cname,
        re.compile(
            rf"quần\s+(?:dài|soóc|ngắn|lửng|đùi|jeans?|bò|âu|tây|kaki|jogger|thun)?\s*(?:màu\s+)?{cpat}\b",
            re.IGNORECASE,
        ),
    )
    for cname, cpat in COLOR_PATTERNS.items()
]


@functools.lru_cache(maxsize=32)
def _compile_accessory_extractor(
    accessory_pattern: str, allow_extra_prefix: str = ""
) -> tuple[re.Pattern, list[tuple[str, re.Pattern, re.Pattern]], re.Pattern]:
    """Biên dịch và cache sẵn các regex trích xuất thuộc tính phụ kiện (mũ, balo, túi xách, giày)."""
    neg_pat = re.compile(
        rf"\b(?:không|chưa)\s+(?:(?:đeo|mang|đội|có)\s+)?(?:{accessory_pattern})\b",
        re.IGNORECASE,
    )
    after_words = (
        rf"(?:{allow_extra_prefix}|có|mang|màu)"
        if allow_extra_prefix
        else r"(?:có|mang|màu)"
    )
    before_words = (
        rf"(?:đeo|mang|đội|có|màu|{allow_extra_prefix})"
        if allow_extra_prefix
        else r"(?:đeo|mang|đội|có|màu)"
    )
    color_pats: list[tuple[str, re.Pattern, re.Pattern]] = []
    for color_name, color_regex in COLOR_PATTERNS.items():
        pat_after = re.compile(
            rf"\b(?:{accessory_pattern})\s+(?:{after_words}\s+){{0,3}}(?:{color_regex})\b",
            re.IGNORECASE,
        )
        pat_before = re.compile(
            rf"\b(?:{color_regex})\s+(?:{before_words}\s+){{0,2}}(?:{accessory_pattern})\b",
            re.IGNORECASE,
        )
        color_pats.append((color_name, pat_after, pat_before))
    presence_pat = re.compile(
        rf"\b(?:{accessory_pattern})\b",
        re.IGNORECASE,
    )
    return neg_pat, color_pats, presence_pat


def parse_query_intent(query: str) -> QueryIntent:
    """Tự động trích xuất các điều kiện thuộc tính cứng từ câu hỏi tự nhiên tiếng Việt."""
    from src.agents.search_parser import interpret
    from src.models.search import SearchScope

    # The parser requires a scope; only class/color are extracted here. Actual
    # camera ownership/filtering is supplied separately by the calling API/tool.
    vehicle = interpret(query, SearchScope(camera_ids=["intent-only"], video_ids=None, time_range=None))
    if vehicle.status == "ok" and vehicle.interpreted_query and vehicle.interpreted_query.object_classes:
        return QueryIntent({
            "object_classes": vehicle.interpreted_query.object_classes,
            "vehicle_colors": vehicle.interpreted_query.vehicle_colors,
        }, inferred_object_type="vehicle")
    clean_q = query[:500].lower()
    attrs: QueryIntent = QueryIntent()

    # Deterministic vehicle extraction is a fallback for short or colloquial
    # queries that the structured parser cannot classify (for example, "tìm xe"
    # or "xe màu đỏ"). Keep object_type for compatibility with the agent and
    # legacy search API while exposing normalized class/color filters.
    detected_classes: list[str] = [
        cls for cls, pat in _VEHICLE_CLASS_PATTERNS if pat.search(clean_q)
    ]
    if not detected_classes and _VEHICLE_GENERIC_PATTERN.search(clean_q):
        detected_classes = ["bicycle", "car", "motorcycle", "bus", "truck"]
    elif not detected_classes and _VEHICLE_BARE_XE.search(clean_q) and not _VEHICLE_EXCLUDED_XE.search(clean_q):
        detected_classes = ["bicycle", "car", "motorcycle", "bus", "truck"]

    if detected_classes:
        attrs["object_classes"] = detected_classes
        vehicle_colors = [
            color_name
            for color_name, pat in _VEHICLE_COLOR_COMPILED
            if pat.search(clean_q)
        ]
        if vehicle_colors:
            attrs["vehicle_colors"] = vehicle_colors
        attrs._inferred_object_type = "vehicle"
        return attrs

    # Xác định object_type (người hay xe) qua linear scanner an toàn, chống ReDoS
    has_person = _matches_any_term(clean_q, _PERSON_TERMS)
    has_vehicle = _matches_any_term(clean_q, _VEHICLE_TERMS)
    if has_person and not has_vehicle:
        attrs._inferred_object_type = "person"
    elif has_vehicle and not has_person:
        attrs._inferred_object_type = "vehicle"

    # 1. Thuộc tính Áo (upper_clothing)
    if _UPPER_PLAID_PATTERN.search(clean_q):
        attrs["upper_clothing"] = "plaid"
    elif _UPPER_PATTERNED_PATTERN.search(clean_q):
        attrs["upper_clothing"] = "patterned"
    else:
        for cname, pat in _UPPER_COLOR_COMPILED:
            if pat.search(clean_q):
                attrs["upper_clothing"] = cname
                break

    # 2. Thuộc tính Quần (lower_clothing)
    for cname, pat in _LOWER_COLOR_COMPILED:
        if pat.search(clean_q):
            attrs["lower_clothing"] = cname
            break

    def _extract_accessory_attribute(text: str, accessory_pattern: str, allow_extra_prefix: str = "") -> str | bool | None:
        """Trích xuất thuộc tính phụ kiện (mũ, balo, túi xách) bằng cách dùng COLOR_PATTERNS toàn cục."""
        neg_pat, color_pats, presence_pat = _compile_accessory_extractor(
            accessory_pattern, allow_extra_prefix
        )
        if not presence_pat.search(text) and not neg_pat.search(text):
            return None

        if neg_pat.search(text):
            return False

        for color_name, pat_after, pat_before in color_pats:
            if pat_after.search(text) or pat_before.search(text):
                return color_name

        if presence_pat.search(text):
            return True

        return None

    # 3. Thuộc tính Balo
    bp_val = _extract_accessory_attribute(clean_q, r"ba\s*lô|balo")
    if bp_val is not None:
        attrs["backpack"] = bp_val

    # 4. Thuộc tính Mũ
    hat_val = _extract_accessory_attribute(clean_q, r"mũ|nón", allow_extra_prefix=r"len|bảo\s+hiểm|lưỡi\s+trai|tai\s+bèo")
    if hat_val is not None:
        attrs["hat"] = hat_val

    # 5. Thuộc tính Túi xách
    hb_val = _extract_accessory_attribute(clean_q, r"túi\s+xách|túi")
    if hb_val is not None:
        attrs["handbag"] = hb_val

    # 6. Thuộc tính Giày (shoes)
    shoes_val = _extract_accessory_attribute(
        clean_q, r"giày|dép", allow_extra_prefix=r"thể\s+thao|sneaker|cao\s+gót|lười|da|bốt|boot"
    )
    if shoes_val is not None:
        attrs["shoes"] = shoes_val

    return attrs


def _merge_query_intent_filters(effective_filters: dict[str, Any], query: str) -> None:
    """Merge parsed filters while materializing the virtual object type internally."""
    intent = parse_query_intent(query)
    detected = dict(intent)
    inferred_object_type = intent.get("object_type")
    if inferred_object_type and "object_type" not in detected:
        detected["object_type"] = inferred_object_type
    for key, value in detected.items():
        if key not in effective_filters or effective_filters[key] is None:
            effective_filters[key] = value
def evaluate_attribute_matches(
    query_intent: dict[str, Any],
    record_attributes: dict[str, Any],
) -> tuple[int, int, dict[str, Any], int]:
    """Đánh giá số lượng điều kiện thuộc tính trùng khớp giữa truy vấn và bản ghi.

    Quy tắc nghiệp vụ:
    - Cả LLM và VLM sử dụng chung schema và bộ 13 màu chuẩn (kèm dark, plaid, patterned).
    - Hard Filter: Khớp chính xác toàn bộ N/N thuộc tính (ví dụ: truy vấn 'black' phải đúng 'black', không lấy 'dark').
    - Hybrid Candidate:
        + Khớp N/N nhưng có thuộc tính mang nhãn tương đồng/chung chung như 'dark' khi hỏi 'black'.
        + Khớp đúng (N - 1)/N thuộc tính khi N > 1.
    - Khớp ít hơn N - 1 hoặc mâu thuẫn: Loại bỏ.

    Trả về:
    - total_conditions (int): N
    - strict_matched (int): M (số điều kiện khớp cứng 100%)
    - match_details (dict): {condition_name: True / "soft" / False}
    - soft_matched (int): S (số điều kiện khớp mềm tương đồng)
    """
    if not query_intent or not record_attributes:
        return 0, 0, {}, 0

    # 1. Hợp nhất trường lồng nhau (attributes) nếu có để tránh truy cập lặp lại nhiều lần
    q: dict[str, Any] = dict(query_intent)
    q_inner = query_intent.get("attributes")
    if isinstance(q_inner, dict):
        for k, v in q_inner.items():
            if k not in q or q[k] is None:
                q[k] = v

    rec: dict[str, Any] = dict(record_attributes)
    rec_inner = record_attributes.get("attributes")
    if isinstance(rec_inner, dict):
        for k, v in rec_inner.items():
            if k not in rec or rec[k] is None:
                rec[k] = v

    # 2. Xác định loại đối tượng mục tiêu (target_obj)
    explicit_target = str(q.get("object_type") or "").lower().strip()
    target_obj = explicit_target
    if not target_obj:
        has_query_vehicle = bool(
            q.get("object_classes")
            or q.get("vehicle_colors")
            or q.get("vehicle_attributes")
            or q.get("plate_text")
            or q.get("plate")
        )
        has_query_person = bool(
            q.get("upper_clothing")
            or q.get("lower_clothing")
            or q.get("backpack")
            or q.get("hat")
            or q.get("shoes")
            or q.get("gender")
        )
        if has_query_vehicle and not has_query_person:
            target_obj = "vehicle"
        elif has_query_person and not has_query_vehicle:
            target_obj = "person"
        else:
            target_obj = ""

    # 3. Xác định loại đối tượng của bản ghi (rec_obj)
    explicit_rec_obj = str(rec.get("object_type") or "").lower().strip()
    rec_obj = explicit_rec_obj
    record_class = str(rec.get("object_class") or "").lower().strip()

    det_id = rec.get("detector_class_id")
    if det_id is not None:
        try:
            det_id_int = int(det_id)
            if det_id_int in VEHICLE_CLASSES and not record_class:
                record_class = VEHICLE_CLASSES[det_id_int]
            elif det_id_int == 0 and not record_class:
                record_class = "person"
        except (ValueError, TypeError):
            pass

    veh_attrs = rec.get("vehicle_attributes")
    has_vehicle_payload = bool(
        veh_attrs
        or record_class in CLASS_FIELDS
        or record_class in VEHICLE_CLASSES.values()
        or rec.get("vehicle_colors")
        or rec.get("plate_text")
        or rec.get("plate")
    )
    has_person_payload = bool(
        rec.get("upper_clothing")
        or rec.get("lower_clothing")
        or rec.get("backpack")
        or rec.get("hat")
        or rec.get("shoes")
    )

    if has_vehicle_payload and not has_person_payload and rec_obj != "vehicle":
        rec_obj = "vehicle"
    elif has_person_payload and not has_vehicle_payload and rec_obj != "person":
        rec_obj = "person"
    elif rec_obj not in {"person", "vehicle"}:
        rec_obj = ""

    # 4. Kiểm tra xung đột loại đối tượng (ATTRIBUTE_OBJECT_MISMATCH)
    # Quy tắc:
    # - Chỉ loại trừ khi có mâu thuẫn tường minh (explicit object_type) giữa query và record.
    # - Nếu target_obj chỉ được suy đoán qua fallback (has_query_vehicle) hoặc bản ghi thiếu trường
    #   object_type / không có bằng chứng mâu thuẫn rõ ràng, không loại trừ nhằm tránh false negatives.
    if explicit_target and explicit_rec_obj and explicit_target != explicit_rec_obj:
        return ATTRIBUTE_OBJECT_MISMATCH, 0, {"object_type": False}, 0
    if explicit_target == "person" and explicit_rec_obj != "person" and has_vehicle_payload and not has_person_payload:
        return ATTRIBUTE_OBJECT_MISMATCH, 0, {"object_type": False}, 0
    if explicit_target == "vehicle" and explicit_rec_obj != "vehicle" and has_person_payload and not has_vehicle_payload and det_id == 0:
        return ATTRIBUTE_OBJECT_MISMATCH, 0, {"object_type": False}, 0

    total = 0
    strict_matched = 0
    soft_matched = 0
    details: dict[str, Any] = {}

    if target_obj == "person":
        # 1. upper_clothing (Áo)
        up_val = q.get("upper_clothing")
        if up_val:
            total += 1
            req_colors: list[str] = []
            if isinstance(up_val, dict):
                req_colors = [str(c).lower().strip() for c in (up_val.get("colors") or [])]
            elif isinstance(up_val, list):
                req_colors = [str(c).lower().strip() for c in up_val]
            elif isinstance(up_val, str):
                req_colors = [up_val.lower().strip()]

            strict_allowed = set()
            soft_allowed = set()
            for rc in req_colors:
                strict_allowed.update(COLOR_SYNONYMS.get(rc, [rc]))
                soft_allowed.update(SOFT_COLOR_MAP.get(rc, set()))

            track_upper = rec.get("upper_clothing") or {}
            t_colors: list[str] = []
            if isinstance(track_upper, dict):
                t_colors = [str(c).lower().strip() for c in (track_upper.get("colors") or [])]
            elif isinstance(track_upper, list):
                t_colors = [str(c).lower().strip() for c in track_upper]
            elif isinstance(track_upper, str):
                t_colors = [track_upper.lower().strip()]

            if any(c in strict_allowed for c in t_colors):
                strict_matched += 1
                details["upper_clothing"] = True
            elif any(c in soft_allowed for c in t_colors):
                soft_matched += 1
                details["upper_clothing"] = "soft"
            else:
                details["upper_clothing"] = False

        # 2. lower_clothing (Quần)
        lo_val = q.get("lower_clothing")
        if lo_val:
            total += 1
            req_colors = []
            if isinstance(lo_val, dict):
                req_colors = [str(c).lower().strip() for c in (lo_val.get("colors") or [])]
            elif isinstance(lo_val, list):
                req_colors = [str(c).lower().strip() for c in lo_val]
            elif isinstance(lo_val, str):
                req_colors = [lo_val.lower().strip()]

            strict_allowed = set()
            soft_allowed = set()
            for rc in req_colors:
                strict_allowed.update(COLOR_SYNONYMS.get(rc, [rc]))
                soft_allowed.update(SOFT_COLOR_MAP.get(rc, set()))

            track_lower = rec.get("lower_clothing") or {}
            t_colors = []
            if isinstance(track_lower, dict):
                t_colors = [str(c).lower().strip() for c in (track_lower.get("colors") or [])]
            elif isinstance(track_lower, list):
                t_colors = [str(c).lower().strip() for c in track_lower]
            elif isinstance(track_lower, str):
                t_colors = [track_lower.lower().strip()]

            if any(c in strict_allowed for c in t_colors):
                strict_matched += 1
                details["lower_clothing"] = True
            elif any(c in soft_allowed for c in t_colors):
                soft_matched += 1
                details["lower_clothing"] = "soft"
            else:
                details["lower_clothing"] = False

        # 3. Phụ kiện & Giày (hat, backpack, handbag, shoes)
        for acc in ("hat", "backpack", "handbag", "shoes"):
            acc_val = q.get(acc)
            if acc_val is None:
                continue

            total += 1
            track_acc = rec.get(acc) or {}
            pres = track_acc.get("present") if isinstance(track_acc, dict) else track_acc
            t_colors = [str(c).lower().strip() for c in (track_acc.get("colors") or [])] if isinstance(track_acc, dict) else []

            desired_pres = None
            desired_colors: list[str] = []
            if isinstance(acc_val, dict):
                desired_pres = acc_val.get("present")
                desired_colors = [str(c).lower().strip() for c in (acc_val.get("colors") or [])]
            elif isinstance(acc_val, bool):
                desired_pres = acc_val
            elif isinstance(acc_val, str):
                if acc_val.lower() in ("true", "yes"):
                    desired_pres = True
                elif acc_val.lower() in ("false", "no"):
                    desired_pres = False
                else:
                    desired_pres = True
                    desired_colors = [acc_val.lower().strip()]

            if desired_pres is not None and pres != desired_pres:
                details[acc] = False
                continue

            if desired_colors:
                strict_allowed = set()
                soft_allowed = set()
                for dc in desired_colors:
                    strict_allowed.update(COLOR_SYNONYMS.get(dc, [dc]))
                    soft_allowed.update(SOFT_COLOR_MAP.get(dc, set()))
                if any(c in strict_allowed for c in t_colors):
                    strict_matched += 1
                    details[acc] = True
                elif any(c in soft_allowed for c in t_colors):
                    soft_matched += 1
                    details[acc] = "soft"
                else:
                    details[acc] = False
            else:
                strict_matched += 1
                details[acc] = True

    elif target_obj == "vehicle":
        # 1. object_classes
        obj_classes = q.get("object_classes")
        if obj_classes:
            total += 1
            target_classes = set(str(c).lower().strip() for c in obj_classes)
            rec_class = str(rec.get("object_class") or "").lower().strip()
            if not rec_class and det_id is not None:
                try:
                    if int(det_id) in VEHICLE_CLASSES:
                        rec_class = VEHICLE_CLASSES[int(det_id)]
                except (ValueError, TypeError):
                    pass
            if rec_class in target_classes:
                strict_matched += 1
                details["object_classes"] = True
            else:
                details["object_classes"] = False

        # 2. vehicle_colors
        req_colors = q.get("vehicle_colors")
        if req_colors:
            total += 1
            strict_allowed = set()
            soft_allowed = set()
            for rc in req_colors:
                rc_clean = str(rc).lower().strip()
                strict_allowed.update(COLOR_SYNONYMS.get(rc_clean, [rc_clean]))
                soft_allowed.update(SOFT_COLOR_MAP.get(rc_clean, set()))

            veh_attrs = rec.get("vehicle_attributes") or {}
            veh_color_obj = veh_attrs.get("color", {}) if isinstance(veh_attrs, dict) else {}
            if not veh_color_obj:
                veh_color_obj = rec.get("vehicle_colors")
            veh_colors = []
            if isinstance(veh_color_obj, dict):
                v_val = veh_color_obj.get("value")
                if isinstance(v_val, list):
                    veh_colors.extend([str(c).lower() for c in v_val])
                elif v_val:
                    veh_colors.append(str(v_val).lower())
            elif isinstance(veh_color_obj, list):
                veh_colors.extend([str(c).lower() for c in veh_color_obj])
            elif isinstance(veh_color_obj, str):
                veh_colors.append(veh_color_obj.lower())

            if any(c in strict_allowed for c in veh_colors):
                strict_matched += 1
                details["vehicle_colors"] = True
            elif any(c in soft_allowed for c in veh_colors):
                soft_matched += 1
                details["vehicle_colors"] = "soft"
            else:
                details["vehicle_colors"] = False

        # 3. plate_text
        plate_req = q.get("plate_text")
        if plate_req:
            total += 1
            plate_req_clean = re.sub(r"[^a-zA-Z0-9]", "", str(plate_req).lower())
            veh_attrs = rec.get("vehicle_attributes") or {}
            rec_plate = (
                (veh_attrs.get("plate_text") if isinstance(veh_attrs, dict) else None)
                or rec.get("plate_text")
                or ""
            )
            rec_plate_clean = re.sub(r"[^a-zA-Z0-9]", "", str(rec_plate).lower())
            if plate_req_clean and plate_req_clean in rec_plate_clean:
                strict_matched += 1
                details["plate_text"] = True
            else:
                details["plate_text"] = False

    return total, strict_matched, details, soft_matched


@functools.lru_cache(maxsize=128)
def _compile_upper_color_pattern(target_color: str) -> re.Pattern:
    upper_pat = r"áo\s+(?:thun|phông|sơ\s*mi|khoác|len|polo|dài\s*tay|ngắn\s*tay|gió|dạ|hoodie|croptop)?\s*(?:màu\s+)?"
    col_pat = COLOR_PATTERNS.get(target_color, rf"(?:{target_color})")
    soft_pats = [COLOR_PATTERNS.get(sc, sc) for sc in SOFT_COLOR_MAP.get(target_color, set())]
    all_col_pat = rf"(?:{col_pat}|{'|'.join(soft_pats)})" if soft_pats else col_pat
    return re.compile(rf"{upper_pat}{all_col_pat}\b", re.IGNORECASE)


@functools.lru_cache(maxsize=128)
def _compile_lower_color_pattern(target_color: str) -> re.Pattern:
    lower_pat = r"quần\s+(?:dài|soóc|ngắn|lửng|đùi|jeans?|bò|âu|tây|kaki|jogger|thun)?\s*(?:màu\s+)?"
    col_pat = COLOR_PATTERNS.get(target_color, rf"(?:{target_color})")
    soft_pats = [COLOR_PATTERNS.get(sc, sc) for sc in SOFT_COLOR_MAP.get(target_color, set())]
    all_col_pat = rf"(?:{col_pat}|{'|'.join(soft_pats)})" if soft_pats else col_pat
    return re.compile(rf"{lower_pat}{all_col_pat}\b", re.IGNORECASE)


@functools.lru_cache(maxsize=256)
def _compile_accessory_color_patterns(acc: str, target_color: str) -> tuple[re.Pattern, re.Pattern]:
    acc_pat = ACC_KEYWORDS.get(acc, acc)
    col_pat = COLOR_PATTERNS.get(target_color, rf"(?:{target_color})")
    pat1 = re.compile(
        rf"\b{acc_pat}\b(?:\s+(?:len|vải|da|dù|vải\s+dù|lưỡi\s+trai|bảo\s+hiểm|rộng\s+vành|quai|đeo|sọc|kẻ|màu)){{0,3}}\s+{col_pat}\b",
        re.IGNORECASE,
    )
    pat2 = re.compile(rf"\b{col_pat}\b(?:\s+(?:sọc|kẻ|màu)){{0,2}}\s+{acc_pat}\b", re.IGNORECASE)
    return pat1, pat2


def is_attribute_compatible(query_intent: dict[str, Any], record_attributes: dict[str, Any]) -> bool:
    """Kiểm tra xem thuộc tính của track có tương thích với ý định tìm kiếm của người dùng hay không.

    Ngăn chặn triệt để việc tìm áo trắng lại trả về người mặc áo đen hoặc áo xanh do trùng token giày/phụ kiện.
    Hỗ trợ kiểm tra cả màu sắc phụ kiện (mũ, balo, túi xách) và loại đối tượng (người vs xe).
    """
    if not query_intent or not record_attributes:
        return True

    # 0. Kiểm tra loại đối tượng (người vs xe)
    if query_intent.get("object_type"):
        target_obj = str(query_intent["object_type"]).lower().strip()
        record_obj = str(record_attributes.get("object_type", "") or "").lower().strip()
        if target_obj:
            if record_obj and record_obj != target_obj:
                return False
            if target_obj == "person" and (record_obj == "vehicle" or record_attributes.get("vehicle_attributes")):
                return False
            if target_obj == "vehicle" and record_obj == "person":
                return False

    # 0.1 Kiểm tra thuộc tính phương tiện (xe cộ)
    if query_intent.get("object_type") == "vehicle" or query_intent.get("vehicle_colors") or query_intent.get("object_classes"):
        # Kiểm tra loại xe
        if query_intent.get("object_classes"):
            target_classes = set(str(c).lower().strip() for c in query_intent["object_classes"])
            rec_class = str(record_attributes.get("object_class", "") or "").lower().strip()
            if rec_class and rec_class not in target_classes:
                return False

        # Kiểm tra màu xe
        req_colors = query_intent.get("vehicle_colors") or ([query_intent["color"]] if query_intent.get("color") else None)
        if req_colors:
            allowed_colors = set()
            for rc in req_colors:
                rc_clean = str(rc).lower().strip()
                allowed_colors.update(COLOR_SYNONYMS.get(rc_clean, [rc_clean]))

            veh_attrs = record_attributes.get("vehicle_attributes", {})
            veh_color_obj = veh_attrs.get("color", {})
            veh_colors = []
            if isinstance(veh_color_obj, dict):
                v_val = veh_color_obj.get("value")
                if isinstance(v_val, list):
                    veh_colors.extend([str(c).lower() for c in v_val])
                elif v_val:
                    veh_colors.append(str(v_val).lower())
            elif isinstance(veh_color_obj, list):
                veh_colors.extend([str(c).lower() for c in veh_color_obj])
            elif veh_color_obj:
                veh_colors.append(str(veh_color_obj).lower())

            if veh_colors:
                if not any(c in allowed_colors for c in veh_colors):
                    return False
            else:
                desc_text = str(record_attributes.get("description", "") or "").lower()
                has_any_color = any(
                    bool(re.search(rf"\b(?:màu\s+)?{COLOR_PATTERNS.get(rc, rc)}\b", desc_text))
                    for rc in req_colors
                )
                if not has_any_color:
                    return False

    # 1. Kiểm tra màu áo (upper_clothing)
    if query_intent.get("upper_clothing"):
        target_color = str(query_intent["upper_clothing"]).lower().strip()
        allowed = set(COLOR_SYNONYMS.get(target_color, [target_color]))
        if target_color in SOFT_COLOR_MAP:
            allowed.update(SOFT_COLOR_MAP[target_color])
        if target_color in ("patterned", "plaid"):
            allowed.update(["patterned", "plaid", "caro", "họa tiết", "hoa văn"])

        track_upper = record_attributes.get("upper_clothing", {})
        track_colors = []
        if isinstance(track_upper, dict):
            track_colors = [str(c).lower() for c in (track_upper.get("colors") or [])]
        elif isinstance(track_upper, list):
            track_colors = [str(c).lower() for c in track_upper]
        elif isinstance(track_upper, str):
            track_colors = [track_upper.lower()]

        if track_colors:
            has_match = any(c in allowed for c in track_colors)
            if not has_match:
                return False
        else:
            desc_text = str(record_attributes.get("description", "") or "").lower()
            pattern = _compile_upper_color_pattern(target_color)
            if not pattern.search(desc_text):
                return False

    # 2. Kiểm tra màu quần (lower_clothing)
    if query_intent.get("lower_clothing"):
        target_color = str(query_intent["lower_clothing"]).lower().strip()
        allowed = set(COLOR_SYNONYMS.get(target_color, [target_color]))
        if target_color in SOFT_COLOR_MAP:
            allowed.update(SOFT_COLOR_MAP[target_color])
        track_lower = record_attributes.get("lower_clothing", {})
        track_colors = []
        if isinstance(track_lower, dict):
            track_colors = [str(c).lower() for c in (track_lower.get("colors") or [])]
        elif isinstance(track_lower, list):
            track_colors = [str(c).lower() for c in track_lower]
        elif isinstance(track_lower, str):
            track_colors = [track_lower.lower()]

        if track_colors:
            has_match = any(c in allowed for c in track_colors)
            if not has_match:
                return False
        else:
            desc_text = str(record_attributes.get("description", "") or "").lower()
            pattern = _compile_lower_color_pattern(target_color)
            if not pattern.search(desc_text):
                return False

    # 3. Phụ kiện bắt buộc (balo, mũ, túi xách, giày)
    for acc in ("backpack", "hat", "handbag", "shoes"):
        if acc in query_intent:
            desired = query_intent[acc]
            if desired is None:
                continue
            track_acc = record_attributes.get(acc, {})
            pres = track_acc.get("present") if isinstance(track_acc, dict) else track_acc
            if desired is True and pres is False:
                return False
            if desired is False and pres is True:
                return False

            # Nếu có yêu cầu màu cụ thể cho phụ kiện (ví dụ: hat="red")
            if isinstance(desired, str) and desired.lower() not in ("true", "false", "yes", "no"):
                if pres is False:
                    return False
                target_color = desired.lower().strip()
                allowed = set(COLOR_SYNONYMS.get(target_color, [target_color]))
                track_acc_colors = []
                if isinstance(track_acc, dict):
                    track_acc_colors = [str(c).lower() for c in (track_acc.get("colors") or [])]
                elif isinstance(track_acc, list):
                    track_acc_colors = [str(c).lower() for c in track_acc]
                elif isinstance(track_acc, str) and track_acc.lower() not in ("true", "false", "yes", "no"):
                    track_acc_colors = [track_acc.lower()]

                if track_acc_colors:
                    # Nếu thuộc tính đã có nhãn màu cụ thể, PHẢI khớp màu trong allowed.
                    has_match = any(c in allowed for c in track_acc_colors)
                    if not has_match:
                        return False
                else:
                    # Nếu chưa có nhãn màu (colors=null/rỗng), kiểm tra cụm từ ràng buộc phụ thuộc (dependent phrase binding)
                    desc_text = str(record_attributes.get("description", "") or "").lower()
                    pat1, pat2 = _compile_accessory_color_patterns(acc, target_color)
                    has_bound_match = bool(pat1.search(desc_text) or pat2.search(desc_text))
                    if not has_bound_match:
                        return False

    return True


def _item_attrs_with_context(item: SearchResultItem) -> dict[str, Any]:
    attrs = dict(item.attributes or {})
    attrs["description"] = item.description
    attrs["searchable_text"] = item.searchable_text
    attrs["object_type"] = getattr(item, "object_type", None) or ""
    attrs["object_class"] = getattr(item, "object_class", None) or ""
    attrs["vehicle_attributes"] = getattr(item, "vehicle_attributes", None) or {}
    return attrs


def text_to_bm25_sparse(text: str) -> tuple[list[int], list[float]]:
    """Convert raw text into sparse token frequencies with deterministic 32-bit CRC32 IDs.

    Extracts unigrams and bigrams to capture Vietnamese compounds (e.g. 'áo thun', 'xanh lá').
    """
    clean_text = text.lower()
    words = re.findall(r"\w+", clean_text)
    if not words:
        return [], []

    tokens = list(words)
    # Thêm bigrams để bắt cụm từ đặc trưng (áo thun, quần jeans, xanh lá, balo...)
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]}_{words[i + 1]}")

    counts = Counter(tokens)
    indices: list[int] = []
    values: list[float] = []

    for token, count in counts.items():
        # zlib.crc32 sinh ra uint32 xác định trên mọi máy/tiến trình
        token_id = zlib.crc32(token.encode("utf-8"))
        indices.append(token_id)
        values.append(float(count))

    return indices, values


class QdrantHybridSearchService:
    """Manages Qdrant collection, indexing, and Hybrid Search (BM25 + Cosine)."""

    def __init__(
        self,
        collection_name: str | None = None,
        path: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        use_rerank: bool | None = None,
        initialize: bool = True,
    ):
        settings = get_settings()
        self.collection_name = collection_name or settings.qdrant_collection
        self.path = path if path is not None else settings.qdrant_path
        self.url = url or settings.qdrant_url
        self.api_key = api_key or settings.qdrant_api_key
        self.model_name = embedding_model or settings.embedding_model
        self.reranker_model_name = reranker_model or settings.reranker_model
        self.use_rerank = use_rerank if use_rerank is not None else settings.use_rerank
        self._reranker = None
        self._reranker_initialized = False

        # Tách biệt lock giữa Encoder và Reranker để tránh contention và nguy cơ deadlock giữa torch/sentence_transformers
        self._encoder_lock = threading.RLock()
        self._reranker_lock = threading.RLock()

        # Khởi tạo SentenceTransformer model trên CPU để tránh xung đột VRAM GPU với LM Studio
        self._encoder = None
        self._vector_dim = None

        # Khởi tạo Qdrant Client (Server hoặc Local Embedded)
        if self.url:
            self.client = QdrantClient(url=self.url, api_key=self.api_key)
            logger.info("Connected to remote Qdrant at %s", self.url)
        elif self.path == ":memory:":
            self.client = QdrantClient(":memory:")
            logger.info("Using in-memory Qdrant instance")
        else:
            local_dir = Path(self.path)
            local_dir.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(local_dir))
            logger.info("Using local embedded Qdrant at %s", local_dir)

        if initialize:
            self._ensure_collection()

    def _load_encoder(self):
        if self._encoder is not None and self._vector_dim is not None:
            return self._encoder
        with self._encoder_lock:
            if self._encoder is None:
                model = SentenceTransformer(self.model_name, device="cpu")
                dim = (
                    model.get_embedding_dimension()
                    if hasattr(model, "get_embedding_dimension")
                    else model.get_sentence_embedding_dimension()
                )
                self._vector_dim = dim
                self._encoder = model
            elif self._vector_dim is None:
                dim = (
                    self._encoder.get_embedding_dimension()
                    if hasattr(self._encoder, "get_embedding_dimension")
                    else self._encoder.get_sentence_embedding_dimension()
                )
                self._vector_dim = dim
            return self._encoder

    @property
    def encoder(self):
        if self._encoder is not None:
            return self._encoder
        return self._load_encoder()

    @property
    def vector_dim(self):
        if self._vector_dim is not None:
            return self._vector_dim
        self._load_encoder()
        return self._vector_dim

    def read_source_tracks(
        self, sources: set[tuple[str, str]], max_records: int = 10_000, max_pages: int = 40
    ) -> list[dict[str, Any]]:
        """Read authoritative payloads for exact workspace sources, without loading AI models."""
        if not sources or not self.client.collection_exists(self.collection_name):
            return []
        source_filter = models.Filter(
            should=[
                models.Filter(
                    must=[
                        models.FieldCondition(key="camera_id", match=models.MatchValue(value=camera)),
                        models.FieldCondition(key="video_id", match=models.MatchValue(value=video)),
                    ]
                )
                for camera, video in sorted(sources)
            ]
        )
        payloads, offset = [], None
        pages = 0
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=source_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            payloads.extend(point.payload for point in points if point.payload)
            pages += 1
            if not points or offset is None or len(payloads) >= max_records or pages >= max_pages:
                return payloads

    @property
    def reranker(self):
        """Lazy loader for CrossEncoder reranker model."""
        if getattr(self, "_reranker_initialized", False):
            return self._reranker
        cross_encoder_cls = None
        try:
            import sentence_transformers

            cross_encoder_cls = getattr(sentence_transformers, "CrossEncoder", None)
        except Exception as e:
            logger.warning("Could not import CrossEncoder: %s", e)

        with self._reranker_lock:
            if not getattr(self, "_reranker_initialized", False):
                if cross_encoder_cls is not None:
                    try:
                        logger.info("Loading CrossEncoder reranker on CPU: %s", self.reranker_model_name)
                        self._reranker = cross_encoder_cls(self.reranker_model_name, device="cpu")
                    except Exception as e:
                        logger.warning("Could not load reranker %s: %s", self.reranker_model_name, e)
                        self._reranker = None
                else:
                    self._reranker = None
                self._reranker_initialized = True
        return self._reranker

    def _ensure_collection(self) -> None:
        """Create the collection with dense (Cosine) and sparse (BM25) vector configs if missing."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.vector_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        logger.info(
            "Created collection '%s' with Dense(Cosine, dim=%d) and Sparse(BM25, IDF modifier)",
            self.collection_name,
            self.vector_dim,
        )

    def recreate_collection(self) -> None:
        """Drop existing collection if exists and create a fresh one."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            self.client.delete_collection(self.collection_name)
            logger.info("Deleted existing collection '%s'", self.collection_name)
        self._ensure_collection()

    def extract_searchable_text(self, record: dict[str, Any]) -> str:
        """Construct full searchable text combining description and structured attributes."""
        parts: list[str] = []

        desc = record.get("description", {})
        if isinstance(desc, dict) and desc.get("text"):
            parts.append(desc["text"])
        elif isinstance(desc, str):
            parts.append(desc)

        if record.get("object_type") == "vehicle":
            object_class = record.get("object_class", "")
            parts.extend([object_class, CLASS_LABELS.get(object_class, "Phương tiện")])
            for field, item in record.get("vehicle_attributes", {}).items():
                value = item.get("value") if isinstance(item, dict) else None
                if value is None:
                    continue
                if field == "color" and isinstance(value, list):
                    parts.extend(VI_COLOR_MAP.get(color, color) + " " + color for color in value)
                else:
                    parts.append(f"{field} {value}")
            return " ".join(parts)

        attrs = record.get("attributes", {})
        if isinstance(attrs, dict):
            # Hat
            hat = attrs.get("hat", {})
            if isinstance(hat, dict) and hat.get("present") is True:
                parts.append("đội mũ có nón hat")
                if hat.get("colors"):
                    for c in hat["colors"]:
                        c_low = c.lower()
                        vi = VI_COLOR_MAP.get(c_low, "")
                        parts.append(f"mũ {vi} nón {vi} hat {c_low}")
            elif isinstance(hat, dict) and hat.get("present") is False:
                parts.append("không đội mũ không nón")

            # Upper clothing
            upper = attrs.get("upper_clothing", {})
            if isinstance(upper, dict) and upper.get("colors"):
                for c in upper["colors"]:
                    c_low = c.lower()
                    vi = VI_COLOR_MAP.get(c_low, "")
                    parts.append(f"áo {vi} áo {c_low} upper")

            # Lower clothing
            lower = attrs.get("lower_clothing", {})
            if isinstance(lower, dict) and lower.get("colors"):
                for c in lower["colors"]:
                    c_low = c.lower()
                    vi = VI_COLOR_MAP.get(c_low, "")
                    parts.append(f"quần {vi} quần {c_low} lower")

            # Backpack
            backpack = attrs.get("backpack", {})
            if isinstance(backpack, dict) and backpack.get("present") is True:
                parts.append("đeo balo có balo backpack")
                if backpack.get("colors"):
                    for c in backpack["colors"]:
                        c_low = c.lower()
                        vi = VI_COLOR_MAP.get(c_low, "")
                        parts.append(f"balo {vi} balo {c_low}")
            elif isinstance(backpack, dict) and backpack.get("present") is False:
                parts.append("không balo")

            # Handbag
            handbag = attrs.get("handbag", {})
            if isinstance(handbag, dict) and handbag.get("present") is True:
                parts.append("mang túi xách có túi handbag")
                if handbag.get("colors"):
                    for c in handbag["colors"]:
                        c_low = c.lower()
                        vi = VI_COLOR_MAP.get(c_low, "")
                        parts.append(f"túi {vi} túi {c_low}")
            elif isinstance(handbag, dict) and handbag.get("present") is False:
                parts.append("không túi xách")

            # Shoes
            shoes = attrs.get("shoes", {})
            if isinstance(shoes, dict) and shoes.get("present") is True:
                parts.append("đi giày có giày shoes")
                if shoes.get("colors"):
                    for c in shoes["colors"]:
                        c_low = c.lower()
                        vi = VI_COLOR_MAP.get(c_low, "")
                        parts.append(f"giày {vi} giày {c_low} shoes {c_low}")
            elif isinstance(shoes, dict) and shoes.get("present") is False:
                parts.append("không đi giày")

        return " ".join(parts).strip()

    def index_tracks(self, tracks: list[dict[str, Any]], batch_size: int = 64, progress=None) -> int:
        """Index a list of track attribute records into Qdrant."""
        if not tracks:
            return 0

        self._ensure_collection()

        # Lọc bỏ các track rác hoặc không có người (ví dụ VLM mô tả "Không có người trong ảnh")
        valid_tracks = []
        for t in tracks:
            if t.get("object_type") == "vehicle":
                if t.get("object_class") in CLASS_FIELDS and t.get("vehicle_attributes", {}).get("object_visible", {}).get("value") is not False:
                    valid_tracks.append(t)
                continue
            desc = t.get("description", {})
            desc_text = desc.get("text", "") if isinstance(desc, dict) else str(desc)
            attrs = t.get("attributes", {})
            if isinstance(attrs, dict) and "attributes" in attrs and isinstance(attrs["attributes"], dict):
                attrs = attrs["attributes"]
            upper = attrs.get("upper_clothing", {}) if isinstance(attrs, dict) else {}
            lower = attrs.get("lower_clothing", {}) if isinstance(attrs, dict) else {}
            hat = attrs.get("hat", {}) if isinstance(attrs, dict) else {}
            shoes = attrs.get("shoes", {}) if isinstance(attrs, dict) else {}
            has_clothing = bool(
                upper.get("present")
                or upper.get("colors")
                or lower.get("present")
                or lower.get("colors")
                or hat.get("present")
                or shoes.get("present")
                or shoes.get("colors")
            )
            if "Không có người" in desc_text or not has_clothing:
                logger.info("Skipping non-person track: %s", t.get("track_id"))
                continue
            valid_tracks.append(t)

        total_indexed = 0
        valid_counts = {kind: sum(track.get("object_type", "person") == kind for track in valid_tracks)
                        for kind in ("person", "vehicle")}
        if progress is not None:
            progress(0, {"total_objects": len(valid_tracks), "persons": valid_counts["person"],
                         "vehicles": valid_counts["vehicle"], "indexed_objects": 0,
                         "rejected_objects": len(tracks) - len(valid_tracks)})
        for i in range(0, len(valid_tracks), batch_size):
            batch = valid_tracks[i : i + batch_size]
            points: list[models.PointStruct] = []

            # 1. Trích xuất text
            texts = [self.extract_searchable_text(t) for t in batch]

            # 2. Sinh Dense Embeddings (Cosine)
            dense_vectors = self.encoder.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            if progress is not None:
                progress(90 * (total_indexed + len(batch) / 2) / max(len(valid_tracks), 1),
                         {"embedded_objects": total_indexed + len(batch)})

            # 3. Sinh Sparse BM25 Vectors
            for record, text, dense_vec in zip(batch, texts, dense_vectors):
                track_id = record.get("track_id", "")
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, track_id))

                sparse_idx, sparse_val = text_to_bm25_sparse(text)
                sparse_vec = models.SparseVector(indices=sparse_idx, values=sparse_val)

                desc_text = ""
                desc_obj = record.get("description", {})
                if isinstance(desc_obj, dict):
                    desc_text = desc_obj.get("text", "")
                elif isinstance(desc_obj, str):
                    desc_text = desc_obj

                cam_name = record.get("camera_name")
                if not cam_name:
                    tid_lower = track_id.lower()
                    if "cầu thang" in tid_lower or "cầu_thang" in tid_lower:
                        cam_name = "Cầu thang"
                    elif "cửa trước" in tid_lower or "cửa_trước" in tid_lower:
                        cam_name = "Cửa trước"
                    elif "cửa sau" in tid_lower or "cửa_sau" in tid_lower:
                        cam_name = "Cửa sau"
                    elif "nhà xe" in tid_lower or "nhà_xe" in tid_lower:
                        cam_name = "Nhà xe"
                    elif "trong nhà" in tid_lower or "trong_nhà" in tid_lower:
                        cam_name = "Trong nhà"
                    elif "demo" in tid_lower:
                        cam_name = "Đường phố"

                payload = {
                    "track_id": track_id,
                    "camera_id": record.get("camera_id", ""),
                    "camera_name": cam_name,
                    "video_id": record.get("video_id", ""),
                    "start_ms": record.get("start_ms", 0),
                    "end_ms": record.get("end_ms", 0),
                    "attributes": record.get("attributes", {}),
                    "description": desc_text,
                    "evidence": record.get("evidence", []),
                    "searchable_text": text,
                    "tracking_version": record.get("tracking_version"),
                    "run_id": record.get("run_id"),
                    "global_id": record.get("global_id"),
                    "object_type": record.get("object_type", "person"),
                    "object_class": record.get("object_class", "person"),
                    "detector_class_id": record.get("detector_class_id"),
                    "vehicle_attributes": record.get("vehicle_attributes", {}),
                }

                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector={
                            "dense": dense_vec.tolist(),
                            "bm25": sparse_vec,
                        },
                        payload=payload,
                    )
                )

            self.client.upsert(collection_name=self.collection_name, points=points)
            total_indexed += len(points)
            if progress is not None:
                progress(90 * total_indexed / max(len(valid_tracks), 1), {"indexed_objects": total_indexed})

        logger.info("Successfully indexed %d tracks into '%s'", total_indexed, self.collection_name)
        return total_indexed

    def replace_video_tracks(self, camera_id: str, video_id: str, tracks: list[dict[str, Any]], progress=None,
                             *, object_type: str | None = None) -> int:
        """Upsert this run, then remove obsolete tracks only for its exact source.

        New v3 run IDs produce new point IDs. Cleanup also handles a rerun with
        no qualifying people, without touching any other video/camera.
        """
        if any(t.get("camera_id") != camera_id or t.get("video_id") != video_id for t in tracks):
            raise ValueError("Replacement tracks must belong to the requested source")
        if object_type is not None and (object_type not in {"person", "vehicle"} or any(
            track.get("object_type", "person") != object_type for track in tracks
        )):
            raise ValueError("Replacement tracks must belong to the requested object type")
        count = self.index_tracks(tracks) if progress is None else self.index_tracks(tracks, progress=progress)
        if not self.client.collection_exists(self.collection_name):
            return count
        retained = [t["track_id"] for t in tracks]
        obsolete = models.Filter(
            must=[
                models.FieldCondition(key="camera_id", match=models.MatchValue(value=camera_id)),
                models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id)),
            ],
            must_not=[models.FieldCondition(key="track_id", match=models.MatchAny(any=retained))] if retained else None,
        )
        if object_type is not None:
            condition = models.FieldCondition(key="object_type", match=models.MatchValue(value=object_type))
            # Older person payloads may not contain object_type.
            obsolete.must.append(models.Filter(should=[condition, models.IsEmptyCondition(
                is_empty=models.PayloadField(key="object_type"))]) if object_type == "person" else condition)
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=obsolete),
            wait=True,
        )
        return count

    def delete_video_tracks(self, camera_id: str, video_id: str) -> None:
        """Remove all indexed tracks for a specific camera and video source."""
        if not self.client.collection_exists(self.collection_name):
            return
        condition = models.Filter(
            must=[
                models.FieldCondition(key="camera_id", match=models.MatchValue(value=camera_id)),
                models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id)),
            ]
        )
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=condition),
            wait=True,
        )

    def _build_filter(
        self,
        camera_id: str | None = None,
        filter_attributes: dict[str, Any] | None = None,
        source_windows: list[tuple[str, str, int | None, int | None]] | None = None,
    ) -> models.Filter | None:
        """Construct Qdrant Filter for camera_id and attribute constraints."""
        conditions: list[models.Condition] = []

        if source_windows:
            sources = []
            for source_camera, source_video, start_ms, end_ms in source_windows:
                source_conditions: list[models.Condition] = [
                    models.FieldCondition(key="camera_id", match=models.MatchValue(value=source_camera)),
                    models.FieldCondition(key="video_id", match=models.MatchValue(value=source_video)),
                ]
                if start_ms is not None:
                    source_conditions.append(models.FieldCondition(key="end_ms", range=models.Range(gte=start_ms)))
                if end_ms is not None:
                    source_conditions.append(models.FieldCondition(key="start_ms", range=models.Range(lte=end_ms)))
                sources.append(models.Filter(must=source_conditions))
            conditions.append(models.Filter(should=sources))

        target_cam = camera_id
        if not target_cam and filter_attributes:
            target_cam = filter_attributes.get("camera_ids") or filter_attributes.get("camera_id")

        if target_cam:
            if isinstance(target_cam, list):
                cam_list = [str(c).strip() for c in target_cam if c and str(c).strip()]
                if cam_list:
                    conditions.append(
                        models.Filter(
                            should=[
                                models.FieldCondition(
                                    key="camera_id",
                                    match=models.MatchAny(any=cam_list),
                                ),
                                models.FieldCondition(
                                    key="camera_name",
                                    match=models.MatchAny(any=cam_list),
                                ),
                                models.FieldCondition(
                                    key="video_id",
                                    match=models.MatchAny(any=cam_list),
                                ),
                            ]
                        )
                    )
            elif isinstance(target_cam, str) and target_cam.strip():
                val = target_cam.strip()
                conditions.append(
                    models.Filter(
                        should=[
                            models.FieldCondition(
                                key="camera_id",
                                match=models.MatchValue(value=val),
                            ),
                            models.FieldCondition(
                                key="camera_name",
                                match=models.MatchValue(value=val),
                            ),
                            models.FieldCondition(
                                key="video_id",
                                match=models.MatchValue(value=val),
                            ),
                        ]
                    )
                )

        if filter_attributes:
            for key, val in filter_attributes.items():
                if val is None:
                    continue
                if key == "object_type":
                    val_str = str(val).lower().strip()
                    if val_str:
                        conditions.append(models.FieldCondition(key="object_type", match=models.MatchValue(value=val_str)))
                elif key == "object_classes":
                    conditions.append(models.FieldCondition(key="object_class", match=models.MatchAny(any=val)))
                elif key == "vehicle_colors":
                    conditions.append(models.FieldCondition(
                        key="vehicle_attributes.color.value", match=models.MatchAny(any=val),
                    ))
                elif key in ("hat", "backpack", "handbag", "shoes"):
                    if isinstance(val, bool):
                        conditions.append(
                            models.FieldCondition(
                                key=f"attributes.{key}.present",
                                match=models.MatchValue(value=val),
                            )
                        )
                    elif isinstance(val, str) and val.lower() not in ("true", "false", "yes", "no"):
                        conditions.append(
                            models.FieldCondition(
                                key=f"attributes.{key}.present",
                                match=models.MatchValue(value=True),
                            )
                        )
                elif key in ("upper_clothing", "lower_clothing"):
                    raw_colors = [val] if isinstance(val, str) else (val if isinstance(val, list) else [])
                    color_options: list[str] = []
                    for c in raw_colors:
                        c_str = str(c).lower().strip()
                        color_options.extend(COLOR_SYNONYMS.get(c_str, [c_str]))
                    if color_options:
                        conditions.append(
                            models.FieldCondition(
                                key=f"attributes.{key}.colors",
                                match=models.MatchAny(any=list(set(color_options))),
                            )
                        )
                elif key == "time_range" and isinstance(val, dict):
                    # Query time range overlap: matches any track overlapping with [query_start_ms, query_end_ms].
                    # Both boundaries can be present, or open-ended if only one boundary is specified.
                    query_start_ms = val.get("start_ms")
                    query_end_ms = val.get("end_ms")

                    if query_start_ms is not None and query_end_ms is not None:
                        # Ensure valid range order
                        start_val = min(float(query_start_ms), float(query_end_ms))
                        end_val = max(float(query_start_ms), float(query_end_ms))
                        conditions.extend(
                            [
                                models.FieldCondition(
                                    key="end_ms",
                                    range=models.Range(gte=start_val),
                                ),
                                models.FieldCondition(
                                    key="start_ms",
                                    range=models.Range(lte=end_val),
                                ),
                            ]
                        )
                    elif query_start_ms is not None:
                        # Open-ended upper bound: track must end at or after query_start_ms
                        conditions.append(
                            models.FieldCondition(
                                key="end_ms",
                                range=models.Range(gte=float(query_start_ms)),
                            )
                        )
                    elif query_end_ms is not None:
                        # Open-ended lower bound: track must start at or before query_end_ms
                        conditions.append(
                            models.FieldCondition(
                                key="start_ms",
                                range=models.Range(lte=float(query_end_ms)),
                            )
                        )

        if not conditions:
            return None
        return models.Filter(must=conditions)

    def rerank_results(
        self,
        query: str,
        candidates: list[SearchResultItem],
        top_k: int = 10,
        score_threshold: float | None = None,
    ) -> list[SearchResultItem]:
        """Re-rank candidate search results using CrossEncoder model."""
        if not candidates or self.reranker is None:
            return candidates[:top_k]

        pairs = [(query, item.searchable_text or item.description) for item in candidates]

        try:
            import numpy as np

            raw_scores = self.reranker.predict(pairs)
            scores_arr = np.array(raw_scores)
            # Biến đổi Sigmoid để điểm số nằm trong khoảng [0, 1] trực quan
            if scores_arr.ndim == 1:
                probs = 1 / (1 + np.exp(-scores_arr))
            else:
                probs = scores_arr

            scored_items: list[SearchResultItem] = []
            for item, prob in zip(candidates, probs):
                item.rerank_score = float(prob)
                scored_items.append(item)

            # Sắp xếp lại danh sách ứng viên theo điểm re-rank cao nhất
            scored_items.sort(key=lambda x: x.rerank_score if x.rerank_score is not None else 0.0, reverse=True)
            if score_threshold is not None and score_threshold > 0:
                scored_items = [x for x in scored_items if (x.rerank_score or 0.0) >= score_threshold]
            return scored_items[:top_k]
        except Exception as e:
            logger.warning("Reranking failed: %s, falling back to original rank", e)
            return candidates[:top_k]

    def hybrid_search(
        self,
        query: str,
        limit: int = 10,
        camera_id: list[str] | str | None = None,
        camera_ids: list[str] | None = None,
        filter_attributes: dict[str, Any] | None = None,
        rerank: bool | None = None,
        source_windows: list[tuple[str, str, int | None, int | None]] | None = None,
        auto_detect_attributes: bool = True,
        score_threshold: float | None = None,
    ) -> list[SearchResultItem]:
        """Perform Hybrid Search using BM25 (sparse) + Cosine (dense) with optional CrossEncoder Rerank."""
        self._ensure_collection()
        do_rerank = self.use_rerank if rerank is None else rerank
        fetch_limit = limit * 3 if do_rerank else limit
        target_cam = camera_ids if camera_ids is not None else camera_id
        threshold = score_threshold if score_threshold is not None else getattr(get_settings(), "hybrid_score_threshold", 0.35)

        # 1. Sparse vector (BM25)
        query_idx, query_val = text_to_bm25_sparse(query)
        sparse_query = models.SparseVector(indices=query_idx, values=query_val)

        # 2. Dense vector (Cosine)
        dense_query = self.encoder.encode(query, normalize_embeddings=True).tolist()

        # Tự động nhận diện thuộc tính từ câu hỏi người dùng
        effective_filters = dict(filter_attributes) if filter_attributes else {}
        if auto_detect_attributes:
            _merge_query_intent_filters(effective_filters, query)

        q_filter = self._build_filter(camera_id=target_cam, filter_attributes=effective_filters, source_windows=source_windows)

        prefetch = [
            models.Prefetch(
                query=sparse_query,
                using="bm25",
                filter=q_filter,
                limit=fetch_limit,
            ),
            models.Prefetch(
                query=dense_query,
                using="dense",
                filter=q_filter,
                limit=fetch_limit,
            ),
        ]

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_limit,
        )

        candidates = self._format_results(response.points)

        # Lọc nghiêm ngặt tính tương thích thuộc tính (ngăn tuyệt đối tìm áo trắng lại ra áo đen)
        compatible = [
            item for item in candidates
            if is_attribute_compatible(effective_filters, _item_attrs_with_context(item))
        ]

        # Nếu lọc thuộc tính cấu trúc trực tiếp trong Qdrant không ra kết quả (ví dụ dữ liệu VLM chưa điền trường colors
        # mà mới chỉ có trong description), ta mở rộng truy vấn BM25/Cosine với bộ lọc cơ bản (object_type, camera, time_range)
        # rồi lọc chặt chẽ qua is_attribute_compatible để bắt qua mô tả văn bản, loại bỏ triệt để nhiễu.
        if not compatible and effective_filters:
            basic_filter_attrs = {
                k: v for k, v in effective_filters.items()
                if k in ("object_type", "object_classes", "time_range")
            }
            fallback_filter = self._build_filter(camera_id=target_cam, filter_attributes=basic_filter_attrs, source_windows=source_windows)
            prefetch_fallback = [
                models.Prefetch(query=sparse_query, using="bm25", filter=fallback_filter, limit=fetch_limit),
                models.Prefetch(query=dense_query, using="dense", filter=fallback_filter, limit=fetch_limit),
            ]
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch_fallback,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=fetch_limit,
            )
            fallback_candidates = self._format_results(response.points)
            compatible = [
                item for item in fallback_candidates
                if is_attribute_compatible(effective_filters, _item_attrs_with_context(item))
            ]

        # Lọc theo ngưỡng điểm tối thiểu (loại bỏ các kết quả nhiễu có độ tương đồng thấp)
        if threshold is not None and threshold > 0:
            compatible = [
                item for item in compatible
                if (item.rerank_score is not None and item.rerank_score >= threshold)
                or (item.score is not None and item.score >= threshold)
            ]

        if do_rerank:
            return self.rerank_results(query, compatible, top_k=limit, score_threshold=threshold)
        return compatible[:limit]

    def prioritized_two_stage_search(
        self,
        query: str,
        limit: int = 10,
        camera_id: list[str] | str | None = None,
        camera_ids: list[str] | None = None,
        filter_attributes: dict[str, Any] | None = None,
        source_windows: list[tuple[str, str, int | None, int | None]] | None = None,
        rerank_threshold: float = 0.50,
        fetch_limit: int = 150,
    ) -> list[SearchResultItem]:
        """Triển khai quy trình tìm kiếm 2 giai đoạn ưu tiên (Prioritized Two-Stage Search):

        Bước 1: Nhận câu truy vấn gốc và cấu trúc thuộc tính chuẩn hóa.
        Bước 2: Hard Filter (N/N):
           - Lấy toàn bộ đối tượng trùng khớp 100% N thuộc tính.
           - Nhóm này LUÔN đứng đầu kết quả, bất kể điểm Rerank của nhóm Hybrid cao đến đâu.
        Bước 3: Hybrid Search ((N-1)/N):
           - Chạy Hybrid Search (BM25 + Cosine + RRF Fusion).
           - Chỉ giữ lại các ứng viên khớp ĐÚNG (N - 1)/N thuộc tính (bỏ qua khớp < N - 1).
        Bước 4: Cross-Encoder Rerank:
           - Dùng Cross-Encoder đánh giá sự tương đồng giữa query và description.
           - Lọc các ứng viên có điểm rerank_score >= rerank_threshold.
        Bước 5: Gộp kết quả & loại trùng lặp:
           - Hard Filter đứng đầu -> Hybrid bổ sung phía sau.
           - Loại bỏ trùng lặp theo track_id.
        """
        self._ensure_collection()
        target_cam = camera_ids if camera_ids is not None else camera_id
        effective_filters = dict(filter_attributes) if filter_attributes else {}
        _merge_query_intent_filters(effective_filters, query)

        try:
            candidate_limit = min(MAX_PRIORITIZED_CANDIDATES, max(1, int(fetch_limit)))
        except (TypeError, ValueError):
            candidate_limit = MAX_PRIORITIZED_CANDIDATES

        # 1. Trích xuất bộ lọc phạm vi không gian/thời gian/loại đối tượng
        scope_filter_attrs = {
            k: v for k, v in effective_filters.items()
            if k in ("object_type", "object_classes", "time_range")
        }
        attribute_filters = {
            k: v for k, v in effective_filters.items()
            if k not in ("object_type", "object_classes", "time_range") and v is not None
        }
        scope_filter = self._build_filter(
            camera_id=target_cam,
            filter_attributes=scope_filter_attrs,
            source_windows=source_windows,
        )

        # 1. Chuẩn bị truy vấn Hybrid (BM25 sparse + Dense vector)
        query_idx, query_val = text_to_bm25_sparse(query)
        sparse_query = models.SparseVector(indices=query_idx, values=query_val)
        dense_query = self.encoder.encode(query, normalize_embeddings=True).tolist()

        prefetch = [
            models.Prefetch(query=sparse_query, using="bm25", filter=scope_filter, limit=candidate_limit),
            models.Prefetch(query=dense_query, using="dense", filter=scope_filter, limit=candidate_limit),
        ]

        scope_candidates: list[SearchResultItem] = []
        hybrid_candidates: list[SearchResultItem] = []
        t_scope = 0.0
        t_hybrid = 0.0

        if attribute_filters:
            t_start_scope = time.perf_counter()
            try:
                scope_points, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scope_filter,
                    limit=candidate_limit,
                    with_payload=True,
                    with_vectors=False,
                )
                scope_candidates = self._format_results(scope_points)
                t_scope = time.perf_counter() - t_start_scope
            except Exception as e:
                logger.warning("Scope scroll failed: %s", e)
                scope_candidates = []
                t_scope = time.perf_counter() - t_start_scope

        t_start_hybrid = time.perf_counter()
        try:
            hybrid_resp = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=candidate_limit,
            )
            hybrid_candidates = self._format_results(hybrid_resp.points)
            t_hybrid = time.perf_counter() - t_start_hybrid
        except Exception as e:
            logger.warning("Hybrid query_points failed: %s", e)
            hybrid_candidates = []
            t_hybrid = time.perf_counter() - t_start_hybrid

        # Gộp tất cả ứng viên (khử trùng theo track_id)
        candidate_dict: dict[str, SearchResultItem] = {}
        for c in scope_candidates:
            if c.track_id:
                candidate_dict[c.track_id] = c
        for c in hybrid_candidates:
            if c.track_id:
                if c.track_id in candidate_dict:
                    existing = candidate_dict[c.track_id]
                    existing.score = max(existing.score, c.score)
                    if c.attributes:
                        existing.attributes = c.attributes
                    if c.description:
                        existing.description = c.description
                    if getattr(c, "preview_url", None):
                        existing.preview_url = c.preview_url
                else:
                    candidate_dict[c.track_id] = c

        # 3. Phân chia ứng viên theo quy tắc N/N và (N-1)/N
        t2 = time.perf_counter()
        hard_filter_items: list[SearchResultItem] = []
        hybrid_items_to_rerank: list[SearchResultItem] = []

        for item in candidate_dict.values():
            attrs_context = _item_attrs_with_context(item)
            total_n, strict_m, details, soft_m = evaluate_attribute_matches(effective_filters, attrs_context)

            if total_n == ATTRIBUTE_OBJECT_MISMATCH:
                continue
            if total_n == 0:
                # Không có điều kiện ngoại hình cụ thể -> toàn bộ vào Hard Filter
                item.match_group = "hard_filter"
                item.match_ratio = "0/0"
                hard_filter_items.append(item)
            elif strict_m == total_n:
                # Trùng khớp 100% N/N thuộc tính chuẩn xác (ví dụ: black khớp black)
                # -> Nhóm Hard Filter (Lọc cứng, Ưu tiên 1 tuyệt đối, hiển thị trước)
                item.match_group = "hard_filter"
                item.match_ratio = f"{strict_m}/{total_n}"
                hard_filter_items.append(item)
            elif strict_m + soft_m >= total_n:
                # Khớp N/N nhưng có thuộc tính mang nhãn tương đồng/soft match (ví dụ: truy vấn black nhưng mang nhãn dark)
                # -> Nhóm Hybrid Candidate (Ưu tiên 2, hiển thị sau nhóm Hard Filter)
                item.match_group = "hybrid_candidate"
                item.match_ratio = f"{strict_m + soft_m}/{total_n} (soft)"
                hybrid_items_to_rerank.append(item)
            elif total_n > 1 and (strict_m + soft_m) >= total_n - 1:
                # Khớp đúng (N - 1)/N thuộc tính (chỉ áp dụng khi N > 1) -> Ứng viên Hybrid (Ưu tiên 2)
                item.match_group = "hybrid_candidate"
                item.match_ratio = f"{strict_m + soft_m}/{total_n}"
                hybrid_items_to_rerank.append(item)
            else:
                # Khớp ít hơn N - 1 hoặc mâu thuẫn -> Loại bỏ hoàn toàn
                continue
        t_partition = time.perf_counter() - t2

        # 4. Cross-Encoder Rerank cho nhóm Hybrid
        t3 = time.perf_counter()
        reranked_hybrid_items: list[SearchResultItem] = []
        if hybrid_items_to_rerank:
            # Sắp xếp theo điểm tương đồng sơ bộ của Hybrid và giữ lại Top 15 để Reranker CPU chạy dưới 400ms
            hybrid_items_to_rerank.sort(key=lambda x: getattr(x, "score", 0.0), reverse=True)
            hybrid_items_to_rerank = hybrid_items_to_rerank[:15]

            if self.reranker is not None:
                pairs = [(query, it.searchable_text or it.description) for it in hybrid_items_to_rerank]
                try:
                    import numpy as np

                    raw_scores = self.reranker.predict(pairs)
                    scores_arr = np.array(raw_scores)
                    probs = 1 / (1 + np.exp(-scores_arr)) if scores_arr.ndim == 1 else scores_arr

                    for it, prob in zip(hybrid_items_to_rerank, probs):
                        it.rerank_score = float(prob)
                        if rerank_threshold is None or it.rerank_score >= rerank_threshold:
                            it.match_group = "hybrid_rerank"
                            reranked_hybrid_items.append(it)

                    reranked_hybrid_items.sort(
                        key=lambda x: x.rerank_score if x.rerank_score is not None else 0.0,
                        reverse=True,
                    )
                except Exception as e:
                    logger.warning("Reranking hybrid candidates failed: %s", e)
                    reranked_hybrid_items = hybrid_items_to_rerank
            else:
                reranked_hybrid_items = hybrid_items_to_rerank
        t_rerank = time.perf_counter() - t3

        # 5. Gộp kết quả & loại trùng (Thứ tự ưu tiên cố định: Hard Filter đứng đầu -> Hybrid bổ sung)
        t4 = time.perf_counter()
        seen_tracks = set()
        final_results: list[SearchResultItem] = []

        # Nhóm 1: Hard Filter (Toàn bộ người khớp 100% thuộc tính)
        for it in hard_filter_items:
            if it.track_id not in seen_tracks:
                seen_tracks.add(it.track_id)
                final_results.append(it)

        # Nhóm 2: Hybrid (Các ứng viên khớp N - 1 thuộc tính và vượt ngưỡng Rerank)
        for it in reranked_hybrid_items:
            if it.track_id not in seen_tracks:
                seen_tracks.add(it.track_id)
                final_results.append(it)
        t_merge = time.perf_counter() - t4

        self.last_search_timing = {
            "scope_scroll_ms": round(t_scope * 1000, 2),
            "hybrid_search_ms": round(t_hybrid * 1000, 2),
            "partition_attributes_ms": round(t_partition * 1000, 2),
            "cross_encoder_rerank_ms": round(t_rerank * 1000, 2),
            "merge_deduplicate_ms": round(t_merge * 1000, 2),
            "total_search_service_ms": round((t_scope + t_hybrid + t_partition + t_rerank + t_merge) * 1000, 2),
        }
        logger.info("prioritized_two_stage_search timings: %s", self.last_search_timing)

        return final_results[:limit] if limit else final_results

    def dense_search(
        self,
        query: str,
        limit: int = 10,
        camera_id: str | None = None,
        filter_attributes: dict[str, Any] | None = None,
        rerank: bool | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResultItem]:
        """Dense-only vector search using Cosine similarity with optional CrossEncoder Rerank."""
        self._ensure_collection()
        do_rerank = self.use_rerank if rerank is None else rerank
        fetch_limit = limit * 3 if do_rerank else limit
        threshold = score_threshold if score_threshold is not None else getattr(get_settings(), "hybrid_score_threshold", 0.35)

        effective_filters = dict(filter_attributes) if filter_attributes else {}
        _merge_query_intent_filters(effective_filters, query)

        dense_query = self.encoder.encode(query, normalize_embeddings=True).tolist()
        q_filter = self._build_filter(camera_id=camera_id, filter_attributes=effective_filters)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_query,
            using="dense",
            query_filter=q_filter,
            limit=fetch_limit,
        )
        candidates = self._format_results(response.points)
        compatible = [
            item for item in candidates
            if is_attribute_compatible(effective_filters, _item_attrs_with_context(item))
        ]

        if not compatible and effective_filters:
            basic_filter_attrs = {
                k: v for k, v in effective_filters.items()
                if k in ("object_type", "object_classes", "time_range")
            }
            fallback_filter = self._build_filter(camera_id=camera_id, filter_attributes=basic_filter_attrs)
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_query,
                using="dense",
                query_filter=fallback_filter,
                limit=fetch_limit,
            )
            fallback_candidates = self._format_results(response.points)
            compatible = [
                item for item in fallback_candidates
                if is_attribute_compatible(effective_filters, _item_attrs_with_context(item))
            ]

        # Lọc theo ngưỡng điểm tối thiểu
        if threshold is not None and threshold > 0:
            compatible = [
                item for item in compatible
                if (item.rerank_score is not None and item.rerank_score >= threshold)
                or (item.score is not None and item.score >= threshold)
            ]

        if do_rerank:
            return self.rerank_results(query, compatible, top_k=limit, score_threshold=threshold)
        return compatible[:limit]

    def bm25_search(
        self,
        query: str,
        limit: int = 10,
        camera_id: str | None = None,
        filter_attributes: dict[str, Any] | None = None,
        rerank: bool | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResultItem]:
        """BM25-only sparse keyword search with optional CrossEncoder Rerank."""
        self._ensure_collection()
        do_rerank = self.use_rerank if rerank is None else rerank
        fetch_limit = limit * 3 if do_rerank else limit
        threshold = score_threshold if score_threshold is not None else getattr(get_settings(), "hybrid_score_threshold", 0.35)

        effective_filters = dict(filter_attributes) if filter_attributes else {}
        _merge_query_intent_filters(effective_filters, query)

        query_idx, query_val = text_to_bm25_sparse(query)
        sparse_query = models.SparseVector(indices=query_idx, values=query_val)
        q_filter = self._build_filter(camera_id=camera_id, filter_attributes=effective_filters)

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_query,
            using="bm25",
            query_filter=q_filter,
            limit=fetch_limit,
        )
        candidates = self._format_results(response.points)
        compatible = [
            item for item in candidates
            if is_attribute_compatible(effective_filters, _item_attrs_with_context(item))
        ]

        if not compatible and effective_filters:
            basic_filter_attrs = {
                k: v for k, v in effective_filters.items()
                if k in ("object_type", "object_classes", "time_range")
            }
            fallback_filter = self._build_filter(camera_id=camera_id, filter_attributes=basic_filter_attrs)
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=sparse_query,
                using="bm25",
                query_filter=fallback_filter,
                limit=fetch_limit,
            )
            fallback_candidates = self._format_results(response.points)
            compatible = [
                item for item in fallback_candidates
                if is_attribute_compatible(effective_filters, _item_attrs_with_context(item))
            ]

        # Lọc theo ngưỡng điểm tối thiểu
        if threshold is not None and threshold > 0:
            compatible = [
                item for item in compatible
                if (item.rerank_score is not None and item.rerank_score >= threshold)
                or (item.score is not None and item.score >= threshold)
            ]

        if do_rerank:
            return self.rerank_results(query, compatible, top_k=limit, score_threshold=threshold)
        return compatible[:limit]

    def _format_results(self, points: list[models.ScoredPoint]) -> list[SearchResultItem]:
        results: list[SearchResultItem] = []
        for p in points:
            payload = p.payload or {}
            object_class = payload.get("object_class") or ""
            vehicle_attributes = payload.get("vehicle_attributes", {})
            object_type = payload.get("object_type")
            det_id = payload.get("detector_class_id")
            if object_type != "vehicle" and (
                vehicle_attributes or object_class in CLASS_FIELDS or det_id in VEHICLE_CLASSES
            ):
                object_type = "vehicle"
                if not object_class and det_id in VEHICLE_CLASSES:
                    object_class = VEHICLE_CLASSES[det_id]
            if object_type not in {"person", "vehicle"}:
                if det_id == 0 or payload.get("upper_clothing") or payload.get("lower_clothing"):
                    object_type = "person"
                elif det_id in VEHICLE_CLASSES or vehicle_attributes or object_class in CLASS_FIELDS:
                    object_type = "vehicle"
                else:
                    object_type = "person"
            results.append(
                SearchResultItem(
                    track_id=payload.get("track_id", ""),
                    camera_id=payload.get("camera_id", ""),
                    camera_name=payload.get("camera_name"),
                    video_id=payload.get("video_id", ""),
                    start_ms=payload.get("start_ms", 0),
                    end_ms=payload.get("end_ms", 0),
                    description=payload.get("description", ""),
                    attributes=payload.get("attributes", {}),
                    evidence=payload.get("evidence", []),
                    score=float(getattr(p, "score", 0.0) or 0.0),
                    rerank_score=payload.get("rerank_score"),
                    match_group=payload.get("match_group"),
                    match_ratio=payload.get("match_ratio"),
                    searchable_text=payload.get("searchable_text", ""),
                    tracking_version=payload.get("tracking_version"),
                    run_id=payload.get("run_id"),
                    global_id=payload.get("global_id"),
                    object_type=object_type,
                    object_class=object_class,
                    detector_class_id=payload.get("detector_class_id"),
                    vehicle_attributes=vehicle_attributes,
                )
            )
        return results


_default_service: QdrantHybridSearchService | None = None
_service_lock = threading.RLock()


def get_qdrant_service() -> QdrantHybridSearchService:
    """Singleton getter for QdrantHybridSearchService."""
    global _default_service
    if _default_service is not None:
        return _default_service
    with _service_lock:
        if _default_service is None:
            _default_service = QdrantHybridSearchService(initialize=False)
    return _default_service
