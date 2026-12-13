"""Convert supplied track images and metadata into attribute JSON using a VLM.

The main API is analyze_track(). The CLI below only loads existing tracking demo
metadata and images to exercise that API; it does not choose or track frames.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from dotenv import dotenv_values
from PIL import Image, ImageDraw

FIELDS = ("hat", "upper_clothing", "lower_clothing", "handbag", "backpack", "shoes")
CANONICAL_COLORS = {
    "black": "black", "dark": "dark", "tối màu": "dark", "tối": "dark", "white": "white", "gray": "gray", "grey": "gray",
    "dark gray": "gray", "light gray": "gray", "dark-gray": "gray", "light-gray": "gray", "dark-grey": "gray",
    "red": "red", "orange": "orange",
    "yellow": "yellow", "green": "green", "dark green": "green", "light green": "green", "dark-green": "green", "light-green": "green",
    "blue": "blue", "dark blue": "blue", "light blue": "blue", "dark-blue": "blue", "light-blue": "blue", "navy": "blue", "xanh navy": "blue",
    "purple": "purple", "pink": "pink", "brown": "brown", "beige": "beige",
    "patterned": "patterned", "plaid": "plaid", "caro": "plaid", "họa tiết": "patterned", "hoa văn": "patterned",
    "đen": "black", "trắng": "white", "xanh": "blue", "xanh lá": "green", "xanh lá cây": "green", "xanh-lá": "green",
    "xanh dương": "blue", "xanh lam": "blue", "đỏ": "red", "vàng": "yellow", "hồng": "pink", "tím": "purple", "cam": "orange",
    "nâu": "brown", "da bò": "brown", "xám": "gray", "ghi": "gray", "be": "beige", "sọc": "plaid", "kẻ": "plaid",
}
DEFAULT_CONFIG = Path(__file__).with_name("vlm_config.json")
PROMPT = """Analyze ONLY the same person in the attached tracking crops. Each image is labeled
with its sample_id. The crops are small; never guess a color or accessory from blur,
occlusion, or clothing shadows. A carried object is a handbag only when its shape
and handle/strap are visible; a backpack must be worn on the back. A hand, tray,
or dark patch is not a bag. Do not infer gender, identity, intent, or unseen items.

Return one JSON object with exactly these keys: attributes and description.
attributes has exactly: hat, upper_clothing, lower_clothing, handbag, backpack, shoes.
Each attribute has present (true, false, or null), colors (array of simple English
color names or null), and evidence_ids (array of supplied sample_ids).
Use true only with clear positive visual evidence. Use false only when the
relevant body area is clearly visible and the item is clearly absent. Otherwise
use null. For clothing, true means the garment is visible; colors may still be
null if its color is uncertain. When present is not true, colors must be null.
When present is null, evidence_ids must be empty. Every non-null assertion must
cite only images that support it. Do not cite an image just because it was sent.
description has text (one concise Vietnamese sentence), language ("vi"), and
evidence_ids. Describe only visible, supported facts. Omit uncertain attributes
and do not turn uncertainty into a negative assertion. Return raw JSON only."""
PREDICT_PROMPT = """Look at the person in this small crop. Return ONLY a JSON object
with these six keys: hat, upper_color, lower_color, handbag, backpack, shoes.
For hat, handbag, backpack and shoes:
- "no" if clearly absent (e.g. bare-headed, bare-handed, no backpack, bare-footed).
- If clearly present and its color is CLEARLY visible, return the English color word (e.g. "gray", "black", "dark", "white", "red", "blue", "green", "brown", "black-red", etc.). If dark/tối màu without distinct color, return "dark".
- If clearly present but the color is blurry, dark, or hard to distinguish, return "yes".
- "unclear" if occluded or cut off.
For upper_color and lower_color: use simple English color word(s) if visible (if the garment has 2 distinct colors such as stripes or two-tone, return both hyphenated like "black-white", "red-black"; use "dark" if dark/tối màu without distinct shade, do NOT guess "black"), otherwise "unclear".
Do not confuse hands, shadows or a tray with bags.
Observe this image, do not copy any example values."""
COMPOSITE_PROMPT = """You are a visual attribute extraction model for
a camera surveillance person-search system.

Analyze ONLY the primary tracked person in the
provided image crops (sample_001, sample_002, etc.).

If different people appear due to tracking drift,
focus on the person appearing in the majority of samples.
Never combine attributes from different people.

PRIORITIES:
1. Identify clothing and accessory colors accurately.
2. Describe all clearly visible clothing layers.
3. Keep structured attributes consistent with description.
4. Never guess details that cannot be clearly observed.

ALLOWED COLORS:
black, white, gray, red, orange, yellow,
green, blue, purple, pink, brown, beige, dark.

COLOR RULES:
- Use the most specific recognizable color.
- Use "dark" ONLY when the item is visibly dark
  but its exact color cannot be identified.
- "dark" and "black" are different colors.
- Never automatically convert dark to black.
- Navy and dark blue map to blue when recognizable.
- Dark green maps to green when recognizable.
- Do not mistake shadows, highlights or reflections
  for garment colors.
- If a color cannot be identified, use "unclear".
- Never borrow a color from another body part.

UPPER CLOTHING:
- Identify all clearly visible upper-body garments.
- Include the colors of both outer and inner clothing
  when both layers are visibly distinguishable.
- If one garment has two substantial visible colors,
  include both colors.
- Return multiple colors joined by a hyphen.
- Put the outer garment color first when applicable.

IMPORTANT EXCLUSIONS:
- upper_color must contain ONLY actual upper
  clothing colors.
- NEVER include colors from hats, scarves,
  neckwear, handbags, backpacks, shoulder straps,
  trousers, shoes or surrounding objects.
- NEVER add extra colors from small logos, buttons,
  zippers, shadows or minor decorative details.
- A scarf is NOT an inner clothing layer.
- Do not assume that an inner shirt exists
  when it is not clearly visible.
- Do not add a color merely because that color
  appears elsewhere in the description.

Examples:
1. Black jacket:
   upper_color = "black"

2. Black jacket over a white T-shirt:
   upper_color = "black-white"

3. Gray jacket over a red shirt:
   upper_color = "gray-red"

4. Black-and-white striped shirt:
   upper_color = "black-white"

5. Red jacket with a white scarf:
   upper_color = "red"

6. Dark jacket with a black hat:
   upper_color = "dark"
   hat = "black"

7. Dark jacket over a clearly visible white shirt:
   upper_color = "dark-white"

LOWER CLOTHING:
- Identify visible trousers, jeans, shorts or skirts.
- Return their recognizable colors.
- Allow multiple colors only when clearly present.
- Never include colors from upper clothing or footwear.
- Return "unclear" when the garment is not observable.

ACCESSORIES:
For hat, handbag, backpack and shoes:
- Return the recognizable color if clearly visible.
- Return "yes" when clearly present but its color
  cannot be identified.
- Return "no" ONLY when the relevant body area is
  sufficiently visible and the item is clearly absent.
- Return "unclear" when the relevant area is hidden,
  cropped or too blurry for a reliable conclusion.
- Never confuse hair with a hat.
- Never confuse a hand or shadow with a bag.
- Do not infer the absence of shoes when feet are hidden.

DESCRIPTION:
Write a natural Vietnamese description of the person.

- Use 1 to 3 concise sentences when necessary.
- Describe clothing types and colors as specifically
  as the images reliably allow.
- If there are two clothing layers, describe BOTH
  outer and inner garments and their colors.
- If one garment has multiple colors, describe
  its visible color combination and pattern.
- Describe visible accessories, including scarves,
  hats, backpacks, handbags and footwear.
- Accessory colors may appear in the description,
  but must NOT be included in upper_color.
- Never claim that someone is barefoot or has
  no shoes if their feet are not visible.
- Avoid guessing gender, age, identity or intent.
- Do not invent hidden garments or unclear colors.

CONSISTENCY CHECK:
Before returning the JSON, verify:
1. Every color in upper_color belongs to visible
   upper-body clothing, not accessories.
2. Colors of visible inner and outer garments
   are both represented when confidently observed.
3. The description supports the structured colors.
4. Accessory colors are assigned to the correct fields.
5. "dark" is not treated as equivalent to "black".
6. No unsupported colors or attributes are added.
7. Unknown and absent items are not confused.

OUTPUT:
Return ONLY a valid JSON object with exactly
these seven string fields:

{
  "hat": "no",
  "upper_color": "black-white",
  "lower_color": "blue",
  "handbag": "no",
  "backpack": "no",
  "shoes": "dark",
  "description": "Người mặc áo khoác đen bên ngoài, áo thun trắng bên trong, quần xanh và đi giày tối màu."
}

The JSON above is an EXAMPLE ONLY.
Do not copy example values without visual evidence.
No markdown, no explanations, no additional fields.

If NO person is visible in any crop, return:
{
  "hat": "no",
  "upper_color": "unclear",
  "lower_color": "unclear",
  "handbag": "no",
  "backpack": "no",
  "shoes": "no",
  "description": "Không có người trong ảnh."
}"""



def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_config(path: Path) -> dict:
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"VLM config must be a JSON object: {path}")
        # Nếu file chứa các profiles, trích xuất active_profile
        if "profiles" in config and isinstance(config["profiles"], dict):
            active = config.get("active_profile", "local_lm_studio")
            if active in config["profiles"]:
                resolved = dict(config["profiles"][active])
                for k in ("endpoint_url", "model", "api_type", "api_key", "reasoning_effort", "timeout_seconds"):
                    if k in config and k not in resolved:
                        resolved[k] = config[k]
                config = resolved
    else:
        config = {}

    # Ưu tiên ghi đè từ biến môi trường (.env) nếu có
    env = {**dotenv_values(".env"), **os.environ}
    env_url = env.get("VLM_ENDPOINT_URL")
    if env_url:
        config["endpoint_url"] = env_url
    env_model = env.get("VLM_MODEL")
    if env_model:
        config["model"] = env_model
    env_api_type = env.get("VLM_API_TYPE")
    if env_api_type:
        config["api_type"] = env_api_type
    env_api_key = env.get("VLM_API_KEY") or env.get("OPENAI_API_KEY")
    if env_api_key:
        config["api_key"] = env_api_key
    if "VLM_API_KEY" in env and not env_api_key:
        config.pop("api_key", None)
    for field in ("reasoning_effort", "timeout_seconds"):
        value = env.get(f"VLM_{field.upper()}")
        if value is not None:
            config[field] = int(value) if field == "timeout_seconds" else value

    return config


def chat_completion_options(model: str, reasoning_effort: str = "") -> dict:
    """Keep local VLM parameters and use the GPT reasoning request schema."""
    # OpenAI-compatible gateways may namespace the upstream model (for example,
    # ``cx/gpt-6-luna``). Capability detection must use the underlying model ID.
    model_id = model.rsplit("/", 1)[-1]
    if model_id.startswith(("gpt-5", "gpt-6")):
        options = {"max_completion_tokens": 512}
        if reasoning_effort:
            options["reasoning_effort"] = reasoning_effort
        return options
    return {"temperature": 0.0, "max_tokens": 512}


def prepare_track(root: Path, track: dict, frames: list[dict], run_id: str) -> tuple[dict, list[Path]]:
    chosen = sorted((f for f in frames if f["track_id"] == track["track_id"]), key=lambda f: f["rank"])
    evidence = []
    paths = []
    frame_root = (root / "frames").resolve()
    for index, frame in enumerate(chosen, 1):
        path = (root / frame["frame_path"]).resolve()
        if not path.is_relative_to(frame_root) or not path.is_file():
            raise ValueError(f"Invalid frame path: {frame['frame_path']}")
        paths.append(path)
        evidence.append({
            "sample_id": f"sample_{index:03d}",
            "time_ms": round(frame["timestamp"] * 1000),
            "image_path": frame["frame_path"],
            "bbox_xyxy": frame["bbox"],
        })
    envelope = {
        "schema_version": "1.0",
        "camera_id": track["camera_id"],
        "video_id": track["video_id"],
        "run_id": run_id,
        "track_id": track["track_id"],
        "start_ms": round(track["start_time"] * 1000),
        "end_ms": round(track["end_time"] * 1000),
        "evidence": evidence,
    }
    return envelope, paths


def request_observations(url: str, model: str, api_key: str | None, envelope: dict, paths: list[Path]) -> tuple[dict, dict]:
    config = read_config(DEFAULT_CONFIG)
    if "20128" in url and model in ("gpt-6-luna", "gh/gpt-6-luna"):
        model = "cx/gpt-6-luna"
    sample_ids = [item["sample_id"] for item in envelope["evidence"]]
    encoded = create_composite_image(paths, sample_ids)
    payload = {
        "model": model or "qwen/qwen3-vl-4b",
        **chat_completion_options(model, config.get("reasoning_effort", "")),
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": COMPOSITE_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
                ]
            }
        ]
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=config.get("timeout_seconds", 120)) as response:
            body = json.load(response)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"VLM request failed: {exc}") from exc
    message = body["choices"][0]["message"]["content"]
    raw = parse_observations(message)
    observations = normalize_composite_observations(raw, sample_ids)
    return validate_observations(observations, set(sample_ids)), raw


def parse_observations(message: object) -> dict:
    """Extract structured observations from common VLM response wrappers."""
    if isinstance(message, list):
        message = "".join(part.get("text", "") for part in message if isinstance(part, dict))
    if isinstance(message, dict):
        if "attributes" in message or all(key in message for key in ("hat", "upper_color", "lower_color", "handbag", "backpack")):
            return message
        for key in ("response", "result", "output", "text", "answer", "reply", "message", "content", "generated_text"):
            if key in message:
                return parse_observations(message[key])
        raise ValueError(f"Unknown VLM response keys: {list(message)}")
    if not isinstance(message, str):
        raise ValueError(f"Unsupported VLM response type: {type(message).__name__}")
    message = message.strip()
    if "```" in message:
        for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", message, re.IGNORECASE):
            code_text = match.group(1).strip()
            try:
                parsed = json.loads(code_text)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    try:
        parsed = json.loads(message)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    first_brace = message.find("{")
    last_brace = message.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            parsed = json.loads(message[first_brace:last_brace + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    try:
        parsed = json.loads(message)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    raise ValueError(f"Could not parse valid JSON object from VLM response: {message[:120]}")


def request_predict_observations(url: str, api_key: str | None, sample: dict, path: Path) -> tuple[dict, dict]:
    """Call the server's /predict API, which accepts one image per request."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    payload = {"image_url_or_base64": f"data:image/jpeg;base64,{encoded}", "prompt": PREDICT_PROMPT}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=180) as response:
            body = json.load(response)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"VLM request failed for {sample['sample_id']}: {exc}") from exc
    raw = parse_observations(body)
    observations = normalize_single_image(raw, sample["sample_id"])
    return validate_observations(observations, {sample["sample_id"]}), raw


def create_composite_image(paths: list[Path], sample_ids: list[str], target_h: int = 300) -> str:
    """Resize crops with Lanczos and stitch horizontally with sample_id labels."""
    resized = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        new_w = max(int(w * (target_h / h)), 20)
        resized.append(im.resize((new_w, target_h), Image.Resampling.LANCZOS))
    total_w = sum(im.size[0] for im in resized) + (len(resized) - 1) * 12
    composite = Image.new("RGB", (total_w, target_h + 30), color=(255, 255, 255))
    draw = ImageDraw.Draw(composite)
    x = 0
    for sid, im in zip(sample_ids, resized, strict=True):
        composite.paste(im, (x, 30))
        draw.text((x + 6, 8), sid, fill=(0, 0, 0))
        x += im.size[0] + 12
    buf = io.BytesIO()
    composite.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_color_tokens(value: object) -> list[str] | None:
    """Parse color string(s) into canonical color names.

    1. If the full trimmed string is in CANONICAL_COLORS, return [CANONICAL_COLORS[val]].
    2. Check two-color compound patterns (e.g. 'black-white', 'blue-black', 'red-black').
    3. Split ONLY on real delimiters: -, /, ,, ;, &, ' và ', ' and '.
    4. Normalize each token and return valid canonical colors without duplicates.
    """
    if not value:
        return None
    raw_str = str(value).strip().lower()
    if raw_str in ("", "null", "none", "unclear", "unknown", "not visible"):
        return None

    clean = raw_str.strip('".\', ')
    if not clean:
        return None

    # 1. Direct whole-string match (e.g. 'navy', 'dark blue', 'xanh lá', 'tối màu')
    if clean in CANONICAL_COLORS:
        return [CANONICAL_COLORS[clean]]

    # 2. Compound patterns like 'black-white', 'red-black', 'xanh đen'
    two_color_patterns = [
        (r"^(?:sọc\s+)?(?:đen[\s-]+trắng|black[\s-]+white)$", ["black", "white"]),
        (r"^(?:sọc\s+)?(?:trắng[\s-]+đen|white[\s-]+black)$", ["white", "black"]),
        (r"^(?:đỏ[\s-]+đen|red[\s-]+black)$", ["red", "black"]),
        (r"^(?:đen[\s-]+đỏ|black[\s-]+red)$", ["black", "red"]),
        (r"^(?:xanh[\s-]+trắng|blue[\s-]+white)$", ["blue", "white"]),
        (r"^(?:trắng[\s-]+xanh|white[\s-]+blue)$", ["white", "blue"]),
        (r"^(?:vàng[\s-]+đen|yellow[\s-]+black)$", ["yellow", "black"]),
        (r"^(?:đen[\s-]+vàng|black[\s-]+yellow)$", ["black", "yellow"]),
        (r"^(?:xanh[\s-]+đen|blue[\s-]+black)$", ["blue", "black"]),
        (r"^(?:đen[\s-]+xanh|black[\s-]+blue)$", ["black", "blue"]),
    ]
    for pat, cols in two_color_patterns:
        if re.search(pat, clean):
            return cols

    # 3. Split on actual delimiters (hyphen, slash, comma, semicolon, ampersand, 'và', 'and')
    # DO NOT use character class [-/, và&]+ which splits on individual letters 'v', 'à'
    delimiter_pattern = r"\s*(?:[-/,;]|&|\bvà\b|\band\b)\s*"
    parts = [p.strip('".\', ') for p in re.split(delimiter_pattern, clean) if p.strip('".\', ')]

    found = []
    for p in parts:
        canonical = CANONICAL_COLORS.get(p)
        if canonical and canonical not in found:
            found.append(canonical)

    return found if found else None


def extract_part_phrases(desc_text: str, part: str) -> list[str]:
    """Trích xuất tất cả các cụm từ mô tả một bộ phận/phụ kiện cụ thể (hỗ trợ nhiều lớp áo)."""
    if not desc_text:
        return []
    desc_l = desc_text.lower()

    # Ranh giới dừng: dừng khi gặp dấu câu hoặc chuyển sang mô tả bộ phận/phụ kiện/hành động khác
    # Bao gồm phụ kiện có thể lẫn màu: mũ, nón, khăn, khăn quàng, balo, túi, giày, dép, kính, thắt lưng, v.v.
    stop_lookahead = (
        r"(?=[,;.!?\n]|\s+(?:và|cùng|kèm)?\s*(?:"
        r"áo|quần|váy|chân\s*váy|đeo|mang|xách|cầm|đội|đi|quàng|"
        r"ba\s*lô|balo|backpack|túi|cặp|mũ|nón|giày|dép|ủng|sandal|"
        r"khăn|khăn\s*quàng|khăn\s*choàng|khăn\s*len|khẩu\s*trang|kính|mắt\s*kính|"
        r"thắt\s*lưng|dây\s*nịt|dây\s*đeo|quai\s*đeo|dù|ô|vali|"
        r"ngồi|đứng|bước|chạy|nhìn|nói|cầm\s+trên\s+tay)\b|$)"
    )

    part_starts = {
        "upper": (
            r"\b(?:mặc\s+)?(áo(?:\s+(?:khoác|len|thun|phông|sơ\s*mi|hoodie|vest|choàng|dài\s*tay|ngắn\s*tay|cộc\s*tay))?\b\s*.*?)"
            + stop_lookahead
        ),
        "lower": (
            r"\b(?:mặc\s+)?((?:quần|chân\s*váy|váy)(?:\s+(?:dài|short|đùi|bò|jeans?|kaki|tây|âu|thể\s*thao))?\b\s*.*?)"
            + stop_lookahead
        ),
        "hat": (
            r"\b((?:đội\s+)?(?:mũ|nón)(?:\s+(?:len|lưỡi\s*trai|bảo\s*hiểm|rộng\s*vành|cối|lá|kết))?\b\s*.*?)"
            + stop_lookahead
        ),
        "handbag": (
            r"\b((?:mang|xách|cầm|đeo)?\s*(?:túi\s*xách|túi\s*đeo|túi\s*bao\s*tử|túi|cặp\s*xách|cặp)\b\s*.*?)"
            + stop_lookahead
        ),
        "backpack": (
            r"\b((?:đeo|mang|khoác)?\s*(?:ba\s*lô|balo|backpack)\b\s*.*?)"
            + stop_lookahead
        ),
        "shoes": (
            r"\b((?:(?:đi|mang|xỏ)\s+)?(?:giày|dép|ủng|sandal)(?:\s+(?:thể\s*thao|da|lười|cao\s*gót|sneaker))?\b\s*.*?)"
            + stop_lookahead
        ),
    }

    pattern = part_starts.get(part)
    if not pattern:
        return []
    return [m.group(1).strip() for m in re.finditer(pattern, desc_l) if m.group(1).strip()]


def extract_part_phrase(desc_text: str, part: str) -> str | None:
    """Trích xuất cụm từ mô tả một bộ phận/phụ kiện cụ thể, nhận diện rõ ranh giới để không lẫn bộ phận khác."""
    phrases = extract_part_phrases(desc_text, part)
    return phrases[0] if phrases else None


def extract_colors_from_phrase(phrase: str) -> list[str]:
    """Trích xuất tất cả các nhãn màu canonical từ một đoạn mô tả (ví dụ 'sọc đen trắng' -> ['black', 'white'])."""
    if not phrase:
        return []
    phrase_l = phrase.lower()
    # Các tổ hợp 2 màu thông dụng (giữ đúng thứ tự xuất hiện)
    two_color_patterns = [
        (r"(?:sọc\s+)?(?:đen\s+trắng|black[\s-]+white)", ["black", "white"]),
        (r"(?:sọc\s+)?(?:trắng\s+đen|white[\s-]+black)", ["white", "black"]),
        (r"(?:đỏ\s+đen|red[\s-]+black)", ["red", "black"]),
        (r"(?:đen\s+đỏ|black[\s-]+red)", ["black", "red"]),
        (r"(?:xanh\s+trắng|blue[\s-]+white)", ["blue", "white"]),
        (r"(?:trắng\s+xanh|white[\s-]+blue)", ["white", "blue"]),
        (r"(?:vàng\s+đen|yellow[\s-]+black)", ["yellow", "black"]),
        (r"(?:đen\s+vàng|black[\s-]+yellow)", ["black", "yellow"]),
        (r"(?:xanh\s+đen|blue[\s-]+black)", ["blue", "black"]),
        (r"(?:đen\s+xanh|black[\s-]+blue)", ["black", "blue"]),
    ]
    for pat, cols in two_color_patterns:
        if re.search(pat, phrase_l):
            return cols

    tokens = [
        (r"\b(?:đen|black)\b", "black"),
        (r"\b(?:trắng|white)\b", "white"),
        (r"\b(?:xanh\s+(?:lá|lá\s*cây)|green)\b", "green"),
        (r"\b(?:xanh(?![\s-]+(?:lá|lá\s*cây))\s*(?:dương|lam|navy|biển|nước\s*biển)?|blue|navy)\b", "blue"),
        (r"\b(?:đỏ|red)\b", "red"),
        (r"\b(?:vàng|yellow)\b", "yellow"),
        (r"\b(?:hồng|pink)\b", "pink"),
        (r"\b(?:tím|purple)\b", "purple"),
        (r"\b(?:cam|orange)\b", "orange"),
        (r"\b(?:nâu|brown|da\s+bò)\b", "brown"),
        (r"\b(?:xám|ghi|grey|gray)\b", "gray"),
        (r"\b(?:be|kem|beige)\b", "beige"),
        (r"\b(?:tối\s+màu|dark)\b", "dark"),
    ]
    found = []
    for pat, col in tokens:
        if re.search(pat, phrase_l) and col not in found:
            found.append(col)
    if "dark" in found and len(found) > 1:
        found.remove("dark")
    return found


def refine_attributes_from_description(
    attributes: dict[str, dict],
    desc_text: str | None,
    sample_ids: list[str] | None = None,
) -> None:
    """Refine and supplement attribute observations using description text without contradictory overwrites."""
    if not desc_text or not isinstance(desc_text, str):
        return

    sample_evidence = list(sample_ids) if sample_ids else []

    part_mapping = {
        "upper_clothing": "upper",
        "lower_clothing": "lower",
        "hat": "hat",
        "handbag": "handbag",
        "backpack": "backpack",
        "shoes": "shoes",
    }

    for attr_name, part_key in part_mapping.items():
        item = attributes.get(attr_name)
        if not item or not isinstance(item, dict):
            continue

        phrases = extract_part_phrases(desc_text, part_key)
        if not phrases:
            continue

        extracted = []
        for phrase in phrases:
            for col in extract_colors_from_phrase(phrase):
                if col not in extracted:
                    extracted.append(col)

        # 1. If present is False: explicit negative assertion from VLM, NEVER overwrite with description
        if item.get("present") is False:
            continue

        # 2. If present is None (unclear or missing from VLM):
        # Do not arbitrarily turn null into True unless there are explicit valid colors or affirmative phrase
        if item.get("present") is None:
            if extracted:
                item["present"] = True
                item["colors"] = extracted
                item["evidence_ids"] = list(sample_evidence)
            elif (
                (attr_name in ("upper_clothing", "lower_clothing") and any(phrases))
                or any(k in p for p in phrases for k in ("mặc", "đội", "đi", "mang", "đeo", "xách", "có"))
            ):
                item["present"] = True
                item["colors"] = None
                item["evidence_ids"] = list(sample_evidence)
            continue

        # 3. If present is True:
        if item.get("present") is True:
            curr_colors = item.get("colors") or []

            # 3a. If no colors currently known, accept extracted colors
            if not curr_colors:
                if extracted:
                    item["colors"] = extracted
            # 3b. If currently generic 'dark', refine to specific color(s)
            elif curr_colors == ["dark"] and extracted and extracted != ["dark"]:
                # If refining upper_clothing, guard against borrowing 'black' from a black hat/backpack
                if attr_name == "upper_clothing" and "black" in extracted:
                    hat = attributes.get("hat")
                    hat_has_black = hat and hat.get("colors") and "black" in hat.get("colors", [])
                    bp = attributes.get("backpack")
                    bp_has_black = bp and bp.get("colors") and "black" in bp.get("colors", [])
                    if hat_has_black or bp_has_black:
                        extracted_filtered = [c for c in extracted if c != "black"]
                        if extracted_filtered:
                            item["colors"] = extracted_filtered
                    else:
                        item["colors"] = extracted
                else:
                    item["colors"] = extracted
            # 3c. If specific colors already present, only supplement when sharing at least one color
            elif extracted:
                if any(c in extracted for c in curr_colors):
                    combined = list(curr_colors)
                    for c in extracted:
                        if c not in combined:
                            combined.append(c)
                    item["colors"] = combined
                # Contradiction: curr_colors and extracted share no colors -> keep curr_colors untouched!


def enforce_description_consistency(
    attributes: dict[str, dict],
    desc_text: str | None,
    sample_ids: list[str] | None = None,
) -> None:
    """Ensure metadata strictly matches description semantics and resolves contradictions.

    Rules:
    - Đi giày đen: present=true, colors=["black"]
    - Đi giày nhưng không rõ màu: present=true, colors=null
    - Chân bị che khuất, không xác định được: present=null, colors=null
    - Nhìn rõ chân trần, không có giày: present=false, colors=null
    - Never leak accessory colors (hat, backpack, handbag, shoes, scarf) into upper clothing.
    """
    if not desc_text or not isinstance(desc_text, str):
        return

    desc_l = desc_text.lower()
    sample_evidence = list(sample_ids) if sample_ids else []

    shoes = attributes.get("shoes")
    if shoes and isinstance(shoes, dict):
        # 1a. Absent / barefoot
        if re.search(r"\b(?:không\s+(?:mang|đi|xỏ|có)\s+(?:giày|dép|ủng|sandal)|chân\s+trần|chân\s+đất|không\s+giày)\b", desc_l):
            shoes["present"] = False
            shoes["colors"] = None
            shoes["evidence_ids"] = list(sample_evidence)
        # 1b. Occluded / unclear
        elif re.search(r"\b(?:(?:chân|bàn\s*chân|thân\s*dưới)\s+bị\s+che\s*khuất|không\s+(?:thấy|quan\s*sát\s*được|rõ)\s+(?:chân|bàn\s*chân)|chân\s+bị\s+khuất)\b", desc_l):
            shoes["present"] = None
            shoes["colors"] = None
            shoes["evidence_ids"] = []
        # 1c. Shoes present but unclear color (including sáng màu)
        elif (
            re.search(r"\b(?:(?:đi|mang|xỏ)\s+(?:giày|dép|ủng|sandal)(?:\s+(?:thể\s*thao|da|lười|cao\s*gót|sneaker))?\s*(?:sáng\s+màu|không\s+rõ\s+màu|chưa\s+rõ\s+màu|không\s+xác\s+định|không\s+rõ))\b", desc_l)
            or re.search(r"\b(?:giày|dép)\s+(?:sáng\s+màu|không\s+rõ\s+màu|chưa\s+rõ\s+màu|không\s+rõ)\b", desc_l)
        ):
            shoes["present"] = True
            shoes["colors"] = None
            shoes["evidence_ids"] = list(sample_evidence)

    # 2. General / combined negative phrase (e.g. 'không mang túi xách, ba lô hay giày')
    for m in re.finditer(r"\bkhông\s+(?:mang|đeo|xách|có|đội|đi)\s+([^.;!\n]+)", desc_l):
        clause = re.split(
            r"(?:,\s*|\s+(?:và|nhưng|còn)\s+)(?=(?:mặc|đeo|mang|đội|đi|xách|cầm|có)\b)",
            m.group(1), maxsplit=1,
        )[0]
        if any(w in clause for w in ("giày", "dép", "ủng", "sandal")):
            if shoes:
                shoes["present"] = False
                shoes["colors"] = None
                shoes["evidence_ids"] = list(sample_evidence)
        if any(w in clause for w in ("túi", "cặp")):
            hb = attributes.get("handbag")
            if hb:
                hb["present"] = False
                hb["colors"] = None
                hb["evidence_ids"] = list(sample_evidence)
        if any(w in clause for w in ("ba lô", "balo", "backpack")):
            bp = attributes.get("backpack")
            if bp:
                bp["present"] = False
                bp["colors"] = None
                bp["evidence_ids"] = list(sample_evidence)
        if any(w in clause for w in ("mũ", "nón")):
            hat = attributes.get("hat")
            if hat:
                hat["present"] = False
                hat["colors"] = None
                hat["evidence_ids"] = list(sample_evidence)

    # 3. Individual accessory absence/occlusion
    hat = attributes.get("hat")
    if hat and isinstance(hat, dict):
        if re.search(r"\b(?:không\s+(?:đội|mang|có)\s+(?:mũ|nón)|đầu\s+trần|không\s+đội\s+mũ|không\s+mũ)\b", desc_l):
            hat["present"] = False
            hat["colors"] = None
            hat["evidence_ids"] = list(sample_evidence)
        elif re.search(r"\b(?:phần\s+đầu|đầu)\s+bị\s+che\s*khuất\b", desc_l):
            hat["present"] = None
            hat["colors"] = None
            hat["evidence_ids"] = []

    handbag = attributes.get("handbag")
    if handbag and isinstance(handbag, dict):
        if re.search(r"\b(?:không\s+(?:mang|xách|cầm|đeo|có)\s+(?:túi\s*xách|túi|cặp)|không\s+túi\s*xách|không\s+túi)\b", desc_l):
            handbag["present"] = False
            handbag["colors"] = None
            handbag["evidence_ids"] = list(sample_evidence)
        elif re.search(r"\b(?:hai\s+tay|tay)\s+bị\s+che\s*khuất\b", desc_l):
            handbag["present"] = None
            handbag["colors"] = None
            handbag["evidence_ids"] = []

    backpack = attributes.get("backpack")
    if backpack and isinstance(backpack, dict):
        if re.search(r"\b(?:không\s+(?:đeo|mang|khoác|có)\s+(?:ba\s*lô|balo|backpack)|không\s+ba\s*lô|không\s+balo)\b", desc_l):
            backpack["present"] = False
            backpack["colors"] = None
            backpack["evidence_ids"] = list(sample_evidence)
        elif re.search(r"\b(?:lưng|phía\s+sau)\s+bị\s+che\s*khuất\b", desc_l):
            backpack["present"] = None
            backpack["colors"] = None
            backpack["evidence_ids"] = []

    # 4. Clean cross-part contamination from upper_clothing:
    # If upper has both 'dark' and 'black', and hat or backpack has 'black', hat color leaked into upper!
    upper = attributes.get("upper_clothing")
    if upper and isinstance(upper, dict) and upper.get("colors"):
        cols = list(upper["colors"])
        if "dark" in cols and "black" in cols:
            hat_black = hat and hat.get("colors") and "black" in hat.get("colors", [])
            bp_black = backpack and backpack.get("colors") and "black" in backpack.get("colors", [])
            shoes_black = shoes and shoes.get("colors") and "black" in shoes.get("colors", [])
            if hat_black or bp_black or shoes_black:
                cols = [c for c in cols if c != "black"]
            else:
                cols = [c for c in cols if c != "dark"]
            upper["colors"] = cols if cols else ["dark"]


def normalize_composite_observations(raw: dict, sample_ids: list[str]) -> dict:
    """Map composite VLM response to Schema 1.0 observations."""
    if "attributes" not in raw:
        def accessory(value: object) -> dict:
            if isinstance(value, bool):
                present = value
                colors = None
            elif value is None:
                present = None
                colors = None
            else:
                label = str(value).strip().lower()
                if label in ("no", "absent", "false", "none", "without", "no hat", "not wearing"):
                    present = False
                    colors = None
                elif label in ("yes", "present", "true", "with"):
                    present = True
                    colors = None
                elif label in ("unclear", "unknown"):
                    present = None
                    colors = None
                else:
                    # Specific color given (e.g. "gray", "black", "red", "black-red")
                    present = True
                    colors = parse_color_tokens(label)
            return {"present": present, "colors": colors, "evidence_ids": list(sample_ids) if present is not None else []}

        def clothing(value: object) -> tuple[dict, str | None]:
            label = str(value).strip().lower()
            if label in ("", "unclear", "unknown", "none", "not visible", "null"):
                return {"present": None, "colors": None, "evidence_ids": []}, None
            clean_color = label.strip('".\', ')
            colors = parse_color_tokens(clean_color)
            return {"present": True, "colors": colors, "evidence_ids": list(sample_ids)}, clean_color

        upper_item, upper_raw = clothing(raw.get("upper_color"))
        lower_item, lower_raw = clothing(raw.get("lower_color"))
        hat_item = accessory(raw.get("hat"))
        handbag_item = accessory(raw.get("handbag"))
        backpack_item = accessory(raw.get("backpack"))
        shoes_item = accessory(raw.get("shoes"))

        attributes = {
            "hat": hat_item,
            "upper_clothing": upper_item,
            "lower_clothing": lower_item,
            "handbag": handbag_item,
            "backpack": backpack_item,
            "shoes": shoes_item,
        }

        # Fallback & tinh chỉnh thuộc tính từ description mà không ghi đè mâu thuẫn
        desc_text = str(raw.get("description", "")).strip()
        if desc_text:
            refine_attributes_from_description(attributes, desc_text, sample_ids)
            enforce_description_consistency(attributes, desc_text, sample_ids)

        color_vi = {
            "black": "đen", "white": "trắng", "blue": "xanh", "dark blue": "xanh đậm", "light blue": "xanh nhạt",
            "red": "đỏ", "green": "xanh lá", "brown": "nâu", "gray": "xám", "grey": "xám",
            "yellow": "vàng", "pink": "hồng", "purple": "tím", "orange": "cam", "dark": "tối màu", "plaid": "kẻ caro",
            "patterned": "họa tiết"
        }
        clothing_parts = []
        for item, label, raw_c in (
            (upper_item, "áo", upper_raw),
            (lower_item, "quần", lower_raw),
        ):
            if item["present"] is True:
                if item["colors"]:
                    if len(item["colors"]) > 1:
                        c_vi = " và ".join(color_vi.get(c.lower(), c) for c in item["colors"])
                        clothing_parts.append(f"{label} {c_vi}")
                    else:
                        c = item["colors"][0].lower()
                        if c in ("dark", "plaid", "patterned"):
                            clothing_parts.append(f"{label} {color_vi.get(c, c)}")
                        else:
                            clothing_parts.append(f"{label} màu {color_vi.get(c, c)}")
                elif raw_c in ("patterned", "plaid", "dark"):
                    clothing_parts.append(f"{label} {color_vi.get(raw_c, raw_c)}")
                elif raw_c:
                    clothing_parts.append(f"{label} {raw_c}")
                else:
                    clothing_parts.append(label)
        acc_parts = []
        for name, phrase in (("hat", "đội mũ"), ("handbag", "mang túi xách"), ("backpack", "đeo ba lô")):
            if attributes[name]["present"] is True:
                item_colors = attributes[name].get("colors")
                if item_colors:
                    c_vi = " và ".join(color_vi.get(c.lower(), c) for c in item_colors)
                    acc_parts.append(f"{phrase} màu {c_vi}")
                else:
                    acc_parts.append(phrase)

        if clothing_parts:
            text = "Người mặc " + ", ".join(clothing_parts)
            if acc_parts:
                text += "; " + ", ".join(acc_parts)
            text += "."
        elif acc_parts:
            text = "Người " + ", ".join(acc_parts) + "."
        else:
            text = "Một người xuất hiện trong ảnh."

        desc_raw = str(raw.get("description", "")).strip()
        final_desc = desc_raw if desc_raw and any(ord(c) > 127 for c in desc_raw) else text

        return {
            "attributes": attributes,
            "description": {"text": final_desc, "language": "vi", "evidence_ids": list(sample_ids)},
        }

    observed = normalize_single_image(raw, sample_ids[0])
    desc_text = str(raw.get("description", "")).strip()
    if desc_text:
        refine_attributes_from_description(observed["attributes"], desc_text, sample_ids)
        enforce_description_consistency(observed["attributes"], desc_text, sample_ids)
    for item in observed["attributes"].values():
        if item["present"] is not None:
            item["evidence_ids"] = list(sample_ids)
    observed["description"]["evidence_ids"] = list(sample_ids)
    return observed


def request_composite_observations(url: str, api_key: str | None, envelope: dict, paths: list[Path]) -> tuple[dict, dict]:
    """Call /predict with a single composite image containing all selected track frames."""
    sample_ids = [item["sample_id"] for item in envelope["evidence"]]
    encoded = create_composite_image(paths, sample_ids)
    payload = {"image_url_or_base64": f"data:image/jpeg;base64,{encoded}", "prompt": COMPOSITE_PROMPT}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=180) as response:
            body = json.load(response)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"VLM composite request failed: {exc}") from exc
    raw = parse_observations(body)
    observations = normalize_composite_observations(raw, sample_ids)
    return validate_observations(observations, set(sample_ids)), raw


def normalize_single_image(raw: dict, sample_id: str) -> dict:
    """Repair small-model formatting errors without adding visual claims."""
    if "attributes" not in raw:
        def accessory(value: object) -> dict:
            label = str(value).strip().lower()
            if label in ("yes", "present", "true", "with"):
                present = True
                colors = None
            elif label in ("no", "absent", "false", "none", "without"):
                present = False
                colors = None
            elif label in ("", "unclear", "unknown", "none", "not visible", "null"):
                present = None
                colors = None
            else:
                present = True
                colors = parse_color_tokens(label)
            return {"present": present, "colors": colors, "evidence_ids": [sample_id] if present is not None else []}

        def clothing(value: object) -> dict:
            label = str(value).strip().lower()
            if label in ("", "unclear", "unknown", "none", "not visible", "null"):
                return {"present": None, "colors": None, "evidence_ids": []}
            colors = parse_color_tokens(label)
            return {"present": True, "colors": colors, "evidence_ids": [sample_id]}

        attributes = {"hat": accessory(raw.get("hat")),
                      "upper_clothing": clothing(raw.get("upper_color")),
                      "lower_clothing": clothing(raw.get("lower_color")),
                      "handbag": accessory(raw.get("handbag")),
                      "backpack": accessory(raw.get("backpack")),
                      "shoes": accessory(raw.get("shoes"))}
        return {"attributes": attributes,
                "description": {"text": "Một người xuất hiện trong ảnh.", "language": "vi", "evidence_ids": [sample_id]}}

    source = raw.get("attributes", {})
    if not isinstance(source, dict):
        raise ValueError("VLM did not return attribute observations")
    attributes = {}
    for name in FIELDS:
        item = source.get(name)
        if item is None:
            attributes[name] = {"present": None, "colors": None, "evidence_ids": []}
            continue
        if isinstance(item, bool):
            attributes[name] = {"present": item, "colors": None, "evidence_ids": [sample_id]}
            continue
        if not isinstance(item, dict):
            raise ValueError(f"Unsupported VLM value for {name}: {item!r}")
        present = item.get("present")
        if present is not None and not isinstance(present, bool):
            raise ValueError(f"Invalid VLM present value for {name}: {present!r}")
        colors = item.get("colors") if present is True else None
        if isinstance(colors, str):
            colors = [colors]
        if colors == []:
            colors = None
        attributes[name] = {"present": present, "colors": colors,
                            "evidence_ids": [sample_id] if present is not None else []}
    return {"attributes": attributes,
            "description": {"text": "Một người xuất hiện trong ảnh.", "language": "vi", "evidence_ids": [sample_id]}}


def aggregate_observations(per_sample: list[dict], samples: list[dict]) -> dict:
    """Combine independently analyzed frames without inventing new evidence."""
    attributes = {}
    for name in FIELDS:
        positive = [item[name] for item in (result["attributes"] for result in per_sample) if item[name]["present"] is True]
        negative = [item[name] for item in (result["attributes"] for result in per_sample) if item[name]["present"] is False]
        if name in ("hat", "handbag", "backpack") and positive and negative:
            attributes[name] = {"present": None, "colors": None, "evidence_ids": []}
        elif positive:
            votes = Counter(color for item in positive for color in (item["colors"] or []))
            winner = None
            if votes:
                ranked = votes.most_common()
                if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
                    winner = ranked[0][0]
            support = [item for item in positive if winner is None or winner in (item["colors"] or [])]
            ids = list(dict.fromkeys(sample_id for item in support for sample_id in item["evidence_ids"]))
            attributes[name] = {"present": True, "colors": [winner] if winner else None, "evidence_ids": ids}
        elif negative:
            ids = list(dict.fromkeys(sample_id for item in negative for sample_id in item["evidence_ids"]))
            attributes[name] = {"present": False, "colors": None, "evidence_ids": ids}
        else:
            attributes[name] = {"present": None, "colors": None, "evidence_ids": []}

    clothing = []
    accessories = []
    color_vi = {"black": "đen", "dark": "tối màu", "white": "trắng", "blue": "xanh", "red": "đỏ", "green": "xanh lá", "brown": "nâu", "gray": "xám", "grey": "xám", "yellow": "vàng", "pink": "hồng", "purple": "tím", "orange": "cam"}
    for name, label in (("upper_clothing", "áo"), ("lower_clothing", "quần")):
        item = attributes[name]
        if item["present"] is True:
            colors = item["colors"]
            c = colors[0].lower() if colors else None
            if c in ("dark", "plaid", "patterned"):
                clothing.append(f"{label} {color_vi.get(c, c)}")
            elif c:
                clothing.append(f"{label} màu {color_vi.get(c, c)}")
            else:
                clothing.append(label)
    for name, phrase in (("hat", "đội mũ"), ("handbag", "mang túi xách"), ("backpack", "đeo ba lô")):
        if attributes[name]["present"] is True:
            accessories.append(phrase)
    if clothing:
        text = "Người mặc " + ", ".join(clothing)
        if accessories:
            text += "; " + ", ".join(accessories)
        text += "."
    elif accessories:
        text = "Người " + ", ".join(accessories) + "."
    else:
        text = "Một người xuất hiện trong ảnh."
    cited = list(dict.fromkeys(sample_id for name in FIELDS for sample_id in attributes[name]["evidence_ids"] if attributes[name]["present"] is True))
    if not cited:
        cited = [sample["sample_id"] for sample in samples]
    return {"attributes": attributes, "description": {"text": text, "language": "vi", "evidence_ids": cited}}


def validate_observations(observations: dict, sample_ids: set[str]) -> dict:
    if set(observations) != {"attributes", "description"}:
        raise ValueError("VLM response must contain only attributes and description")
    attributes = observations["attributes"]
    if not isinstance(attributes, dict) or set(attributes) != set(FIELDS):
        raise ValueError("Missing or unexpected attribute fields")
    for name, item in attributes.items():
        if not isinstance(item, dict) or set(item) != {"present", "colors", "evidence_ids"}:
            raise ValueError(f"Invalid {name} structure")
        present, colors, ids = item["present"], item["colors"], item["evidence_ids"]
        if present is not None and not isinstance(present, bool):
            raise ValueError(f"Invalid {name}.present")
        if not isinstance(ids, list) or any(not isinstance(i, str) or i not in sample_ids for i in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid {name}.evidence_ids")
        if present is None and ids:
            raise ValueError(f"Unknown {name} cannot cite evidence")
        if present is not None and not ids:
            raise ValueError(f"Asserted {name} requires evidence")
        if colors is not None and (present is not True or not isinstance(colors, list) or not colors or any(not isinstance(c, str) or not c.strip() for c in colors)):
            raise ValueError(f"Invalid {name}.colors")
    description = observations["description"]
    if not isinstance(description, dict) or set(description) != {"text", "language", "evidence_ids"}:
        raise ValueError("Invalid description structure")
    if not isinstance(description["text"], str) or not description["text"].strip() or description["language"] != "vi":
        raise ValueError("Description must be nonempty Vietnamese text")
    ids = description["evidence_ids"]
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in sample_ids for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Invalid description.evidence_ids")
    return observations


def _analyze_track_with_raw(
    envelope: dict,
    image_paths: list[Path],
    *,
    url: str,
    api_type: str = "predict",
    model: str = "",
    api_key: str | None = None,
) -> tuple[dict, dict | None]:
    """Send already selected images for one track to the VLM and keep raw responses.

    ``envelope`` contains camera/video/run/track IDs, start/end time and an
    evidence list with sample_id, time_ms, image_path and bbox_xyxy. Image paths
    correspond to that evidence list in order. Frame selection belongs upstream.
    """
    evidence = envelope["evidence"]
    if not evidence or len(evidence) != len(image_paths):
        raise ValueError("A track needs at least one image per evidence item")
    sample_ids = {item["sample_id"] for item in evidence}
    if len(sample_ids) != len(evidence):
        raise ValueError("sample_id must be unique within a track")
    if api_type == "composite":
        endpoint = url if urlsplit(url).path.rstrip("/").endswith("/predict") else url.rstrip("/") + "/predict"
        observations, raw_record_data = request_composite_observations(endpoint, api_key, envelope, image_paths)
        raw_record = {
            "track_id": envelope["track_id"],
            "vlm_raw": raw_record_data,
            "per_sample": [
                {"sample_id": sample["sample_id"], "observations": observations, "vlm_raw": raw_record_data}
                for sample in evidence
            ],
        }
    elif api_type == "predict":
        endpoint = url if urlsplit(url).path.rstrip("/").endswith("/predict") else url.rstrip("/") + "/predict"
        responses = [request_predict_observations(endpoint, api_key, sample, path)
                     for sample, path in zip(evidence, image_paths, strict=True)]
        observations = aggregate_observations([normalized for normalized, _ in responses], evidence)
        raw_record = {"track_id": envelope["track_id"], "per_sample": [
            {"sample_id": sample["sample_id"], "observations": normalized, "vlm_raw": raw}
            for sample, (normalized, raw) in zip(evidence, responses, strict=True)
        ]}
    elif api_type == "openai":
        observations, raw_record_data = request_observations(url, model, api_key, envelope, image_paths)
        raw_record = {
            "track_id": envelope["track_id"],
            "vlm_raw": raw_record_data,
            "per_sample": [
                {"sample_id": sample["sample_id"], "observations": observations, "vlm_raw": raw_record_data}
                for sample in evidence
            ],
        }
    else:
        raise ValueError(f"Unsupported api_type: {api_type}")
    validate_observations(observations, sample_ids)
    result = {**{key: value for key, value in envelope.items() if key != "evidence"},
              **observations, "evidence": evidence}
    return result, raw_record


def is_non_person_observation(observations: dict) -> bool:
    """Kiểm tra xem VLM có xác định là không có người (crop rác do detector nhận nhầm) hay không."""
    if not isinstance(observations, dict):
        return False
    desc = observations.get("description", "")
    desc_text = desc.get("text", "") if isinstance(desc, dict) else str(desc or "")
    desc_lower = desc_text.lower().strip()
    return any(k in desc_lower for k in (
        "không có người", "không thấy người", "không phát hiện người", "no person", "empty background", "nền trống"
    ))


def analyze_track(
    envelope: dict,
    image_paths: list[Path],
    *,
    url: str,
    api_type: str = "predict",
    model: str = "",
    api_key: str | None = None,
) -> dict:
    """Return one schema 1.0 JSON object for supplied images of one track."""
    result, _ = _analyze_track_with_raw(
        envelope, image_paths, url=url, api_type=api_type, model=model, api_key=api_key
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON file containing endpoint_url, model and api_type")
    parser.add_argument("--url", help="Override endpoint_url from the config file")
    parser.add_argument("--model", help="Override model from the config file")
    parser.add_argument("--api-type", choices=["composite", "predict", "openai"], help="Override api_type from config")
    parser.add_argument("--api-key-env", default="VLM_API_KEY")
    parser.add_argument("--run-id", default="demo_run_001")
    parser.add_argument("--root", type=Path, default=Path("data/tracking/demo"))
    parser.add_argument("--track-id", help="One track ID; default: every track with selected frames")
    parser.add_argument("--output", type=Path, default=Path("data/attributes/demo_attributes.auto.jsonl"))
    parser.add_argument("--ping", action="store_true", help="Kiểm tra kết nối tới VLM server rồi thoát")
    args = parser.parse_args()
    config = read_config(args.config)
    api_key = os.getenv(args.api_key_env) or config.get("api_key")
    probe_headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = args.url or config.get("endpoint_url", "")
    api_type = args.api_type or config.get("api_type", "composite")
    model = args.model or config.get("model", "")

    if args.ping:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            print(f"❌ Chưa cấu hình endpoint_url hợp lệ trong {args.config}")
            return
        if api_type == "openai":
            base_url = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
            probe_url = f"{base_url}/v1/models"
        else:
            probe_url = url if urlsplit(url).path.rstrip("/").endswith("/predict") else url.rstrip("/") + "/predict"
        try:
            req = Request(probe_url, headers=probe_headers, method="GET")
            with urlopen(req, timeout=10):
                print(f"✅ VLM server ({api_type.upper()}: {model or 'default'}) tại {url} đang hoạt động bình thường!")
        except HTTPError as exc:
            if exc.code in (200, 400, 405, 422):
                print(f"✅ VLM server ({api_type.upper()}) tại {url} đang hoạt động bình thường! (HTTP {exc.code})")
            else:
                print(f"❌ Lỗi kết nối VLM server: HTTP {exc.code} ({exc.reason})")
        except Exception as exc:
            print(f"❌ Không thể kết nối tới VLM server {url}: {exc}")
        return

    if not isinstance(url, str) or not url.startswith(("http://", "https://")) or "YOUR_HOST" in url:
        parser.error(f"Set endpoint_url in {args.config} to the VLM HTTP endpoint")
    if api_type not in ("predict", "openai", "composite"):
        parser.error(f"api_type in {args.config} must be composite, predict or openai")
    if api_type == "openai" and (not isinstance(model, str) or not model.strip() or model == "YOUR_VLM_MODEL"):
        parser.error(f"Set model in {args.config} to the VLM model name")
    frames = read_jsonl(args.root / "metadata/frames.jsonl")
    tracks = read_jsonl(args.root / "metadata/tracks.jsonl")
    selected_ids = {frame["track_id"] for frame in frames}
    if args.track_id and args.track_id not in selected_ids:
        parser.error(f"No selected frames for {args.track_id}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_path = args.output.with_suffix(".raw.jsonl")
    json_path = args.output.with_suffix(".json")

    # Probe connectivity before wiping existing outputs
    if api_type == "openai":
        base_url = f"{urlsplit(url).scheme}://{urlsplit(url).netloc}"
        probe_url = f"{base_url}/v1/models"
    else:
        probe_url = url if urlsplit(url).path.rstrip("/").endswith("/predict") else url.rstrip("/") + "/predict"

    try:
        req = Request(probe_url, headers=probe_headers, method="GET")
        with urlopen(req, timeout=10):
            pass
    except HTTPError as exc:
        if exc.code not in (200, 400, 405, 422):
            raise RuntimeError(
                f"VLM server tại {url} trả về lỗi HTTP {exc.code} ({exc.reason}). "
                f"Vui lòng kiểm tra lại server VLM và đảm bảo service đang lắng nghe đúng cổng."
            ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Không thể kết nối đến VLM endpoint {url}: {exc}. "
            f"Vui lòng kiểm tra lại đường truyền mạng hoặc LM Studio local server."
        ) from exc

    args.output.write_text("", encoding="utf-8")
    if api_type in ("predict", "composite"):
        raw_path.write_text("", encoding="utf-8")
    count = 0
    all_results = []
    for track in tracks:
        if track["track_id"] not in selected_ids or (args.track_id and track["track_id"] != args.track_id):
            continue
        envelope, paths = prepare_track(args.root, track, frames, args.run_id)
        result, raw_record = _analyze_track_with_raw(
            envelope, paths, url=url, api_type=api_type, model=model, api_key=api_key
        )
        if is_non_person_observation(result):
            print(f"Skipping false-positive track {track['track_id']} (VLM detected no person)")
            continue
        all_results.append(result)
        with args.output.open("a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_file.flush()
        if api_type in ("predict", "composite"):
            with raw_path.open("a", encoding="utf-8") as raw_file:
                raw_file.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
                raw_file.flush()
        # Incrementally persist valid schema JSON array so interruption does not leave an empty file
        temp_json = json_path.with_suffix(".tmp")
        temp_json.write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp_json.replace(json_path)
        count += 1
        print(f"Processed {track['track_id']}")

    if api_type in ("predict", "composite"):
        print(f"Wrote observations to {raw_path}")
    print(f"Wrote {count} tracks to {args.output}")
    print(f"Wrote formatted schema JSON to {json_path}")


if __name__ == "__main__":
    main()
