"""Class-specific VLM prompts and conservative vehicle observation normalization."""

from typing import get_args

from src.models.search import Color
from src.models.vehicle import BOOLEAN_FIELDS, CHOICES, CLASS_FIELDS, CLASS_LABELS, COMMON_FIELDS, VehicleValue


def vehicle_prompt(object_class: str, *, single_image: bool = False) -> str:
    fields = {**COMMON_FIELDS, **CLASS_FIELDS[object_class]}
    rules = "\n".join(f'- "{name}": {meaning}.' for name, meaning in fields.items())
    if single_image:
        return (
            f"Analyze only the tracked {object_class} in this one crop. Ignore nearby objects. "
            "Use null for unclear/unreadable fields. Do not guess plate characters, logos/brand, speed or hidden items. "
            "For flags use true/false only when clearly visible. If the target is absent, object_visible=false and other fields=null. "
            "Return a compact single-line JSON object with key attributes mapping exactly these fields to their values; no reasoning or markdown:\n"
            + rules
        )
    return (
        f"Analyze ONLY the same tracked {object_class} in these labeled vehicle crops. "
        "The detector class is fixed; do not relabel it. Ignore nearby people/vehicles. "
        "Do not infer speed, identity, make/model, hidden items, unreadable plate characters or a license plate for bicycles. "
        "Use true/false only when the relevant area is visible; otherwise use null. "
        "For every non-null assertion cite only sample IDs that clearly support it. "
        "If the target is absent, set object_visible=false and all other values=null. "
        "Return compact single-line JSON with exactly two keys: attributes and evidence_ids. Both map the field names below. Do not indent, add blank lines or reason.\n"
        + rules
        + "\nattributes maps each field to its boolean/string/color-array/null value. evidence_ids maps each field to its supporting sample-ID array. "
        "For null values the corresponding array must be []. No markdown or explanations."
    )


def unknown_vehicle(object_class: str) -> dict:
    return {name: {"value": None, "evidence_ids": []} for name in {**COMMON_FIELDS, **CLASS_FIELDS[object_class]}}


def vehicle_response_format(object_class: str, sample_ids: list[str]) -> dict:
    """Constrain OpenAI-compatible output to this class and supplied evidence IDs."""
    properties, references = {}, {}
    for name in {**COMMON_FIELDS, **CLASS_FIELDS[object_class]}:
        if name in BOOLEAN_FIELDS:
            value = {"type": ["boolean", "null"]}
        elif name in CHOICES:
            value = {"type": ["string", "null"], "enum": [*sorted(CHOICES[name]), None]}
        elif name == "color":
            value = {"type": ["array", "null"], "items": {"type": "string", "enum": list(get_args(Color))}}
        else:
            value = {"type": ["string", "null"]}
        properties[name] = value
        references[name] = {"type": "array", "items": {"type": "string", "enum": sample_ids}}
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "attributes": {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": list(properties),
            },
            "evidence_ids": {
                "type": "object",
                "additionalProperties": False,
                "properties": references,
                "required": list(references),
            },
        },
        "required": ["attributes", "evidence_ids"],
    }
    return {
        "type": "json_schema",
        "json_schema": {"name": f"{object_class}_observations", "strict": True, "schema": schema},
    }


def normalize_vehicle(raw: dict, object_class: str, sample_ids: list[str]) -> dict:
    """Keep detector class authoritative and reject fabricated/foreign evidence references."""
    expected = {**COMMON_FIELDS, **CLASS_FIELDS[object_class]}
    attributes = raw.get("attributes")
    if attributes is None and set(raw) == set(expected):
        attributes = raw
    if not isinstance(attributes, dict) or set(attributes) != set(expected):
        raise ValueError("Vehicle VLM fields do not match the detector class")
    if "evidence_ids" in raw:
        references = raw["evidence_ids"]
        if not isinstance(references, dict) or set(references) != set(expected):
            raise ValueError("Vehicle VLM evidence fields do not match the detector class")
        attributes = {name: {"value": value, "evidence_ids": references[name]} for name, value in attributes.items()}
    elif len(sample_ids) == 1:
        # Each scalar assertion came from exactly one input image, so its support
        # can be assigned to that image without guessing across a contact sheet.
        attributes = {
            name: value
            if isinstance(value, dict)
            else {
                "value": value,
                "evidence_ids": [] if value is None else sample_ids,
            }
            for name, value in attributes.items()
        }
    output = {}
    for name, raw_value in attributes.items():
        raw_value = dict(raw_value)
        value = raw_value.get("value")
        if isinstance(value, str) and value.strip().lower() in {
            "unknown",
            "unclear",
            "not visible",
            "n/a",
            "none",
            "null",
            "not applicable",
        }:
            raw_value = {"value": None, "evidence_ids": []}
        elif (
            name in BOOLEAN_FIELDS
            and isinstance(value, str)
            and value.strip().lower() in {"yes", "no", "true", "false"}
        ):
            raw_value["value"] = value.strip().lower() in {"yes", "true"}
        elif name == "color" and value is not None:
            aliases = {"grey": "gray", "silver": "gray", "gold": "yellow", "navy": "blue"}
            values = [value] if isinstance(value, str) else value
            if isinstance(values, list):
                normalized_colors = []
                for color in values:
                    color = str(color).lower().strip().replace(" ", "_")
                    for prefix in ("dark_", "light_"):
                        color = color.removeprefix(prefix)
                    color = aliases.get(color, color)
                    if color not in normalized_colors:
                        normalized_colors.append(color)
                raw_value["value"] = normalized_colors
        observation = VehicleValue.model_validate(raw_value)
        if not set(observation.evidence_ids).issubset(sample_ids):
            raise ValueError("Vehicle VLM referenced an unknown sample")
        value = observation.value
        if value is not None:
            if name in BOOLEAN_FIELDS and not isinstance(value, bool):
                raise ValueError(f"Expected boolean: {name}")
            if name in CHOICES and (not isinstance(value, str) or value not in CHOICES[name]):
                raise ValueError(f"Unexpected subtype: {name}")
            if name == "color" and (not isinstance(value, list) or not set(value).issubset(get_args(Color))):
                raise ValueError("Expected supported vehicle body colors")
            if name not in BOOLEAN_FIELDS and name not in CHOICES and name != "color" and not isinstance(value, str):
                raise ValueError(f"Expected legible text: {name}")
        output[name] = observation.model_dump()
    if output["object_visible"]["value"] is False and any(
        item["value"] is not None for name, item in output.items() if name != "object_visible"
    ):
        raise ValueError("An absent vehicle cannot have asserted properties")
    colors = output["color"]["value"]
    color_vi = {
        "black": "đen",
        "white": "trắng",
        "blue": "xanh dương",
        "green": "xanh lá",
        "gray": "xám",
        "red": "đỏ",
        "yellow": "vàng",
        "orange": "cam",
        "brown": "nâu",
        "beige": "be",
        "purple": "tím",
        "pink": "hồng",
    }
    description = CLASS_LABELS[object_class]
    if colors:
        description += " màu " + ", ".join(color_vi[color] for color in colors)
    plate = output.get("plate_text", {}).get("value")
    if plate:
        description += f", biển số {plate}"
    return {"vehicle_attributes": output, "description": description + "."}


def aggregate_vehicle(observations: list[dict], object_class: str) -> dict:
    """Keep agreeing visible observations; conflicting values stay unknown."""
    merged = unknown_vehicle(object_class)
    for field in merged:
        known = [
            item["vehicle_attributes"][field]
            for item in observations
            if item["vehicle_attributes"][field]["value"] is not None
        ]
        if not known:
            continue
        first = known[0]["value"]
        if any(item["value"] != first for item in known[1:]):
            continue
        merged[field] = {
            "value": first,
            "evidence_ids": list(dict.fromkeys(sid for item in known for sid in item["evidence_ids"])),
        }
    samples = list(dict.fromkeys(sid for item in merged.values() for sid in item["evidence_ids"]))
    if merged["object_visible"]["value"] is False and any(
        item["value"] is not None for name, item in merged.items() if name != "object_visible"
    ):
        merged["object_visible"] = {"value": None, "evidence_ids": []}
    return normalize_vehicle({"attributes": merged}, object_class, samples)
