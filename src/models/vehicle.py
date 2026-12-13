"""Shared COCO classes and evidence-backed vehicle properties."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

ObjectClass = Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"]
CLASS_BY_ID = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_CLASSES = {key: value for key, value in CLASS_BY_ID.items() if key != 0}
CLASS_LABELS = {
    "person": "Người",
    "bicycle": "Xe đạp",
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "bus": "Xe buýt",
    "truck": "Xe tải",
}
COMMON_FIELDS = {
    "object_visible": "boolean; true only when the target vehicle is clearly visible; false if absent",
    "color": "array from black, white, gray, red, orange, yellow, green, blue, purple, pink, brown, beige, or null; exclude riders/cargo/background; map silver to gray and gold to yellow",
    "visible_text": "string copied from clearly legible text on the target vehicle, or null; never guess logos/brand",
}
CLASS_FIELDS = {
    "bicycle": {
        "bicycle_type": "one of road, mountain, city, folding, electric, other; null if unclear",
        "has_basket": "boolean; a basket physically attached to this bicycle",
        "has_rear_rack": "boolean; a rear luggage rack attached to this bicycle",
        "rider_present": "boolean; a person clearly riding this bicycle, not a nearby pedestrian",
    },
    "motorcycle": {
        "motorcycle_type": "one of scooter, underbone, sport, cruiser, electric, other; null if unclear",
        "plate_text": "string only if ALL license plate characters are clearly legible; otherwise null",
        "rider_present": "boolean; a person clearly riding this motorcycle",
        "has_top_box": "boolean; a rigid luggage box attached to the rear",
    },
    "car": {
        "body_style": "one of sedan, hatchback, suv, pickup, van, coupe, convertible, other; null if unclear",
        "plate_text": "string only if ALL license plate characters are clearly legible; otherwise null",
        "has_roof_rack": "boolean; a roof rack clearly attached to the car",
        "has_roof_cargo": "boolean; cargo clearly carried on this car's roof",
    },
    "bus": {
        "bus_type": "one of city_bus, coach, minibus, school_bus, other; null if unclear",
        "plate_text": "string only if ALL license plate characters are clearly legible; otherwise null",
        "route_text": "string copied from a clearly legible route/display on this bus; otherwise null",
        "has_roof_cargo": "boolean; cargo clearly carried on this bus's roof",
    },
    "truck": {
        "cargo_body": "one of open_bed, box, tanker, dump, flatbed, tractor, pickup, other; null if unclear",
        "plate_text": "string only if ALL license plate characters are clearly legible; otherwise null",
        "trailer_present": "boolean; a trailer clearly connected to this truck",
        "cargo_visible": "boolean; cargo clearly visible in/on the truck, not merely an enclosed box",
    },
}
CHOICES = {
    "bicycle_type": {"road", "mountain", "city", "folding", "electric", "other"},
    "motorcycle_type": {"scooter", "underbone", "sport", "cruiser", "electric", "other"},
    "body_style": {"sedan", "hatchback", "suv", "pickup", "van", "coupe", "convertible", "other"},
    "bus_type": {"city_bus", "coach", "minibus", "school_bus", "other"},
    "cargo_body": {"open_bed", "box", "tanker", "dump", "flatbed", "tractor", "pickup", "other"},
}
BOOLEAN_FIELDS = {
    "object_visible",
    "has_basket",
    "has_rear_rack",
    "rider_present",
    "has_top_box",
    "has_roof_rack",
    "has_roof_cargo",
    "trailer_present",
    "cargo_visible",
}


class VehicleValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    value: str | bool | list[str] | None
    evidence_ids: list[str]

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_unique_and_nonblank(cls, values):
        if len(values) != len(set(values)) or any(not value.strip() for value in values):
            raise ValueError("Vehicle evidence IDs must be unique and nonblank")
        return values

    @field_validator("value")
    @classmethod
    def value_is_not_blank(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("Vehicle strings must be nonblank or null")
        if isinstance(value, list) and (not value or any(not item.strip() for item in value)):
            raise ValueError("Vehicle color lists must be nonempty")
        return value

    @model_validator(mode="after")
    def requires_evidence(self):
        if self.value is not None and not self.evidence_ids:
            raise ValueError("Vehicle assertions require evidence")
        if self.value is None and self.evidence_ids:
            raise ValueError("Unknown vehicle properties cannot cite evidence")
        return self
