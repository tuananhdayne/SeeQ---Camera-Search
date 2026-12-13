from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ViolationType(StrEnum):
    NONE = "none"
    PROMPT_INJECTION = "prompt_injection"
    SYSTEM_LEAK = "system_leak"
    ROLEPLAY_JAILBREAK = "roleplay_jailbreak"
    DELIMITER_INJECTION = "delimiter_injection"
    ADVERSARIAL_CAMOUFLAGE = "adversarial_camouflage"
    PRIVACY_VIOLATION = "privacy_violation"
    OFF_TOPIC = "off_topic"
    FACTUAL_HALLUCINATION = "factual_hallucination"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class GuardResult(BaseModel):
    passed: bool = True
    violation_type: ViolationType = ViolationType.NONE
    severity: Severity = Severity.LOW
    message: str = ""
    sanitized_query: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
