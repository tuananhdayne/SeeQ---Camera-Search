"""Safe JSON cache for description embeddings used by semantic search."""

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from src.models.search import Diagnostic, RecordKey, SearchRecord
from src.services.search.contracts import validate_record
from src.services.search.json_repository import DatasetSnapshot


@dataclass(frozen=True)
class EmbeddingConfig:
    model_id: str
    revision: str
    dimension: int
    pooling: str
    normalize: bool
    prefix_policy: str
    max_length: int

    def __post_init__(self) -> None:
        for field in ("model_id", "revision", "pooling", "prefix_policy"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonblank string")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a boolean")

    def as_document(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dimension": self.dimension,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "prefix_policy": self.prefix_policy,
            "max_length": self.max_length,
        }


class Encoder(Protocol):
    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...

    def encode_query(self, text: str) -> list[float]: ...


@dataclass
class EmbeddingCache:
    config: EmbeddingConfig
    vectors: dict[RecordKey, list[float]]
    text_hashes: dict[RecordKey, str]


@dataclass(frozen=True)
class CacheReport:
    encoded: int
    reused: int
    removed: int
    diagnostics: list[Diagnostic]


_CACHE_FILENAME = "cache.json"
_CACHE_SCHEMA_VERSION = "1.0"


def _fingerprint(config: EmbeddingConfig) -> str:
    canonical = json.dumps(config.as_document(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _key_order(key: RecordKey) -> tuple[str, str, str, str]:
    return key.camera_id, key.video_id, key.run_id, key.track_id


def _key_document(key: RecordKey) -> dict[str, str]:
    return {
        "camera_id": key.camera_id,
        "video_id": key.video_id,
        "run_id": key.run_id,
        "track_id": key.track_id,
    }


def _entry_fingerprint(key: RecordKey, text_hash: str, config: EmbeddingConfig) -> str:
    identity = {
        "key": _key_document(key),
        "text_hash": text_hash,
        "config_fingerprint": _fingerprint(config),
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _diagnostic(code: str, message: str, key: RecordKey | None = None, field: str | None = None) -> Diagnostic:
    return Diagnostic(code=code, message=message, record_key=key, field=field)


def _empty_cache(config: EmbeddingConfig) -> EmbeddingCache:
    return EmbeddingCache(config=config, vectors={}, text_hashes={})


def _validated_vector(raw: object, dimension: int, *, where: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != dimension:
        raise ValueError(f"cache vector {where} has the wrong dimension")
    vector: list[float] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"cache vector {where} contains a nonnumeric value")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"cache vector {where} contains a nonfinite value")
        vector.append(converted)
    if not any(value != 0.0 for value in vector):
        raise ValueError(f"cache vector {where} is zero")
    return vector


def _config_from_document(raw: object) -> EmbeddingConfig:
    expected = {
        "model_id", "revision", "dimension", "pooling", "normalize", "prefix_policy", "max_length"
    }
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError("cache config is malformed")
    try:
        return EmbeddingConfig(**raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("cache config is malformed") from exc


def load_cache(cache_dir: Path, config: EmbeddingConfig) -> EmbeddingCache:
    """Load and validate a cache generation; a different config yields an empty cache."""
    cache_path = Path(cache_dir) / _CACHE_FILENAME
    try:
        payload = cache_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _empty_cache(config)
    except (OSError, UnicodeError) as exc:
        raise ValueError("embedding cache could not be read") from exc

    try:
        document = json.loads(payload)
        expected_fields = {"schema_version", "config", "config_fingerprint", "entries"}
        if not isinstance(document, dict) or set(document) != expected_fields:
            raise ValueError("cache document has an invalid shape")
        if document["schema_version"] != _CACHE_SCHEMA_VERSION:
            raise ValueError("cache schema version is unsupported")
        stored_config = _config_from_document(document["config"])
        if document["config_fingerprint"] != _fingerprint(stored_config):
            raise ValueError("cache config fingerprint is invalid")
        entries = document["entries"]
        if not isinstance(entries, list):
            raise ValueError("cache entries are malformed")

        stored_vectors: dict[RecordKey, list[float]] = {}
        stored_hashes: dict[RecordKey, str] = {}
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"key", "text_hash", "vector", "cache_key"}:
                raise ValueError("cache entry is malformed")
            try:
                key = RecordKey.model_validate(entry["key"])
            except (ValidationError, TypeError, ValueError) as exc:
                raise ValueError("cache entry key is malformed") from exc
            text_hash = entry["text_hash"]
            if (
                not isinstance(text_hash, str)
                or len(text_hash) != 64
                or any(char not in "0123456789abcdef" for char in text_hash)
            ):
                raise ValueError("cache entry text hash is malformed")
            if entry["cache_key"] != _entry_fingerprint(key, text_hash, stored_config):
                raise ValueError("cache entry fingerprint is invalid")
            if key in stored_vectors:
                raise ValueError("cache contains duplicate record keys")
            stored_vectors[key] = _validated_vector(
                entry["vector"], stored_config.dimension, where="in cache"
            )
            stored_hashes[key] = text_hash
    except (json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"embedding cache is corrupt: {exc}") from exc

    if _fingerprint(stored_config) != _fingerprint(config):
        return _empty_cache(config)
    return EmbeddingCache(config=config, vectors=stored_vectors, text_hashes=stored_hashes)


def _snapshot_key_matches(key: RecordKey, record: SearchRecord) -> bool:
    return (key.camera_id, key.video_id, key.run_id, key.track_id) == (
        record.camera_id, record.video_id, record.run_id, record.track_id
    )


def _eligible_descriptions(
    snapshot: DatasetSnapshot, data_root: Path
) -> tuple[dict[RecordKey, tuple[str, str]], list[Diagnostic]]:
    eligible: dict[RecordKey, tuple[str, str]] = {}
    diagnostics: list[Diagnostic] = []
    for key, record in snapshot.records.items():
        if not _snapshot_key_matches(key, record):
            diagnostics.append(_diagnostic("record_key_mismatch", "Snapshot record key does not match its record.", key))
            continue
        if record.description is None:
            continue
        metadata = snapshot.videos.get((record.camera_id, record.video_id))
        if metadata is None:
            diagnostics.append(_diagnostic("video_metadata_missing", "Record video metadata is unavailable.", key))
            continue
        validation = validate_record(record.model_dump(mode="json"), metadata, data_root)
        diagnostics.extend(validation.diagnostics)
        if validation.record is None or not validation.semantic_eligible:
            continue
        # Validate the precise references again here so cache eligibility always depends on present evidence media.
        evidence_by_id = {sample.sample_id: sample for sample in validation.record.evidence}
        description = validation.record.description
        if description is None or any(sample_id not in evidence_by_id for sample_id in description.evidence_ids):
            diagnostics.append(_diagnostic("description_evidence_invalid", "Description evidence is unavailable.", key))
            continue
        eligible[key] = (description.text, hashlib.sha256(description.text.encode("utf-8")).hexdigest())
    return eligible, diagnostics


def _cache_document(cache: EmbeddingCache) -> dict[str, object]:
    entries = []
    for key in sorted(cache.vectors, key=_key_order):
        entries.append(
            {
                "key": _key_document(key),
                "text_hash": cache.text_hashes[key],
                "cache_key": _entry_fingerprint(key, cache.text_hashes[key], cache.config),
                "vector": cache.vectors[key],
            }
        )
    return {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "config": cache.config.as_document(),
        "config_fingerprint": _fingerprint(cache.config),
        "entries": entries,
    }


def _publish_cache(cache: EmbeddingCache, cache_dir: Path) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / _CACHE_FILENAME
    payload = json.dumps(_cache_document(cache), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=".cache-",
            suffix=".tmp",
            dir=cache_dir,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(payload)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def update_cache(
    snapshot: DatasetSnapshot,
    encoder: Encoder,
    config: EmbeddingConfig,
    cache_dir: Path,
    *,
    data_root: Path | None = None,
) -> CacheReport:
    """Encode currently verified descriptions and atomically publish their embeddings.

    A missing source root fails closed without reading reuse candidates or changing the
    last good generation. Validation errors are returned as record diagnostics; encoder,
    vector, and publication failures raise and leave the previous generation intact.
    """
    if data_root is None:
        return CacheReport(
            encoded=0,
            reused=0,
            removed=0,
            diagnostics=[_diagnostic("data_root_required", "A source data root is required to verify description evidence.")],
        )

    root = Path(data_root)
    try:
        if not root.is_dir():
            return CacheReport(
                encoded=0,
                reused=0,
                removed=0,
                diagnostics=[_diagnostic("data_root_unavailable", "Source data root is unavailable.")],
            )
    except (OSError, RuntimeError, ValueError):
        return CacheReport(
            encoded=0,
            reused=0,
            removed=0,
            diagnostics=[_diagnostic("data_root_unavailable", "Source data root is unavailable.")],
        )

    previous = load_cache(cache_dir, config)
    desired, diagnostics = _eligible_descriptions(snapshot, root)
    vectors: dict[RecordKey, list[float]] = {}
    text_hashes: dict[RecordKey, str] = {}
    pending_keys: list[RecordKey] = []
    pending_texts: list[str] = []
    reused = 0
    for key in sorted(desired, key=_key_order):
        text, text_hash = desired[key]
        cached = previous.vectors.get(key)
        if cached is not None and previous.text_hashes.get(key) == text_hash:
            vectors[key] = list(cached)
            text_hashes[key] = text_hash
            reused += 1
        else:
            pending_keys.append(key)
            pending_texts.append(text)
            text_hashes[key] = text_hash

    if pending_texts:
        encoded = encoder.encode_documents(pending_texts)
        if not isinstance(encoded, list) or len(encoded) != len(pending_texts):
            raise ValueError("encoder returned an invalid vector batch")
        for key, raw_vector in zip(pending_keys, encoded, strict=True):
            vectors[key] = _validated_vector(raw_vector, config.dimension, where="from encoder")

    removed = sum(1 for key, old_hash in previous.text_hashes.items() if key not in vectors or text_hashes.get(key) != old_hash)
    _publish_cache(EmbeddingCache(config=config, vectors=vectors, text_hashes=text_hashes), Path(cache_dir))
    return CacheReport(encoded=len(pending_keys), reused=reused, removed=removed, diagnostics=diagnostics)
