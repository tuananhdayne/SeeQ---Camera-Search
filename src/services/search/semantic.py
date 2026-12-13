"""Cache-backed semantic ranking for already-filtered search candidates."""

import hashlib
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.models.search import Diagnostic, RecordKey, SearchMatch
from src.services.search.embedding_cache import EmbeddingCache
from src.services.search.json_repository import DatasetSnapshot
from src.services.search.structured import StructuredMatch


@dataclass
class RankingResult:
    ranked: list[SearchMatch]
    unranked: list[SearchMatch]
    status: str
    diagnostics: list[Diagnostic]
    ranking_summary: dict[str, Any]


def _diag(code: str, message: str, key: RecordKey | None = None) -> Diagnostic:
    return Diagnostic(code=code, record_key=key, field=None, message=message)


def _key(match: StructuredMatch) -> RecordKey:
    record = match.record
    return RecordKey(camera_id=record.camera_id, video_id=record.video_id, run_id=record.run_id, track_id=record.track_id)


def _search_match(match: StructuredMatch, score: float | None = None) -> SearchMatch:
    return SearchMatch(
        record=match.record,
        matched_conditions=match.matched_conditions,
        preview_sample_id=match.preview_sample_id,
        semantic_score=score,
        sample_media=[],
    )


def _vector(raw: object, dimension: int) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != dimension:
        raise ValueError("vector dimension mismatch")
    result = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("vector contains an invalid value")
        result.append(float(value))
    norm = math.hypot(*result)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("vector has invalid norm")
    return [value / norm for value in result]


def _cosine(left: list[float], right: list[float]) -> float:
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    score = dot
    if not math.isfinite(score):
        raise ValueError("cosine is not finite")
    return max(-1.0, min(1.0, score))


def rank_candidates(
    matches: list[StructuredMatch],
    semantic_query: str | None,
    encoder,
    cache: EmbeddingCache,
    time_range=None,
    *,
    snapshot: DatasetSnapshot | None = None,
    data_root=None,
    query_vector_cache: dict[str, list[float] | None] | None = None,
) -> RankingResult:
    """Rank cache-backed descriptions after structured filtering.

    Every source record is revalidated when a snapshot and root are supplied.
    Missing vectors or descriptions remain structured candidates with null scores.
    """
    started = time.perf_counter()
    empty_summary = {
        "filtered_count": len(matches), "ranked_count": 0,
        "unranked_count": len(matches),
        "fingerprint": hashlib.sha256(json.dumps(cache.config.as_document(), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "elapsed_ms": 0.0,
    }
    if semantic_query is None:
        return RankingResult([], [_search_match(item) for item in matches], "disabled", [], empty_summary)
    query_text = semantic_query.strip()
    if not query_text:
        return RankingResult([], [_search_match(item) for item in matches], "unavailable", [_diag("semantic_query_invalid", "Semantic query is blank.")], empty_summary)
    config = cache.config
    encoder_config = getattr(encoder, "config", None)
    if encoder is None or encoder_config != config:
        diagnostic = _diag("semantic_config_mismatch", "Semantic encoder and cache configuration do not match.")
        return RankingResult([], [_search_match(item) for item in matches], "unavailable", [diagnostic], empty_summary)

    diagnostics: list[Diagnostic] = []
    eligible: list[tuple[StructuredMatch, RecordKey, list[float]]] = []
    unranked: list[SearchMatch] = []
    if snapshot is None or data_root is None:
        return RankingResult([], [_search_match(item) for item in matches], "unavailable", [_diag("semantic_validation_context_missing", "Description evidence could not be revalidated.")], empty_summary)
    try:
        from src.services.search.contracts import validate_record

        for item in matches:
            key = _key(item)
            record = item.record
            description = record.description
            if description is None:
                unranked.append(_search_match(item))
                continue
            if time_range is not None:
                evidence = {sample.sample_id: sample for sample in record.evidence}
                if any(
                    sample_id not in evidence
                    or not time_range.start_ms <= evidence[sample_id].time_ms <= time_range.end_ms
                    for sample_id in description.evidence_ids
                ):
                    unranked.append(_search_match(item))
                    continue
            metadata = snapshot.videos.get((record.camera_id, record.video_id))
            if metadata is None:
                unranked.append(_search_match(item))
                diagnostics.append(_diag("semantic_metadata_missing", "Description source metadata is unavailable.", key))
                continue
            validation = validate_record(record.model_dump(mode="json"), metadata, data_root)
            if validation.record is None or not validation.semantic_eligible or validation.record.description is None:
                unranked.append(_search_match(item))
                diagnostics.extend(validation.diagnostics)
                continue
            description = validation.record.description
            expected_hash = hashlib.sha256(description.text.encode("utf-8")).hexdigest()
            vector = cache.vectors.get(key)
            if vector is None or cache.text_hashes.get(key) != expected_hash:
                unranked.append(_search_match(item))
                continue
            try:
                eligible.append((item, key, _vector(vector, config.dimension)))
            except ValueError:
                unranked.append(_search_match(item))
                diagnostics.append(_diag("semantic_vector_invalid", "A cached description vector is invalid.", key))
    except Exception:
        # Validation is a trust boundary; a bad candidate must not affect structured results.
        return RankingResult([], [_search_match(item) for item in matches], "unavailable", [_diag("semantic_validation_failed", "Semantic evidence validation failed.")], empty_summary)

    ranked: list[tuple[SearchMatch, RecordKey, float]] = []
    if eligible:
        try:
            if query_vector_cache is not None and query_text in query_vector_cache:
                query_vector = query_vector_cache[query_text]
                if query_vector is None:
                    raise RuntimeError("query encoding previously failed")
            else:
                try:
                    query_vector = _vector(encoder.encode_query(query_text), config.dimension)
                except Exception:
                    if query_vector_cache is not None:
                        query_vector_cache[query_text] = None
                    raise
                if query_vector_cache is not None:
                    query_vector_cache[query_text] = query_vector
            for item, key, vector in eligible:
                score = _cosine(query_vector, vector)
                ranked.append((_search_match(item, score), key, score))
        except Exception:
            diagnostic = _diag("semantic_encoder_unavailable", "Semantic encoder is unavailable; structured results are shown.")
            return RankingResult([], [_search_match(item) for item in matches], "unavailable", diagnostics + [diagnostic], empty_summary)
    ranked.sort(key=lambda row: (-row[2], row[1].camera_id, row[1].video_id, row[1].run_id, row[1].track_id))
    ranked_matches = [row[0] for row in ranked]
    status = "ready" if ranked_matches and not unranked else "partial" if ranked_matches else "unavailable"
    if not ranked_matches and matches:
        diagnostics.append(_diag("semantic_cache_miss", "No verified cached descriptions are available for these candidates."))
    summary = {
        "filtered_count": len(matches),
        "ranked_count": len(ranked_matches),
        "unranked_count": len(unranked),
        "fingerprint": hashlib.sha256(json.dumps(config.as_document(), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
    }
    return RankingResult(ranked_matches, unranked, status, diagnostics, summary)


@lru_cache(maxsize=4)
def _load_runtime_encoder(models_dir: str):
    from src.services.search.encoder import MODEL_CONFIG, LocalSentenceEncoder

    encoder = LocalSentenceEncoder(Path(models_dir), MODEL_CONFIG, local_only=True)
    return encoder


def runtime_ranker(request):
    """Return a local, prepared runtime ranker only after explicit opt-in."""
    from src.config import get_settings

    settings = get_settings()
    if not settings.search_semantic_enabled:
        return None

    query_vectors: dict[str, list[float] | None] = {}

    def ranker(candidates, query, *, snapshot=None, data_root=None, time_range=None):
        from src.services.search.embedding_cache import load_cache

        encoder = _load_runtime_encoder(str(settings.search_models_dir))
        cache = load_cache(settings.search_embedding_cache_dir, encoder.config)
        return rank_candidates(
            candidates, query.semantic_query, encoder, cache, time_range,
            snapshot=snapshot, data_root=data_root,
            query_vector_cache=query_vectors,
        )

    return ranker


def runtime_semantic_capability() -> str:
    """Report operator configuration and prepared files without loading weights."""
    import importlib.util

    from src.config import get_settings
    from src.services.search.encoder import MODEL_CONFIG, snapshot_path

    settings = get_settings()
    if not settings.search_semantic_enabled:
        return "disabled"
    if not (snapshot_path(settings.search_models_dir, MODEL_CONFIG) / "modules.json").is_file():
        return "unavailable"
    if importlib.util.find_spec("sentence_transformers") is None:
        return "unavailable"
    try:
        from src.services.search.embedding_cache import load_cache

        cache = load_cache(settings.search_embedding_cache_dir, MODEL_CONFIG)
    except (OSError, ValueError):
        return "unavailable"
    if not cache.vectors:
        return "unavailable"
    return "ready"
