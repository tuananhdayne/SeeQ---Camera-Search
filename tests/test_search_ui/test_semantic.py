import hashlib
from pathlib import Path

import pytest

from src.models.search import Condition, Description, SearchRecord, StructuredQuery, TimeRange
from src.services.search.embedding_cache import EmbeddingCache, EmbeddingConfig
from src.services.search.semantic import rank_candidates
from src.services.search.service import search_records
from src.services.search.structured import filter_records


class FakeEncoder:
    def __init__(self):
        self.query_calls = 0
        self.config = _config()

    def encode_query(self, text):
        self.query_calls += 1
        return [1.0, 0.0]

    def encode_documents(self, texts):
        raise AssertionError("search must not encode documents")


def _config():
    return EmbeddingConfig("test/model", "rev", 2, "mean", True, "none", 128)


def test_ranks_only_hard_filtered_candidates_and_keeps_missing_cache_unranked(search_api_dataset):
    snapshot, data_root = search_api_dataset
    query = StructuredQuery(
        camera_ids=["c1"], video_ids=["v1"], time_range=TimeRange(start_ms=0, end_ms=4000),
        conditions=[Condition(field="upper_clothing", present=True, colors_any=["white"], colors_all=None)],
        logic="and", semantic_query="person in white clothing",
    )
    matches = filter_records(snapshot, query)
    config = _config()
    target = matches[0]
    key = next(k for k, record in snapshot.records.items() if record == target.record)
    text = target.record.description.text
    vectors = {key: [0.1, 0.9949874371]}
    hashes = {key: hashlib.sha256(text.encode()).hexdigest()}
    # Adversarial entries from other cameras, videos, inactive runs, and a red-shirt
    # track all match the query vector better, but hard filters must exclude them first.
    for excluded in (
        next(k for k in snapshot.records if k.camera_id == "c1" and k.video_id == "v1" and k.run_id == "r1" and k.track_id == "t3"),
        next(k for k in snapshot.records if k.camera_id == "c2"),
        next(k for k in snapshot.records if k.video_id == "v2"),
        next(k for k in snapshot.records if k.run_id == "r2"),
    ):
        vectors[excluded] = [1.0, 0.0]
        excluded_description = snapshot.records[excluded].description
        hashes[excluded] = hashlib.sha256((excluded_description.text if excluded_description else "excluded").encode()).hexdigest()
    cache = EmbeddingCache(config, vectors, hashes)
    encoder = FakeEncoder()

    seen_keys = []
    observed_rankings = []

    def spy(candidates, actual_query, **kwargs):
        seen_keys.extend(
            (item.record.camera_id, item.record.video_id, item.record.run_id, item.record.track_id)
            for item in candidates
        )
        ranking = rank_candidates(
            candidates, actual_query.semantic_query, encoder, cache,
            snapshot=kwargs["snapshot"], data_root=kwargs["data_root"], time_range=kwargs["time_range"],
        )
        observed_rankings.append(ranking)
        return ranking

    response = search_records(snapshot, query, limit=1, ranker=spy, data_root=data_root)
    result = observed_rankings[0]

    assert [item.record.track_id for item in result.ranked] == [target.record.track_id]
    assert result.ranked[0].semantic_score == pytest.approx(0.1)
    assert all(item.semantic_score is None for item in result.unranked)
    assert encoder.query_calls == 1
    assert seen_keys == [("c1", "v1", "r1", "t1"), ("c1", "v1", "r1", "t2")]
    assert response.total == 2 and len(response.matches) == 1

    # Move the second white-shirt track's only evidence beyond the requested
    # local interval. Its high cached vector must then stay outside ranking.
    b_key = next(k for k in snapshot.records if k.camera_id == "c1" and k.video_id == "v1" and k.run_id == "r1" and k.track_id == "t2")
    b_row = snapshot.records[b_key].model_dump(mode="python")
    b_row["end_ms"] = 6000
    b_row["evidence"][0]["time_ms"] = 5000
    snapshot.records[b_key] = SearchRecord.model_validate(b_row)
    cache.vectors[b_key] = [1.0, 0.0]
    seen_keys.clear()
    time_response = search_records(snapshot, query, limit=10, ranker=spy, data_root=data_root)
    assert seen_keys == [("c1", "v1", "r1", "t1")]
    assert time_response.total == 1


def test_null_semantic_query_never_encodes(search_api_dataset):
    snapshot, data_root = search_api_dataset
    query = StructuredQuery(camera_ids=["c1"], video_ids=["v1"], time_range=None, conditions=[], logic="and", semantic_query=None)
    encoder = FakeEncoder()
    result = rank_candidates(filter_records(snapshot, query), None, encoder, EmbeddingCache(_config(), {}, {}), snapshot=snapshot, data_root=data_root)
    assert result.status == "disabled"
    assert result.ranked == []
    assert encoder.query_calls == 0


def test_equal_cosine_scores_use_full_record_key_and_missing_validation_context_fails_closed(search_api_dataset):
    snapshot, data_root = search_api_dataset
    f_key = next(key for key in snapshot.records if key.track_id == "t3")
    row = snapshot.records[f_key].model_dump(mode="python")
    row["description"] = Description(text="Áo đỏ.", language="vi", evidence_ids=["s1"])
    snapshot.records[f_key] = SearchRecord.model_validate(row)
    query = StructuredQuery(
        camera_ids=["c1"], video_ids=["v1"], time_range=None,
        conditions=[], logic="and", semantic_query="person",
    )
    matches = filter_records(snapshot, query)
    a_key = next(key for key in snapshot.records if key.track_id == "t1" and key.camera_id == "c1" and key.video_id == "v1" and key.run_id == "r1")
    config = _config()
    cache = EmbeddingCache(
        config,
        {a_key: [1.0, 0.0], f_key: [1.0, 0.0]},
        {
            a_key: hashlib.sha256(snapshot.records[a_key].description.text.encode()).hexdigest(),
            f_key: hashlib.sha256(snapshot.records[f_key].description.text.encode()).hexdigest(),
        },
    )
    encoder = FakeEncoder()
    tied = rank_candidates(matches, query.semantic_query, encoder, cache, snapshot=snapshot, data_root=data_root)
    assert [item.record.track_id for item in tied.ranked] == ["t1", "t3"]

    closed = rank_candidates(matches, query.semantic_query, encoder, cache)
    assert closed.status == "unavailable"
    assert not closed.ranked
    assert len(closed.unranked) == len(matches)
    assert encoder.query_calls == 1

    missing_root = rank_candidates(
        matches, query.semantic_query, encoder, cache,
        snapshot=snapshot, data_root=Path(data_root) / "missing",
    )
    assert missing_root.ranked == []
    assert encoder.query_calls == 1
