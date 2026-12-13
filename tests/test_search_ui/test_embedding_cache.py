import json
from dataclasses import replace

import pytest

from src.models.search import RecordKey
from src.services.search.embedding_cache import (
    EmbeddingConfig,
    load_cache,
    update_cache,
)


class FakeEncoder:
    def __init__(self, vectors=None, failure=None):
        self.vectors = vectors or [[1.0, 2.0, 3.0]]
        self.failure = failure
        self.document_calls = []
        self.query_calls = []

    def encode_documents(self, texts):
        self.document_calls.append(list(texts))
        if self.failure:
            raise self.failure
        if len(self.vectors) == 1:
            return self.vectors * len(texts)
        return self.vectors

    def encode_query(self, text):
        self.query_calls.append(text)
        return [0.0, 0.0, 1.0]


@pytest.fixture
def cache_config():
    return EmbeddingConfig(
        model_id="fake-model",
        revision="rev-a",
        dimension=3,
        pooling="mean",
        normalize=True,
        prefix_policy="document-prefix-v1",
        max_length=128,
    )


def _key(camera_id="c1", video_id="v1", run_id="r1", track_id="t1"):
    return RecordKey(camera_id=camera_id, video_id=video_id, run_id=run_id, track_id=track_id)


def _cache_file(cache_dir):
    return cache_dir / "cache.json"


def test_encodes_once_then_reuses_verified_record_without_query_encoding(
    search_api_dataset, cache_config, synthetic_data_root
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    encoder = FakeEncoder()

    first = update_cache(snapshot, encoder, cache_config, cache_dir, data_root=data_root)
    second_encoder = FakeEncoder()
    second = update_cache(snapshot, second_encoder, cache_config, cache_dir, data_root=data_root)

    key = _key()
    assert (first.encoded, first.reused) == (1, 0)
    assert (second.encoded, second.reused) == (0, 1)
    assert encoder.document_calls == [[snapshot.records[key].description.text]]
    assert second_encoder.document_calls == []
    assert encoder.query_calls == second_encoder.query_calls == []
    loaded = load_cache(cache_dir, cache_config)
    assert loaded.vectors[key] == [1.0, 2.0, 3.0]
    assert loaded.text_hashes[key]


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "other-model"),
        ("revision", "rev-b"),
        ("dimension", 4),
        ("pooling", "cls"),
        ("normalize", False),
        ("prefix_policy", "none"),
        ("max_length", 64),
    ],
)
def test_config_fingerprint_change_reencodes(
    search_api_dataset, cache_config, synthetic_data_root, field, value
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)

    changed = replace(cache_config, **{field: value})
    encoder = FakeEncoder(vectors=[[1.0] * changed.dimension])
    report = update_cache(snapshot, encoder, changed, cache_dir, data_root=data_root)

    assert report.encoded == 1
    assert report.reused == 0
    assert len(encoder.document_calls) == 1


def test_text_change_and_full_record_key_are_independent(
    search_api_dataset, cache_config, synthetic_data_root
):
    snapshot, data_root = search_api_dataset
    original = snapshot.records[_key()]
    collision_key = _key(camera_id="c2")
    snapshot.records[collision_key] = original.model_copy(update={"camera_id": "c2"})
    snapshot.semantic_eligible.add(collision_key)
    cache_dir = synthetic_data_root / "embeddings"

    first_encoder = FakeEncoder()
    first = update_cache(snapshot, first_encoder, cache_config, cache_dir, data_root=data_root)
    snapshot.records[collision_key] = original.model_copy(
        update={"camera_id": "c2", "description": original.description.model_copy(update={"text": original.description.text + " "})}
    )
    changed_encoder = FakeEncoder()
    second = update_cache(snapshot, changed_encoder, cache_config, cache_dir, data_root=data_root)

    assert first.encoded == 2
    assert second.encoded == 1
    assert second.reused == 1
    loaded = load_cache(cache_dir, cache_config)
    assert set(loaded.vectors) == {_key(), collision_key}
    assert loaded.text_hashes[_key()] != loaded.text_hashes[collision_key]


def test_revalidates_description_and_media_before_reuse_and_removes_stale_vectors(
    search_api_dataset, cache_config, synthetic_data_root
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    key = _key()
    record = snapshot.records[key]
    unsupported_description = record.description.model_copy(update={"text": "Unverified free text."})
    snapshot.records[key] = record.model_copy(update={"description": unsupported_description})

    after_description_change = FakeEncoder()
    report = update_cache(snapshot, after_description_change, cache_config, cache_dir, data_root=data_root)
    assert report.encoded == 0
    assert report.reused == 0
    assert report.removed == 1
    assert "description_review_required" in {item.code for item in report.diagnostics}
    assert load_cache(cache_dir, cache_config).vectors == {}

    snapshot.records[key] = record
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    evidence_path = data_root / record.evidence[0].image_path
    evidence_path.unlink()
    after_media_loss = update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    assert after_media_loss.reused == 0
    assert after_media_loss.removed == 1
    assert "media_missing" in {item.code for item in after_media_loss.diagnostics}


def test_revalidates_attributes_even_when_snapshot_marks_record_eligible(
    search_api_dataset, cache_config, synthetic_data_root
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    key = _key()
    record = snapshot.records[key]
    attributes = record.attributes.model_copy(
        update={"upper_clothing": record.attributes.upper_clothing.model_copy(update={"colors": ["red"]})}
    )
    snapshot.records[key] = record.model_copy(update={"attributes": attributes})
    assert key in snapshot.semantic_eligible

    encoder = FakeEncoder()
    report = update_cache(snapshot, encoder, cache_config, cache_dir, data_root=data_root)

    assert report.encoded == 0
    assert report.reused == 0
    assert report.removed == 1
    assert "description_conflict" in {item.code for item in report.diagnostics}
    assert encoder.document_calls == []
    assert load_cache(cache_dir, cache_config).vectors == {}


def test_absent_data_root_fails_closed_without_publishing_or_trusting_stale_eligibility(
    search_api_dataset, cache_config, synthetic_data_root
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    before = _cache_file(cache_dir).read_bytes()

    report = update_cache(snapshot, FakeEncoder(), cache_config, cache_dir)

    assert report.encoded == report.reused == report.removed == 0
    assert "data_root_required" in {item.code for item in report.diagnostics}
    assert _cache_file(cache_dir).read_bytes() == before


@pytest.mark.parametrize(
    "vectors",
    [
        [[1.0, 2.0]],
        [[1.0, float("nan"), 3.0]],
        [[0.0, 0.0, 0.0]],
    ],
)
def test_invalid_encoded_vectors_fail_without_replacing_last_good_cache(
    search_api_dataset, cache_config, synthetic_data_root, vectors
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    before = _cache_file(cache_dir).read_bytes()

    key = _key()
    record = snapshot.records[key]
    snapshot.records[key] = record.model_copy(
        update={"description": record.description.model_copy(update={"text": record.description.text + " "})}
    )
    with pytest.raises(ValueError, match="vector"):
        update_cache(snapshot, FakeEncoder(vectors=vectors), cache_config, cache_dir, data_root=data_root)

    assert _cache_file(cache_dir).read_bytes() == before


def test_encoder_failure_preserves_last_good_generation(
    search_api_dataset, cache_config, synthetic_data_root
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    before = _cache_file(cache_dir).read_bytes()

    key = _key()
    record = snapshot.records[key]
    snapshot.records[key] = record.model_copy(
        update={"description": record.description.model_copy(update={"text": record.description.text + " "})}
    )
    with pytest.raises(RuntimeError, match="encoder failed"):
        update_cache(snapshot, FakeEncoder(failure=RuntimeError("encoder failed")), cache_config, cache_dir, data_root=data_root)

    assert _cache_file(cache_dir).read_bytes() == before
    assert list(cache_dir.glob("*.tmp")) == []


def test_corrupt_or_partial_cache_fails_loudly_without_pickle(search_api_dataset, cache_config, synthetic_data_root):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    document = json.loads(_cache_file(cache_dir).read_text(encoding="utf-8"))
    assert document["schema_version"] == "1.0"
    assert "pickle" not in document
    _cache_file(cache_dir).write_text('{"schema_version":"1.0","entries":[', encoding="utf-8")

    with pytest.raises(ValueError, match="cache"):
        load_cache(cache_dir, cache_config)


@pytest.mark.parametrize("vector", [[1.0], [float("nan"), 1.0, 2.0], [0.0, 0.0, 0.0]])
def test_invalid_cached_vector_fails_loudly(search_api_dataset, cache_config, synthetic_data_root, vector):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    document = json.loads(_cache_file(cache_dir).read_text(encoding="utf-8"))
    document["entries"][0]["vector"] = vector
    _cache_file(cache_dir).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="cache"):
        load_cache(cache_dir, cache_config)


@pytest.mark.parametrize("tamper", ["key", "text_hash", "entry_fingerprint", "config_fingerprint"])
def test_tampered_cache_fingerprints_fail_loudly(
    search_api_dataset, cache_config, synthetic_data_root, tamper
):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    document = json.loads(_cache_file(cache_dir).read_text(encoding="utf-8"))
    if tamper == "key":
        document["entries"][0]["key"]["camera_id"] = "other-camera"
    elif tamper == "text_hash":
        document["entries"][0]["text_hash"] = "0" * 64
    elif tamper == "entry_fingerprint":
        document["entries"][0]["cache_key"] = "0" * 64
    else:
        document["config_fingerprint"] = "0" * 64
    _cache_file(cache_dir).write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="cache"):
        load_cache(cache_dir, cache_config)


def test_deleted_records_are_removed_from_cache(search_api_dataset, cache_config, synthetic_data_root):
    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    snapshot.records.pop(_key())
    snapshot.semantic_eligible.clear()

    report = update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)

    assert report.removed == 1
    assert load_cache(cache_dir, cache_config).vectors == {}


def test_atomic_replace_failure_leaves_previous_cache_untouched(
    search_api_dataset, cache_config, synthetic_data_root, monkeypatch
):
    import src.services.search.embedding_cache as module

    snapshot, data_root = search_api_dataset
    cache_dir = synthetic_data_root / "embeddings"
    update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)
    before = _cache_file(cache_dir).read_bytes()
    monkeypatch.setattr(module.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("replace failed")))

    with pytest.raises(OSError, match="replace failed"):
        update_cache(snapshot, FakeEncoder(), cache_config, cache_dir, data_root=data_root)

    assert _cache_file(cache_dir).read_bytes() == before
    assert list(cache_dir.glob("*.tmp")) == []
