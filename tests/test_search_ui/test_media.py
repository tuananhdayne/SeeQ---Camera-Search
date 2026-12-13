
import pytest

from src.main import app
from src.models.search import RecordKey
from src.services.search.media import UnavailableMedia, UnknownMediaReference, resolve_sample_media, resolve_video_media


def test_legacy_video_fallback_requires_privacy_artifact(tmp_path, monkeypatch):
    """Legacy media discovery must pass through the privacy path gate."""
    from src.api import search_routes
    from src.data import privacy_paths

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    blurred = tmp_path / "privacy" / "blurred" / "videos" / "ready.mp4"
    blurred.parent.mkdir(parents=True)
    blurred.write_bytes(b"blurred")
    monkeypatch.setattr(privacy_paths, "ready_video", lambda candidate, _root: blurred)

    assert search_routes._privacy_video_path(source, tmp_path) == blurred


@pytest.fixture
def media_state(search_api_dataset):
    snapshot, data_root = search_api_dataset
    old_snapshot = getattr(app.state, "search_snapshot", None)
    old_root = getattr(app.state, "search_data_root", None)
    old_snapshot_root = getattr(app.state, "search_snapshot_root", None)
    old_injected = getattr(app.state, "search_snapshot_injected", None)
    app.state.search_snapshot = snapshot
    app.state.search_data_root = data_root
    app.state.search_snapshot_root = data_root
    app.state.search_snapshot_injected = True
    yield snapshot, data_root
    app.state.search_snapshot = old_snapshot
    if old_snapshot_root is None:
        del app.state.search_snapshot_root
    else:
        app.state.search_snapshot_root = old_snapshot_root
    if old_injected is None:
        del app.state.search_snapshot_injected
    else:
        app.state.search_snapshot_injected = old_injected
    if old_root is None:
        del app.state.search_data_root
    else:
        app.state.search_data_root = old_root


def test_sample_lookup_uses_all_record_key_parts(media_state):
    snapshot, data_root = media_state
    keys = [
        RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t1"),
        RecordKey(camera_id="c1", video_id="v2", run_id="r1", track_id="t1"),
        RecordKey(camera_id="c2", video_id="v1", run_id="r1", track_id="t1"),
        RecordKey(camera_id="c1", video_id="v1", run_id="r2", track_id="t1"),
        RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t2"),
    ]
    paths = [resolve_sample_media(key, "s1", snapshot, data_root) for key in keys]
    assert len(set(paths)) == len(keys)
    assert [path.read_bytes() for path in paths] == [
        f"{key.camera_id}_{key.video_id}_{key.run_id}_{key.track_id}-s1-fixture-bytes".encode() for key in keys
    ]
    with pytest.raises(UnknownMediaReference):
        resolve_sample_media(RecordKey(camera_id="c2", video_id="v1", run_id="r1", track_id="t1"), "unknown", snapshot, data_root)


def test_path_escape_and_missing_media_are_unavailable(media_state):
    snapshot, data_root = media_state
    (data_root / "inside.mp4").write_bytes(b"inside")
    original = snapshot.videos["c1", "v1"]
    for unsafe in ("../inside.mp4", "synthetic/../inside.mp4", str(data_root / "inside.mp4"), "bad\x00path"):
        snapshot.videos["c1", "v1"] = original.model_copy(update={"video_path": unsafe})
        with pytest.raises(UnavailableMedia):
            resolve_video_media("c1", "v1", snapshot, data_root)
    snapshot.videos["c1", "v1"] = original.model_copy(update={"video_path": "videos/missing.mp4"})
    with pytest.raises(UnavailableMedia):
        resolve_video_media("c1", "v1", snapshot, data_root)


@pytest.mark.asyncio
async def test_video_get_head_and_byte_ranges(client, media_state, privacy_media_passthrough):
    _, data_root = media_state
    payload = (data_root / "synthetic" / "video-bytes.mp4").read_bytes()
    url = "/api/v1/search/cameras/c1/videos/v1/media"
    head = await client.head(url)
    assert head.status_code == 200
    assert int(head.headers["content-length"]) == len(payload)
    full = await client.get(url)
    assert full.content == payload
    for header, start, end in [("bytes=0-7", 0, 7), ("bytes=10-19", 10, 19), ("bytes=-5", len(payload) - 5, len(payload) - 1)]:
        ranged = await client.get(url, headers={"Range": header})
        assert ranged.status_code == 206
        assert ranged.content == payload[start : end + 1]
        assert ranged.headers["content-range"] == f"bytes {start}-{end}/{len(payload)}"
    impossible = await client.get(url, headers={"Range": f"bytes={len(payload)}-"})
    assert impossible.status_code == 416
    assert impossible.headers["content-range"] == f"bytes */{len(payload)}"


@pytest.mark.asyncio
async def test_sample_endpoint_has_full_key_path_and_missing_is_409(client, media_state, privacy_media_passthrough):
    snapshot, _ = media_state
    key = RecordKey(camera_id="c1", video_id="v1", run_id="r1", track_id="t2")
    url = "/api/v1/search/cameras/c1/videos/v1/runs/r1/tracks/t2/samples/s1/media"
    response = await client.get(url)
    assert response.status_code == 200
    assert response.content == b"c1_v1_r1_t2-s1-fixture-bytes"
    unknown = await client.get("/api/v1/search/cameras/c2/videos/v1/runs/r1/tracks/t1/samples/unknown/media")
    assert unknown.status_code == 404
    record = snapshot.records[key]
    snapshot.records[key] = record.model_copy(update={"evidence": [record.evidence[0].model_copy(update={"image_path": "missing.png"})]})
    missing = await client.get(url)
    assert missing.status_code == 409
