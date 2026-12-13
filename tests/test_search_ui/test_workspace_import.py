
import pytest

from src.services.search.workspace_import import (
    InvalidUpload,
    UploadTooLarge,
    prepare_uploaded_asset,
    stream_upload,
)


async def _chunks(*items):
    for item in items:
        yield item


@pytest.mark.asyncio
async def test_stream_upload_enforces_limit_and_cleans_partial_upload(synthetic_data_root):
    with pytest.raises(UploadTooLarge):
        await stream_upload(_chunks(b"1234", b"5678"), "clip.mp4", synthetic_data_root, max_bytes=6)
    assert not list((synthetic_data_root / "index" / "search_ui" / "workspace" / ".tmp").glob("*"))

    async def interrupted():
        yield b"partial"
        raise RuntimeError("connection interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        await stream_upload(interrupted(), "clip.mp4", synthetic_data_root, max_bytes=64)
    assert not list((synthetic_data_root / "index" / "search_ui" / "workspace" / ".tmp").glob("*"))


@pytest.mark.asyncio
async def test_upload_filename_is_metadata_and_extension_is_checked(synthetic_data_root):
    with pytest.raises(InvalidUpload):
        await stream_upload(_chunks(b"x"), "../../secret.txt", synthetic_data_root, max_bytes=64)
    staged = await stream_upload(_chunks(b"fake-source"), r"C:\\private\\camera.MOV", synthetic_data_root, max_bytes=64)
    assert staged.is_file()
    assert "private" not in staged.name


def test_prepared_import_is_pending_and_uses_unique_paths(synthetic_data_root):
    first = synthetic_data_root / "first.part"
    second = synthetic_data_root / "second.part"
    first.write_bytes(b"first-original")
    second.write_bytes(b"second-original")
    calls = []

    def probe(path):
        if path.name.startswith("prepared-"):
            return {"width": 1280, "height": 720, "duration_ms": 2500}
        return {"width": 640, "height": 480, "duration_ms": 2200}

    def prepare(source, output):
        calls.append(source.read_bytes())
        output.write_bytes(b"prepared-mp4")

    asset_a = prepare_uploaded_asset(first, "clip.mp4", synthetic_data_root, probe=probe, prepare=prepare)
    asset_b = prepare_uploaded_asset(second, "clip.mp4", synthetic_data_root, probe=probe, prepare=prepare)

    assert asset_a.asset_id != asset_b.asset_id
    assert asset_a.original_path != asset_b.original_path
    assert asset_a.processing_status == "pending"
    assert asset_a.source_camera_id is None and asset_a.source_video_id is None
    assert asset_a.width == 1280 and asset_a.duration_ms == 2500
    assert (synthetic_data_root / asset_a.original_path).read_bytes() == b"first-original"
    assert (synthetic_data_root / asset_a.playback_path).read_bytes() == b"prepared-mp4"
    assert calls == [b"first-original", b"second-original"]


def test_bad_or_zero_duration_source_leaves_no_published_assets(synthetic_data_root):
    source = synthetic_data_root / "bad.part"
    source.write_bytes(b"not-video")

    with pytest.raises(InvalidUpload):
        prepare_uploaded_asset(source, "bad.mkv", synthetic_data_root, probe=lambda path: (_ for _ in ()).throw(InvalidUpload("probe failed")))
    assert list((synthetic_data_root / "index" / "search_ui" / "workspace" / "originals").glob("*")) == []

    source = synthetic_data_root / "zero.part"
    source.write_bytes(b"zero-video")
    with pytest.raises(InvalidUpload):
        prepare_uploaded_asset(source, "zero.avi", synthetic_data_root, probe=lambda path: {"width": 10, "height": 10, "duration_ms": 0})
    assert list((synthetic_data_root / "index" / "search_ui" / "workspace" / "playback").glob("*")) == []
