
import pytest

from src.services.search.workspace_repository import (
    WorkspaceRepository,
    WorkspaceStateError,
    WorkspaceVersionConflict,
)


def test_seed_persists_and_playlist_order_survives_reload(search_api_dataset):
    snapshot, data_root = search_api_dataset
    repository = WorkspaceRepository(data_root)
    seeded = repository.load(snapshot)
    camera = next(item for item in seeded.cameras if item.camera_id == "c1")
    assert len(camera.asset_ids) == 2
    first_asset = camera.asset_ids[0]
    reversed_assets = list(reversed(camera.asset_ids))
    changed = repository.set_playlist(camera.camera_id, reversed_assets, seeded.version, snapshot)

    reloaded = WorkspaceRepository(data_root).load(snapshot)
    assert reloaded.version == changed.version
    assert next(item for item in reloaded.cameras if item.camera_id == "c1").asset_ids == reversed_assets
    assert reloaded.assets[0].asset_id != "v1"
    assert first_asset in {item.asset_id for item in reloaded.assets}


def test_empty_seed_without_search_snapshot(synthetic_data_root):
    library = WorkspaceRepository(synthetic_data_root / "empty-root").load(None)
    assert library.version == 0
    assert library.cameras == []
    assert library.assets == []


def test_mutations_enforce_version_and_playlist_references(search_api_dataset):
    snapshot, data_root = search_api_dataset
    repository = WorkspaceRepository(data_root)
    library = repository.load(snapshot)
    camera = library.cameras[0]
    with pytest.raises(WorkspaceVersionConflict):
        repository.rename_camera(camera.camera_id, "Stale", library.version + 1, snapshot)
    with pytest.raises(ValueError, match="asset"):
        repository.set_playlist(camera.camera_id, ["unknown-asset"], library.version, snapshot)
    with pytest.raises(ValueError, match="unique"):
        repository.set_playlist(camera.camera_id, [camera.asset_ids[0], camera.asset_ids[0]], library.version, snapshot)
    updated = repository.rename_camera(camera.camera_id, "Lobby", library.version, snapshot)
    assert updated.version == library.version + 1
    assert updated.cameras[0].name == "Lobby"


def test_corrupt_library_is_never_silently_reseeded_and_blocks_writes(search_api_dataset):
    snapshot, data_root = search_api_dataset
    repository = WorkspaceRepository(data_root)
    seeded = repository.load(snapshot)
    library_path = repository.library_path
    library_path.write_text("{truncated", encoding="utf-8")

    assert repository.load(snapshot) == seeded
    assert repository.load_warning is True
    with pytest.raises(WorkspaceStateError):
        repository.create_camera("New camera", seeded.version, snapshot)
    assert library_path.read_text(encoding="utf-8") == "{truncated"
    with pytest.raises(WorkspaceStateError):
        WorkspaceRepository(data_root).load(snapshot)


def test_failed_atomic_write_preserves_last_good_file(search_api_dataset, monkeypatch):
    import src.services.search.workspace_repository as module

    snapshot, data_root = search_api_dataset
    repository = WorkspaceRepository(data_root)
    library = repository.load(snapshot)
    before = repository.library_path.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(WorkspaceStateError):
        repository.create_camera("New camera", library.version, snapshot)
    assert repository.library_path.read_bytes() == before
    assert repository.load(snapshot) == library


def test_media_path_is_scoped_and_rejects_traversal(search_api_dataset):
    from src.models.workspace import WorkspaceAsset

    snapshot, data_root = search_api_dataset
    repository = WorkspaceRepository(data_root)
    library = repository.load(snapshot)
    asset = library.assets[0]
    assert repository.media_path(asset.asset_id, snapshot).is_file()

    unsafe = WorkspaceAsset.model_validate({
        **asset.model_dump(),
        "asset_id": "unsafe-asset",
        "playback_path": "index/search_ui/workspace/../../outside.mp4",
    })
    before = repository.library_path.read_bytes()
    with pytest.raises(ValueError, match="contained"):
        repository.add_asset(unsafe, snapshot)
    assert repository.library_path.read_bytes() == before


def test_cameras_and_assets_have_unique_ids_and_playlist_membership(search_api_dataset):
    from src.models.workspace import WorkspaceLibrary

    snapshot, data_root = search_api_dataset
    library = WorkspaceRepository(data_root).load(snapshot)
    payload = library.model_dump(mode="json")
    payload["cameras"].append(payload["cameras"][0])
    with pytest.raises(ValueError):
        WorkspaceLibrary.model_validate(payload)
