"""Versioned atomic JSON persistence for camera workspaces."""

import json
import os
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import portalocker
from pydantic import ValidationError

from src.models.workspace import WorkspaceAsset, WorkspaceCamera, WorkspaceLibrary
from src.services.search.contracts import _path_is_contained, _safe_is_file
from src.services.search.json_repository import DatasetSnapshot

_LOCK_REGISTRY_GUARD = threading.Lock()
_LOCK_REGISTRY: dict[Path, threading.RLock] = {}


class WorkspaceVersionConflict(RuntimeError):  # noqa: N818
    pass


class WorkspaceStateError(RuntimeError):
    pass


class WorkspaceNotFound(LookupError):  # noqa: N818
    pass


class WorkspaceRepository:
    def __init__(self, data_root: Path):
        self.data_root = Path(data_root).resolve()
        self.workspace_dir = self.data_root / "index" / "search_ui" / "workspace"
        self.library_path = self.workspace_dir / "library.json"
        self.lock_path = self.workspace_dir / ".library.lock"
        with _LOCK_REGISTRY_GUARD:
            self._lock = _LOCK_REGISTRY.setdefault(self.data_root, threading.RLock())
        self._last_good: WorkspaceLibrary | None = None
        self._load_warning = False

    @property
    def load_warning(self) -> bool:
        return self._load_warning

    def _read_library(self) -> WorkspaceLibrary:
        try:
            raw = json.loads(self.library_path.read_text(encoding="utf-8"))
            return WorkspaceLibrary.model_validate(raw)
        except (OSError, UnicodeError, json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            raise WorkspaceStateError("workspace library is invalid") from exc

    def _seed(self, snapshot: DatasetSnapshot | None) -> WorkspaceLibrary:
        assets: list[WorkspaceAsset] = []
        cameras_by_id: dict[str, list[str]] = {}
        if snapshot is not None:
            for (source_camera_id, source_video_id), metadata in sorted(snapshot.videos.items()):
                asset_id = f"asset-{uuid4().hex}"
                assets.append(
                    WorkspaceAsset(
                        asset_id=asset_id,
                        title=source_video_id,
                        original_path=metadata.video_path,
                        playback_path=metadata.video_path,
                        width=metadata.width,
                        height=metadata.height,
                        duration_ms=metadata.duration_ms,
                        source_camera_id=source_camera_id,
                        source_video_id=source_video_id,
                        processing_status="indexed_mock",
                    )
                )
                cameras_by_id.setdefault(source_camera_id, []).append(asset_id)
        cameras = [
            WorkspaceCamera(camera_id=camera_id, name=camera_id, asset_ids=asset_ids)
            for camera_id, asset_ids in sorted(cameras_by_id.items())
        ]
        return WorkspaceLibrary(schema_version="1.0", version=0, cameras=cameras, assets=assets)

    def _write_atomic(self, library: WorkspaceLibrary) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=".library-",
                suffix=".tmp",
                dir=self.workspace_dir,
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(json.dumps(library.model_dump(mode="json"), ensure_ascii=False, sort_keys=True))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.library_path)
            temp_path = None
        except OSError as exc:
            raise WorkspaceStateError("workspace library could not be saved") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @contextmanager
    def _file_lock(self):
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as handle:
            portalocker.lock(handle, portalocker.LOCK_EX)
            try:
                yield
            finally:
                portalocker.unlock(handle)

    def load(self, snapshot: DatasetSnapshot | None = None) -> WorkspaceLibrary:
        with self._lock:
            if self.library_path.exists():
                try:
                    library = self._read_library()
                except WorkspaceStateError:
                    self._load_warning = True
                    if self._last_good is not None:
                        return self._last_good
                    raise
                self._last_good = library
                self._load_warning = False
                return library
            if self._last_good is not None:
                self._load_warning = True
                return self._last_good
            with self._file_lock():
                if self.library_path.exists():
                    library = self._read_library()
                else:
                    library = self._seed(snapshot)
                    self._write_atomic(library)
            self._last_good = library
            self._load_warning = False
            return library

    def _mutate(self, expected_version: int | None, transform, snapshot: DatasetSnapshot | None) -> WorkspaceLibrary:
        with self._lock:
            with self._file_lock():
                if self.library_path.exists():
                    current = self._read_library()
                elif self._last_good is not None:
                    raise WorkspaceStateError("workspace library is missing")
                else:
                    current = self._seed(snapshot)
                    self._write_atomic(current)
                self._last_good = current
                if expected_version is not None and expected_version != current.version:
                    raise WorkspaceVersionConflict("workspace version changed")
                changed = transform(current)
                updated = WorkspaceLibrary.model_validate(
                    {**changed.model_dump(mode="python"), "version": current.version + 1}
                )
                self._write_atomic(updated)
                self._last_good = updated
                self._load_warning = False
                return updated

    def create_camera(
        self,
        name: str,
        expected_version: int,
        snapshot: DatasetSnapshot | None = None,
        asset_ids: list[str] | None = None,
        recorded_start_time: str = "00:00:00",
    ) -> WorkspaceLibrary:
        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            ids = list(asset_ids or [])
            known_assets = {asset.asset_id for asset in current.assets}
            if any(asset_id not in known_assets for asset_id in ids):
                raise ValueError("playlist references an unknown asset")
            camera = WorkspaceCamera(
                camera_id=f"camera-{uuid4().hex}",
                name=name,
                asset_ids=ids,
                recorded_start_time=recorded_start_time,
            )
            return current.model_copy(update={"cameras": [*current.cameras, camera]})

        return self._mutate(expected_version, transform, snapshot)

    def delete_camera(
        self, camera_id: str, expected_version: int, snapshot: DatasetSnapshot | None = None
    ) -> WorkspaceLibrary:
        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            if not any(camera.camera_id == camera_id for camera in current.cameras):
                raise WorkspaceNotFound("camera not found")
            cameras = [camera for camera in current.cameras if camera.camera_id != camera_id]
            return current.model_copy(update={"cameras": cameras})

        return self._mutate(expected_version, transform, snapshot)

    def rename_camera(
        self,
        camera_id: str,
        name: str,
        expected_version: int,
        snapshot: DatasetSnapshot | None = None,
        recorded_start_time: str | None = None,
    ) -> WorkspaceLibrary:
        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            if not any(camera.camera_id == camera_id for camera in current.cameras):
                raise WorkspaceNotFound("camera not found")
            cameras = [
                camera.model_copy(update={
                    "name": name,
                    **({"recorded_start_time": recorded_start_time} if recorded_start_time is not None else {}),
                }) if camera.camera_id == camera_id else camera
                for camera in current.cameras
            ]
            return current.model_copy(update={"cameras": cameras})

        return self._mutate(expected_version, transform, snapshot)

    def set_playlist(
        self, camera_id: str, asset_ids: list[str], expected_version: int, snapshot: DatasetSnapshot | None = None
    ) -> WorkspaceLibrary:
        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            if not any(camera.camera_id == camera_id for camera in current.cameras):
                raise WorkspaceNotFound("camera not found")
            known_assets = {asset.asset_id for asset in current.assets}
            if len(asset_ids) != len(set(asset_ids)):
                raise ValueError("playlist asset IDs must be unique")
            if any(asset_id not in known_assets for asset_id in asset_ids):
                raise ValueError("playlist references an unknown asset")
            cameras = [
                camera.model_copy(update={
                    "asset_ids": list(asset_ids),
                    "playback_asset_id": camera.playback_asset_id if camera.playback_asset_id in asset_ids else None,
                    "playback_seconds": camera.playback_seconds if camera.playback_asset_id in asset_ids else 0.0,
                    "playback_updated_at": camera.playback_updated_at if camera.playback_asset_id in asset_ids else None,
                }) if camera.camera_id == camera_id else camera
                for camera in current.cameras
            ]
            return current.model_copy(update={"cameras": cameras})

        return self._mutate(expected_version, transform, snapshot)

    def add_asset(self, asset: WorkspaceAsset, snapshot: DatasetSnapshot | None = None) -> WorkspaceLibrary:
        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            if any(existing.asset_id == asset.asset_id for existing in current.assets):
                raise ValueError("asset ID already exists")
            for relative_path in (asset.original_path, asset.playback_path):
                contained, _ = _path_is_contained(relative_path, self.data_root)
                if not contained:
                    raise ValueError("asset media paths must be relative and contained")
            return current.model_copy(update={"assets": [*current.assets, asset]})

        return self._mutate(None, transform, snapshot)

    def patch_asset(self, asset_id: str, **changes) -> WorkspaceLibrary:
        """Update selected asset fields from the latest library version."""
        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            target = next((item for item in current.assets if item.asset_id == asset_id), None)
            if target is None:
                raise WorkspaceNotFound("asset not found")
            updated = WorkspaceAsset.model_validate({**target.model_dump(mode="python"), **changes})
            return current.model_copy(update={
                "assets": [updated if item.asset_id == asset_id else item for item in current.assets]
            })

        return self._mutate(None, transform, None)

    def delete_asset(self, asset_id: str, snapshot: DatasetSnapshot | None = None) -> WorkspaceLibrary:
        files_to_remove: list[Path] = []
        target_info: dict[str, str | None] = {}

        def transform(current: WorkspaceLibrary) -> WorkspaceLibrary:
            target = next((item for item in current.assets if item.asset_id == asset_id), None)
            if target is None:
                raise WorkspaceNotFound("asset not found")

            assigned = next((camera for camera in current.cameras if asset_id in camera.asset_ids), None)
            target_info.update({
                "camera_id": target.source_camera_id or (assigned.camera_id if assigned else None),
                "video_id": target.source_video_id or target.asset_id,
            })

            for rel in (target.original_path, target.playback_path):
                contained, full_path = _path_is_contained(rel, self.data_root)
                if contained:
                    files_to_remove.append(full_path)

            cameras = [
                cam.model_copy(update={
                    "asset_ids": [aid for aid in cam.asset_ids if aid != asset_id],
                    "playback_asset_id": None if cam.playback_asset_id == asset_id else cam.playback_asset_id,
                    "playback_seconds": 0.0 if cam.playback_asset_id == asset_id else cam.playback_seconds,
                    "playback_updated_at": None if cam.playback_asset_id == asset_id else cam.playback_updated_at,
                })
                for cam in current.cameras
            ]
            assets = [item for item in current.assets if item.asset_id != asset_id]
            return current.model_copy(update={"assets": assets, "cameras": cameras})

        updated = self._mutate(None, transform, snapshot)
        for path in files_to_remove:
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass

        # Remove derived tracking output so a deleted upload cannot reappear in
        # the next catalog/index refresh.
        tracking_dir = self.data_root / "tracking_v3" / "workspace" / asset_id
        if tracking_dir.is_dir():
            shutil.rmtree(tracking_dir, ignore_errors=True)

        video_id = target_info.get("video_id")
        camera_id = target_info.get("camera_id")
        if video_id:
            try:
                from src.services.search.auto_ingest_service import _replace_json_source

                attributes_path = self.data_root / "attributes" / "workspace_attributes.auto.json"
                if attributes_path.is_file():
                    _replace_json_source(attributes_path, [], video_id, camera_id=camera_id)

                boxes_path = self.data_root / "tracking" / "workspace_3videos" / "boxes.jsonl"
                if boxes_path.is_file():
                    _replace_json_source(boxes_path, [], video_id, camera_id=camera_id, jsonl=True)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

            cameras_dir = self.data_root / "attributes" / "cameras"
            if cameras_dir.is_dir():
                for camera_path in sorted(cameras_dir.glob("*.json")):
                    try:
                        raw = json.loads(camera_path.read_text(encoding="utf-8"))
                        rows = raw.get("tracks", []) if isinstance(raw, dict) else raw
                        if not isinstance(rows, list):
                            continue
                        filtered = [
                            row for row in rows
                            if not isinstance(row, dict)
                            or row.get("video_id") != video_id
                            or (camera_id is not None and row.get("camera_id") != camera_id)
                        ]
                        if filtered != rows:
                            if isinstance(raw, dict):
                                raw["tracks"] = filtered
                                camera_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
                            elif filtered:
                                camera_path.write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")
                            else:
                                camera_path.unlink(missing_ok=True)
                    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
                        continue

            if camera_id:
                try:
                    from src.services.qdrant_service import get_qdrant_service

                    get_qdrant_service().delete_video_tracks(camera_id, video_id)
                except Exception:
                    pass
        return updated

    def media_path(self, asset_id: str, snapshot: DatasetSnapshot | None = None) -> Path:
        library = self.load(snapshot)
        asset = next((item for item in library.assets if item.asset_id == asset_id), None)
        if asset is None:
            raise WorkspaceNotFound("asset not found")
        contained, path = _path_is_contained(asset.playback_path, self.data_root)
        if not contained or _safe_is_file(path) is not True:
            raise WorkspaceStateError("asset media is unavailable")
        return path
