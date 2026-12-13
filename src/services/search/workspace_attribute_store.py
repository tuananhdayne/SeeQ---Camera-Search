"""Atomic, serialized updates to the shared workspace attributes file."""

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import portalocker


def update_workspace_attributes(ws_file: Path, update: Callable[[list[dict]], list[dict]]) -> list[dict]:
    """Read, update, and publish attributes while holding the shared sidecar lock."""
    ws_file.parent.mkdir(parents=True, exist_ok=True)
    if ws_file.parent.is_symlink() or ws_file.is_symlink():
        raise RuntimeError("Workspace attributes path must not be a symlink")
    lock_path = ws_file.with_suffix(f"{ws_file.suffix}.lock")
    if lock_path.is_symlink():
        raise RuntimeError("Workspace attributes lock path must not be a symlink")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(lock_fd, "a", encoding="utf-8") as lock_file:
            lock_fd = None
            portalocker.lock(lock_file, portalocker.LOCK_EX)
            temporary_path = None
            try:
                existing = json.loads(ws_file.read_text(encoding="utf-8")) if ws_file.exists() else []
                if not isinstance(existing, list):
                    raise ValueError(f"Invalid workspace attributes format: {ws_file}")
                merged = update(existing)
                if not isinstance(merged, list):
                    raise ValueError("Workspace attributes update must return a list")
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=ws_file.parent, prefix=".workspace-attributes-", delete=False
                ) as handle:
                    temporary_path = Path(handle.name)
                    json.dump(merged, handle, indent=2, ensure_ascii=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, ws_file)
                temporary_path = None
                return merged
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                try:
                    portalocker.unlock(lock_file)
                except Exception:
                    pass
    finally:
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
