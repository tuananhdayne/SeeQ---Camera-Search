"""Explicitly fetch and verify the pinned SCRFD detector model."""

from __future__ import annotations

import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from src.data.privacy import DEFAULT_MODEL, MODEL_SHA256, MODEL_URL

MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_MODEL_BYTES = 64 * 1024 * 1024


def download_model(destination: Path = DEFAULT_MODEL) -> Path:
    """Download on explicit operator request and publish only the pinned model."""
    destination = Path(destination)
    if destination.is_file():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("Existing SCRFD model checksum does not match the pinned model")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        archive = Path(temporary) / "buffalo_m.zip"
        total = 0
        with urllib.request.urlopen(MODEL_URL, timeout=30) as response, archive.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError("SCRFD package exceeds the configured download size limit")
                target.write(chunk)
        with zipfile.ZipFile(archive) as package:
            members = [item for item in package.infolist() if Path(item.filename).name == "det_2.5g.onnx"]
            if len(members) != 1 or members[0].file_size > MAX_MODEL_BYTES:
                raise ValueError("Expected one SCRFD detector within the model size limit")
            model = Path(temporary) / "detector.onnx"
            with package.open(members[0]) as source, model.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("SCRFD model checksum does not match the pinned model")
        model.replace(destination)
    return destination


def main() -> None:
    print(f"Verified SCRFD model installed at {download_model()}")


if __name__ == "__main__":
    main()
