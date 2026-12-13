"""Explicitly install the pinned Apache-2.0 OpenLPR YOLOX plate detector."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

from src.data.plate import PLATE_MODEL, PLATE_MODEL_URL, check_plate_model

MAX_MODEL_BYTES = 32 * 1024 * 1024


def download_model(destination: Path = PLATE_MODEL) -> Path:
    destination = Path(destination)
    if destination.is_file():
        return check_plate_model(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".download", delete=False) as target:
            temporary = Path(target.name)
            total = 0
            with urllib.request.urlopen(PLATE_MODEL_URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_MODEL_BYTES:
                        raise ValueError("Plate model exceeds the download size limit")
                    target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        check_plate_model(temporary)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    print(f"Verified plate model installed at {download_model()}")
