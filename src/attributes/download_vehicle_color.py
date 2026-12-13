"""Explicitly install Intel's pinned FP32 color model; no runtime downloads."""

import os
import tempfile
import urllib.request
from pathlib import Path

from src.attributes.vehicle_color import MODEL_BASE_URL, MODEL_FILES, MODEL_XML, check_model_file


def download_model(destination: Path = MODEL_XML) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension, (expected_size, _) in MODEL_FILES.items():
        output = destination.with_suffix(f".{extension}")
        if output.is_file():
            check_model_file(output, extension)
            continue
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".download", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                with urllib.request.urlopen(MODEL_BASE_URL + output.name, timeout=60) as response:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > expected_size:
                            raise ValueError("Vehicle color model exceeds the pinned size")
                        handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            check_model_file(temporary, extension)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    print(f"Verified vehicle color model installed at {download_model()}")
