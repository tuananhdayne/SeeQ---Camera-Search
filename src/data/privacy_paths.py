"""Privacy artifact paths usable by API processes without loading inference libraries."""

import hashlib
from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "data/models/scrfd_2.5g.onnx"
HEAD_MODEL = Path(__file__).resolve().parents[2] / "data/models/irail-yolov8n-head.onnx"
PLATE_MODEL = Path(__file__).resolve().parents[2] / "data/models/plate_yolox_tiny_640.onnx"


def source_key(source: Path) -> str:
    source = source.resolve()
    stat = source.stat()
    return hashlib.sha256(f"{source}:{stat.st_size}:{stat.st_mtime_ns}:head-plate-v14".encode()).hexdigest()


def blurred_video_path(source: Path, data_root: Path) -> Path:
    return data_root / "privacy/blurred/videos" / f"{source_key(source)}.mp4"


def ready_video(source: Path, data_root: Path) -> Path:
    path = blurred_video_path(source, data_root)
    if not path.is_file():
        raise OSError("Privacy-blurred video is not ready")
    return path
