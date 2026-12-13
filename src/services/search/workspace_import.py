"""Bounded raw upload and safe playback preparation for workspace assets."""

import inspect
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import AsyncIterable
from fractions import Fraction
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.config import get_settings
from src.models.workspace import WorkspaceAsset

_ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
_PROBE_TIMEOUT_SECONDS = 30
_PREPARE_TIMEOUT_SECONDS = 600


class InvalidUpload(ValueError):  # noqa: N818
    pass


class UploadTooLarge(ValueError):  # noqa: N818
    pass


def _upload_title(filename: str) -> tuple[str, str]:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    suffix = Path(name).suffix.lower()
    if not name or name in {".", ".."} or suffix not in _ALLOWED_EXTENSIONS:
        raise InvalidUpload("unsupported video filename or extension")
    return name, suffix


async def stream_upload(
    chunks: AsyncIterable[bytes], filename: str, data_root: Path, *, max_bytes: int, progress=None
) -> Path:
    """Write request chunks to a unique staging file; remove it on every failure."""
    _upload_title(filename)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    staging = Path(data_root) / "index" / "search_ui" / "workspace" / ".tmp"
    staging.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix="upload-", suffix=".part", dir=staging)
    staged_path = Path(raw_path)
    total = 0
    opened = False
    try:
        handle = os.fdopen(fd, "wb")
        opened = True
        with handle:
            async for chunk in chunks:
                if not isinstance(chunk, bytes):
                    raise InvalidUpload("upload stream contains invalid data")
                total += len(chunk)
                if total > max_bytes:
                    raise UploadTooLarge("upload exceeds configured size limit")
                handle.write(chunk)
                if progress is not None:
                    progress(total)
            handle.flush()
            os.fsync(handle.fileno())
        if total == 0:
            raise InvalidUpload("uploaded video is empty")
        return staged_path
    except Exception:
        staged_path.unlink(missing_ok=True)
        raise
    finally:
        if not opened:
            try:
                os.close(fd)
            except OSError:
                pass


def probe_media(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if executable is None:
        raise InvalidUpload("media probe is unavailable")
    command = [
        executable,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames:format=duration",
        "-of", "json",
        str(path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=_PROBE_TIMEOUT_SECONDS, check=False)
        if completed.returncode != 0:
            raise InvalidUpload("uploaded file is not a readable video")
        payload = json.loads(completed.stdout)
        streams = payload.get("streams") or []
        if not streams:
            raise InvalidUpload("uploaded file has no readable video streams")
        stream = streams[0]

        # Parse duration safely from format or stream, avoiding ValueError on "N/A"
        raw_dur = (payload.get("format") or {}).get("duration") or stream.get("duration")
        duration = 0.0
        if raw_dur is not None and str(raw_dur).strip().lower() not in ("n/a", "none", "null"):
            try:
                duration = float(raw_dur)
            except (ValueError, TypeError):
                duration = 0.0

        try:
            fps = float(Fraction(stream.get("avg_frame_rate", "0/1"))) or None
        except (ValueError, ZeroDivisionError):
            fps = None
        frame_count = stream.get("nb_frames")
        return {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "duration_ms": int(round(duration * 1000)),
            "codec_name": stream.get("codec_name"),
            "pix_fmt": stream.get("pix_fmt"),
            "fps": fps,
            "frame_count": int(frame_count) if str(frame_count).isdigit() else None,
        }
    except InvalidUpload:
        raise
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError, IndexError) as exc:
        raise InvalidUpload("uploaded file could not be probed") from exc


def prepare_media(source: Path, output: Path, progress=None, duration_ms=None, copy_video=False) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise InvalidUpload("media preparation is unavailable")
    command = [
        executable, "-nostdin", "-v", "error", "-y", "-i", str(source),
        "-threads", str(get_settings().ffmpeg_threads),
        "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-movflags", "+faststart", "-f", "mp4", str(output),
    ]
    if copy_video:
        index = command.index("-c:v")
        command[index + 1] = "copy"
        index = command.index("-preset")
        del command[index:index + 4]  # preset and pixel format apply only to re-encoding
    if progress is not None:
        command[1:1] = ["-progress", "pipe:1", "-nostats"]
        with tempfile.TemporaryFile(dir=output.parent) as errors:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
            lines = queue.Queue()

            def read_progress():
                try:
                    for line in process.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            reader = threading.Thread(target=read_progress, daemon=True)
            reader.start()
            started = time.monotonic()
            try:
                while True:
                    if time.monotonic() - started > _PREPARE_TIMEOUT_SECONDS:
                        raise InvalidUpload("media preparation timed out")
                    try:
                        line = lines.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if line is None:
                        break
                    if line.startswith("out_time_us="):
                        value = line.strip().split("=", 1)[1]
                        if value.isdigit():
                            processed_ms = int(value) / 1000
                            progress(100 * processed_ms / duration_ms if duration_ms else None,
                                     {"encoded_ms": round(processed_ms), "duration_ms": duration_ms})
                process.wait(timeout=10)
                if process.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
                    errors.seek(0)
                    raise InvalidUpload("video preparation failed: " + errors.read(300).decode(errors="replace"))
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
                reader.join(timeout=2)
                process.stdout.close()
        return
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=_PREPARE_TIMEOUT_SECONDS, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InvalidUpload("uploaded video could not be prepared") from exc
    if completed.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        err = completed.stderr.strip() if completed.stderr else "empty output"
        raise InvalidUpload(f"uploaded video could not be prepared: {err}")


def prepare_uploaded_asset(
    staged_path: Path,
    filename: str,
    data_root: Path,
    *,
    probe=probe_media,
    prepare=prepare_media,
    asset_id: str | None = None,
    progress=None,
    keep_on_failure=False,
) -> WorkspaceAsset:
    """Probe and normalize a staged upload, then publish UUID-named media files."""
    title, suffix = _upload_title(filename)
    root = Path(data_root).resolve()
    staged_path = Path(staged_path)
    if not staged_path.is_file() or staged_path.stat().st_size == 0:
        staged_path.unlink(missing_ok=True)
        raise InvalidUpload("uploaded video is empty")
    workspace = root / "index" / "search_ui" / "workspace"
    temp_dir = workspace / ".tmp"
    originals = workspace / "originals"
    playback = workspace / "playback"
    asset_id = asset_id or f"asset-{uuid4().hex}"
    original_final = originals / f"{uuid4().hex}{suffix}"
    playback_final = playback / f"{uuid4().hex}.mp4"
    prepared_temp = temp_dir / f"prepared-{uuid4().hex}.mp4"
    published = False
    source_validated = False
    try:
        source_metadata = probe(staged_path)
        if not isinstance(source_metadata, dict):
            raise InvalidUpload("video metadata is invalid")
        source_validated = True
        temp_dir.mkdir(parents=True, exist_ok=True)
        parameters = inspect.signature(prepare).parameters
        options = {}
        if "copy_video" in parameters:
            options["copy_video"] = source_metadata.get("codec_name") == "h264" and source_metadata.get("pix_fmt") == "yuv420p"
        if progress is not None and "progress" in parameters:
            progress(None, {"width": source_metadata.get("width"), "height": source_metadata.get("height"),
                            "duration_ms": source_metadata.get("duration_ms")})
            prepare(staged_path, prepared_temp, progress=progress, duration_ms=source_metadata.get("duration_ms"), **options)
        else:
            prepare(staged_path, prepared_temp, **options)
        if not prepared_temp.is_file() or prepared_temp.stat().st_size == 0:
            raise InvalidUpload("prepared playback file is empty")
        metadata = probe(prepared_temp)
        if not isinstance(metadata, dict):
            raise InvalidUpload("prepared video metadata is invalid")
        width = metadata.get("width") or source_metadata.get("width")
        height = metadata.get("height") or source_metadata.get("height")
        duration_ms = metadata.get("duration_ms")
        if duration_ms is None or duration_ms <= 0:
            duration_ms = source_metadata.get("duration_ms")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (width, height, duration_ms)):
            raise InvalidUpload("video dimensions and duration must be positive integers")
        originals.mkdir(parents=True, exist_ok=True)
        playback.mkdir(parents=True, exist_ok=True)
        os.replace(staged_path, original_final)
        os.replace(prepared_temp, playback_final)
        published = True
        if progress is not None:
            progress(99, {"width": width, "height": height, "duration_ms": duration_ms,
                          "source_frames": metadata.get("frame_count"), "fps": metadata.get("fps")})
        return WorkspaceAsset(
            asset_id=asset_id,
            title=title,
            original_path=original_final.relative_to(root).as_posix(),
            playback_path=playback_final.relative_to(root).as_posix(),
            width=width,
            height=height,
            duration_ms=duration_ms,
            source_camera_id=None,
            source_video_id=None,
            processing_status="pending",
            privacy_status="pending",
        )
    except InvalidUpload:
        raise
    except Exception as exc:
        raise InvalidUpload("uploaded video could not be prepared") from exc
    finally:
        if published or not keep_on_failure or not source_validated:
            staged_path.unlink(missing_ok=True)
        prepared_temp.unlink(missing_ok=True)
        if not published:
            playback_final.unlink(missing_ok=True)
            original_final.unlink(missing_ok=True)
