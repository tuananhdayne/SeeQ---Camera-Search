"""Regression checks for unchanged video copies and preserved ingest metadata."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2

from src.data import ingest


def test_copy_uses_indexed_frame_count_without_decoding():
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "source.mp4"
        destination = Path(temporary) / "processed" / "source.mp4"
        source.write_bytes(b"unchanged video bytes")
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 90.0
        capture.read.side_effect = AssertionError("Indexed video should not be decoded to count frames")
        with patch.object(ingest.cv2, "VideoCapture", return_value=capture), patch.object(
            ingest.shutil, "which", return_value=None
        ):
            assert ingest.copy_video_atomically(source, destination) == 90
        capture.get.assert_called_once_with(cv2.CAP_PROP_FRAME_COUNT)
        capture.read.assert_not_called()
        capture.release.assert_called_once()
        assert destination.read_bytes() == source.read_bytes()


def test_full_ingest_preserves_existing_manifest_records():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw = root / "raw"
        processed = root / "processed"
        raw.mkdir()
        source = raw / "camera_02.mp4"
        source.write_bytes(b"new video")
        manifest = processed / "metadata" / "videos.jsonl"
        manifest.parent.mkdir(parents=True)
        previous = {"video_id": "old", "camera_id": "old", "start_time": None, "end_time": None}
        manifest.write_text(json.dumps(previous) + "\n", encoding="utf-8")

        def copy_stub(input_path, output_path):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(input_path, output_path)
            return 90

        with patch.object(sys, "argv", ["ingest", "--raw-root", str(raw), "--processed-root", str(processed), "--overwrite"]), patch.object(
            ingest, "probe_video", return_value={"fps": 30.0, "width": 64, "height": 64}
        ), patch.object(ingest, "copy_video_atomically", side_effect=copy_stub):
            ingest.main()

        records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        assert {record["video_id"] for record in records} == {"old", "camera_02"}
        assert records[0] == previous
        assert (processed / "videos" / "camera_02.mp4").read_bytes() == source.read_bytes()
