"""Run unchanged tracking sequentially and overlap one independent privacy worker."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.data.privacy import DEFAULT_MODEL
from src.data.privacy_worker import blur_video, source_key

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--face-input-size", type=int, default=640)
    parser.add_argument("--face-score", type=float, default=0.3)
    parser.add_argument("--face-threads", type=int, default=1)
    parser.add_argument("--full-scan-every", type=int, default=15)
    parser.add_argument("--pixel-block-size", type=int, default=18)
    parser.add_argument("--face-margin", type=float, default=0.1)
    parser.add_argument("--tracking-model", type=Path)
    args = parser.parse_args()
    if args.face_input_size < 320 or args.face_input_size % 32:
        parser.error("face-input-size must be >=320 and divisible by 32")
    if args.face_threads < 1 or args.full_scan_every < 1 or args.pixel_block_size < 2:
        parser.error("threads/scan interval must be positive; block size must be >=2")
    if not 0 < args.face_score < 1 or not 0 <= args.face_margin <= 0.5:
        parser.error("invalid face score/margin")
    return args


def main():
    args = parse_args()
    root = args.data_root.resolve()
    if root != (ROOT / "data").resolve():
        raise ValueError("The unchanged tracker requires the repository data root")
    processed = root / "processed" / ("demo" if args.demo else "")
    tracking = root / "tracking" / ("demo" if args.demo else "")
    metadata = (args.metadata or processed / "metadata/videos.jsonl").resolve()
    records = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError("No videos in input metadata")
    jobs = []
    seen = set()
    for record in records:
        relative = Path(record["path"])
        source = (processed / relative).resolve()
        if relative.is_absolute() or not source.is_relative_to(processed) or not source.is_file():
            raise ValueError(f"Invalid source: {relative}")
        if record["video_id"] in seen:
            raise ValueError("Duplicate video_id")
        seen.add(record["video_id"])
        jobs.append((record, source))
    if not args.face_model.is_file():
        raise FileNotFoundError(
            f"SCRFD model missing: {args.face_model}. Prepare it explicitly with python -m src.data.download_scrfd"
        )
    options = {
        "model": str(args.face_model.resolve()),
        "input_size": args.face_input_size,
        "score": args.face_score,
        "threads": args.face_threads,
        "full_scan_every": args.full_scan_every,
        "block_size": args.pixel_block_size,
        "margin": args.face_margin,
    }
    tracking_metadata = tracking / "metadata"
    tracking_metadata.mkdir(parents=True, exist_ok=True)
    aggregate = {name: tracking_metadata / f"{name}.pipeline.tmp" for name in ("tracks", "boxes")}
    for path in aggregate.values():
        path.write_text("")
    futures = []
    completed = []
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            for record, source in jobs:
                for future in futures:
                    if future.done():
                        future.result()  # Surface privacy failures before starting another video.
                job_root = root / "privacy/jobs" / source_key(source)
                job_root.mkdir(parents=True, exist_ok=True)
                job_metadata = job_root / "videos.jsonl"
                job_metadata.write_text(json.dumps(record) + "\n")
                command = [
                    sys.executable,
                    str(ROOT / "src/tracking/YOLOv8_ByteTrack.py"),
                    str(source),
                    "--metadata",
                    str(job_metadata),
                    "--output-root",
                    str(tracking),
                ]
                if args.demo:
                    command.append("--demo")
                if args.tracking_model:
                    command.extend(["--model", str(args.tracking_model)])
                subprocess.run(command, check=True)
                for name, target in aggregate.items():
                    payload = (tracking_metadata / f"{name}.jsonl").read_bytes()
                    with target.open("ab") as handle:
                        handle.write(payload)
                    if name == "boxes":
                        immutable_boxes = job_root / "boxes.jsonl"
                        immutable_boxes.write_bytes(payload)
                completed.append(record)
                futures.append(pool.submit(blur_video, source, immutable_boxes, root, options))
                print(f"Queued privacy: {record['video_id']}", flush=True)
            for record, future in zip(completed, futures):
                print(f"Privacy complete {record['video_id']}: {future.result()}", flush=True)
    finally:
        # Per-video tracker invocations overwrite their metadata. Publish the union of completed videos.
        for name, path in aggregate.items():
            if completed:
                path.replace(tracking_metadata / f"{name}.jsonl")
            else:
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
