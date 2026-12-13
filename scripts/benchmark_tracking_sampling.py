"""Compare full/sampled real tracking and quality evidence on one video."""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare(reference, sampled):
    import numpy as np

    indexed = defaultdict(dict)
    for box in sampled["boxes"]:
        indexed[box["track_id"]][box["frame_id"]] = box["bbox"]
    reference_boxes = defaultdict(dict)
    for box in reference["boxes"]:
        reference_boxes[box["track_id"]][box["frame_id"]] = box["bbox"]
    sampled_classes = {track["track_id"]: track["object_class"] for track in sampled["tracks"]}
    reference_frames, sampled_frames = Counter(), Counter()
    for item in reference["frames"]:
        reference_frames[item["track_id"]] += 1
    for item in sampled["frames"]:
        sampled_frames[item["track_id"]] += 1
    comparisons = []
    for track in reference["tracks"]:
        best_id, best_score, best_overlap = None, 0.0, 0
        for candidate_id, candidate_boxes in indexed.items():
            if sampled_classes[candidate_id] != track["object_class"]:
                continue
            common = sorted(reference_boxes[track["track_id"]].keys() & candidate_boxes.keys())
            if not common:
                continue
            a = np.asarray([reference_boxes[track["track_id"]][frame] for frame in common], dtype=float)
            b = np.asarray([candidate_boxes[frame] for frame in common], dtype=float)
            area = np.prod(np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])), axis=1)
            union = np.prod(a[:, 2:] - a[:, :2], axis=1) + np.prod(b[:, 2:] - b[:, :2], axis=1) - area
            ious = area / np.maximum(union, 1e-9)
            overlap = int((ious >= 0.5).sum())
            score = float(ious.mean())
            if overlap > best_overlap or (overlap == best_overlap and score > best_score):
                best_id, best_score, best_overlap = candidate_id, score, overlap
        qualified = reference_frames[track["track_id"]] >= 2
        comparisons.append({"reference_track": track["track_id"], "class": track["object_class"],
                            "reference_qualified": qualified, "matched_track": best_id,
                            "mean_iou": best_score, "matching_observations": best_overlap,
                            "retained": best_overlap >= 1,
                            "retained_for_extraction": best_overlap >= 1 and sampled_frames[best_id] >= 2})
    return comparisons


def main():

    from src.config import get_settings
    from src.tracking.select_frames_v3 import select_run
    from src.tracking.workspace import TrackingOptions
    from src.tracking.YOLOv8_ByteTrack_v3 import run_tracking

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--reference", type=Path, help="Reuse a completed full-FPS tracking run")
    args = parser.parse_args()
    settings = get_settings()
    source, output = args.video.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selection = SimpleNamespace(max_frames=3, min_width=48, person_min_height=96, vehicle_min_height=48,
                                min_area_ratio=0.005, min_candidates=5, min_gap=12)
    results = {}
    for name, fps in (("full_fps", 0), ("sampled", args.fps)):
        root = output / name
        started = time.perf_counter()
        if name == "full_fps" and args.reference:
            root = args.reference.resolve()
            duration = None
            earlier_summary = root.parent / "full_fps_summary.json"
            if earlier_summary.is_file():
                earlier = json.loads(earlier_summary.read_text(encoding="utf-8"))
                if Path(earlier["root"]).resolve() == root:
                    duration = earlier["seconds"]
        else:
            if root.exists():
                raise ValueError(f"Output exists: {root}")
            options = TrackingOptions(model=settings.tracking_yolo_model, reid_model=settings.tracking_reid_model,
                                      reid_enabled=settings.tracking_reid_enabled, reid_backend="openvino", reid_openvino_model=settings.tracking_reid_openvino_model,
                                      tracking_fps=fps, device="cpu", threads=settings.tracking_threads, run_id=name)
            run_tracking([({"camera_id": "test_car", "video_id": "testcar", "path": source.name}, source)],
                         source.parent, root, options)
            select_run(root, selection, source.parent)
            duration = time.perf_counter() - started
        tracks = read_rows(root / "metadata/tracks.jsonl")
        boxes = read_rows(root / "metadata/boxes.jsonl")
        frames = read_rows(root / "metadata/frames.jsonl")
        counts = Counter(frame["track_id"] for frame in frames)
        results[name] = {"root": str(root), "seconds": duration,
                         "tracks": tracks, "boxes": boxes, "frames": frames,
                         "track_counts": dict(Counter(track["object_class"] for track in tracks)),
                         "qualified_counts": dict(Counter(track["object_class"] for track in tracks if counts[track["track_id"]] >= 2)),
                         "frames_with_detections": len({box["frame_id"] for box in boxes})}
        (output / f"{name}_summary.json").write_text(json.dumps({k: v for k, v in results[name].items()
                                                               if k not in {"tracks", "boxes", "frames"}}, indent=2), encoding="utf-8")
        print(name, results[name]["track_counts"], results[name]["qualified_counts"], duration, flush=True)
    comparisons = compare(results["full_fps"], results["sampled"])
    with (output / "object_retention.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["reference_track", "class", "reference_qualified", "matched_track",
                                                   "mean_iou", "matching_observations", "retained", "retained_for_extraction"])
        writer.writeheader()
        writer.writerows(comparisons)
    qualified = [row for row in comparisons if row["reference_qualified"]]
    summary = {"sampled_fps": args.fps, "reference_objects": len(comparisons),
               "retained_objects": sum(row["retained"] for row in comparisons),
               "reference_qualified": len(qualified),
               "retained_for_extraction": sum(row["retained_for_extraction"] for row in qualified),
               "missed_qualified": [row for row in qualified if not row["retained_for_extraction"]],
               "timings": {name: result["seconds"] for name, result in results.items()},
               "note": "Trajectory overlap with full-FPS detections; not human-labelled object recall or ID accuracy."}
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
