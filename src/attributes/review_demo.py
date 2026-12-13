"""Rebuild demo attribute records from saved VLM responses and review decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.attributes.vlm_demo import (
    aggregate_observations,
    normalize_single_image,
    prepare_track,
    read_jsonl,
    validate_observations,
)

DEFAULT_REVIEW = Path(__file__).with_name("demo_review.json")


def review_records(root: Path, raw_records: list[dict], decisions: dict, run_id: str) -> list[dict]:
    frames = read_jsonl(root / "metadata/frames.jsonl")
    tracks = {item["track_id"]: item for item in read_jsonl(root / "metadata/tracks.jsonl")}
    results = []
    for record in raw_records:
        track_id = record["track_id"]
        envelope, _ = prepare_track(root, tracks[track_id], frames, run_id)
        review = decisions.get(track_id, {})
        excluded = set(review.get("exclude_samples", {}))
        evidence_by_id = {item["sample_id"]: item for item in envelope["evidence"]}
        retained = []
        observed = []
        for item in record["per_sample"]:
            sample_id = item["sample_id"]
            if sample_id in excluded:
                continue
            raw = dict(item["vlm_raw"])
            raw.update(review.get("override_labels", {}).get(sample_id, {}))
            retained.append(evidence_by_id[sample_id])
            observed.append(normalize_single_image(raw, sample_id))
        if not retained:
            raise ValueError(f"Review excluded every sample for {track_id}")
        observations = aggregate_observations(observed, retained)
        validate_observations(observations, {item["sample_id"] for item in retained})
        results.append({**{key: value for key, value in envelope.items() if key != "evidence"},
                        **observations, "evidence": retained})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/tracking/demo"))
    parser.add_argument("--raw-input", type=Path, default=Path("data/attributes/demo_attributes.auto.raw.jsonl"))
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--run-id", default="demo_run_001")
    parser.add_argument("--output", type=Path, default=Path("data/attributes/demo_attributes.jsonl"))
    args = parser.parse_args()
    decisions = json.loads(args.review.read_text(encoding="utf-8"))["tracks"]
    results = review_records(args.root, read_jsonl(args.raw_input), decisions, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in results), encoding="utf-8")
    print(f"Wrote {len(results)} reviewed tracks to {args.output}")


if __name__ == "__main__":
    main()
