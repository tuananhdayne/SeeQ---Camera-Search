"""Conservative offline identity linking for person tracklets within one v3 run."""

from datetime import UTC, datetime

import numpy as np

if __package__:
    from .osnet_reid import unit_feature
else:
    from osnet_reid import unit_feature


def recording_interval(track):
    """Keep naive and timezone-aware recording clocks separate; reject synthetic times."""
    if track.get("start_time_is_synthetic") or track.get("metadata_source") == "mock" or not track.get("recorded_at"):
        return None
    try:
        start = datetime.fromisoformat(track["recorded_at"])
    except (TypeError, ValueError):
        return None
    clock = "aware" if start.tzinfo is not None else "naive"
    origin = start.timestamp() if clock == "aware" else start.replace(tzinfo=UTC).timestamp()
    return clock, origin + track["start_time"], origin + track["end_time"]


def intervals_compatible(left, right, *, cross_camera, same_camera_gap, cross_camera_gap, topology):
    """Do not merge simultaneous same-camera people or invent cross-camera timing."""
    same_camera = left["camera_id"] == right["camera_id"]
    if left["video_id"] == right["video_id"] and same_camera:
        left_range, right_range = (left["start_time"], left["end_time"]), (right["start_time"], right["end_time"])
    else:
        li, ri = recording_interval(left), recording_interval(right)
        if li is None or ri is None or li[0] != ri[0]:
            return False
        left_range, right_range = li[1:], ri[1:]
    overlap = max(left_range[0], right_range[0]) <= min(left_range[1], right_range[1])
    if same_camera:
        gap = max(left_range[0], right_range[0]) - min(left_range[1], right_range[1])
        return not overlap and gap <= same_camera_gap
    if not cross_camera:
        return False
    if overlap:
        pairs = topology.get("overlapping_camera_pairs", []) if topology else []
        return any(set(pair) == {left["camera_id"], right["camera_id"]} for pair in pairs)
    earlier, later = (left, right) if left_range[0] < right_range[0] else (right, left)
    gap = max(left_range[0], right_range[0]) - min(left_range[1], right_range[1])
    if topology is None:
        return gap <= cross_camera_gap
    return any(
        rule["from"] == earlier["camera_id"]
        and rule["to"] == later["camera_id"]
        and rule["min_seconds"] <= gap <= rule["max_seconds"]
        for rule in topology.get("transitions", [])
    )


def validate_topology(value):
    if not isinstance(value, dict) or set(value) - {"transitions", "overlapping_camera_pairs"}:
        raise ValueError("Camera topology must contain transitions and/or overlapping_camera_pairs")
    if any(not isinstance(value.get(key, []), list) for key in ("transitions", "overlapping_camera_pairs")):
        raise ValueError("Topology transitions and overlapping_camera_pairs must be lists")
    for rule in value.get("transitions", []):
        if not isinstance(rule, dict) or set(rule) != {"from", "to", "min_seconds", "max_seconds"}:
            raise ValueError("Transition requires from, to, min_seconds, max_seconds")
        if not all(isinstance(rule[key], str) and rule[key] for key in ("from", "to")) or rule["from"] == rule["to"]:
            raise ValueError("Transition cameras must be different nonempty IDs")
        bounds = [rule["min_seconds"], rule["max_seconds"]]
        if any(
            isinstance(number, bool) or not isinstance(number, (float, int)) or not np.isfinite(number)
            for number in bounds
        ):
            raise ValueError("Transition times must be finite numbers")
        if not 0 <= bounds[0] <= bounds[1]:
            raise ValueError("Invalid transition time range")
    for pair in value.get("overlapping_camera_pairs", []):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or pair[0] == pair[1]
            or not all(isinstance(item, str) and item for item in pair)
        ):
            raise ValueError("Overlapping camera pair must contain two different camera IDs")
    return value


def link_identities(
    tracks,
    embeddings,
    *,
    run_id,
    cross_camera=False,
    similarity_threshold=0.85,
    ambiguity_margin=0.05,
    min_samples=3,
    same_camera_gap=10.0,
    cross_camera_gap=120.0,
    topology=None,
):
    """Return track->global ID mapping, accepted links and rejected/ambiguous candidates.

    Complete-link appearance and time checks prevent an identity chain from
    merging simultaneous same-camera people. IDs exist only within this run.
    """
    if topology is not None:
        validate_topology(topology)
    clusters, mapping, links, candidates = [], {}, [], []

    def order(track):
        interval = recording_interval(track)
        return (
            (0, interval[1], track["track_id"])
            if interval
            else (1, track["video_id"], track["start_time"], track["track_id"])
        )

    for track in sorted(tracks, key=order):
        if track["object_type"] != "person":
            mapping[track["track_id"]] = None
            continue
        data = embeddings.get(track["track_id"])
        feature = unit_feature(data["embedding"]) if data and data["sample_count"] >= min_samples else None
        ranked = []
        if feature is not None:
            for cluster in clusters:
                if not cluster["features"]:
                    continue
                similarity = min(float(np.dot(feature, member)) for member in cluster["features"])
                if similarity < similarity_threshold:
                    continue
                compatible = all(
                    intervals_compatible(
                        track,
                        member,
                        cross_camera=cross_camera,
                        same_camera_gap=same_camera_gap,
                        cross_camera_gap=cross_camera_gap,
                        topology=topology,
                    )
                    for member in cluster["members"]
                )
                if compatible:
                    ranked.append((similarity, cluster))
                else:
                    candidates.append(
                        {
                            "track_id": track["track_id"],
                            "candidate_global_id": cluster["global_id"],
                            "similarity": round(similarity, 6),
                            "reason": "time_or_camera_gate",
                        }
                    )
        ranked.sort(key=lambda item: item[0], reverse=True)
        if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= ambiguity_margin):
            score, cluster = ranked[0]
            links.append(
                {
                    "track_id": track["track_id"],
                    "global_id": cluster["global_id"],
                    "matched_track_ids": [item["track_id"] for item in cluster["members"]],
                    "similarity": round(score, 6),
                    "reason": "appearance_and_time",
                }
            )
            cluster["members"].append(track)
            cluster["features"].append(feature)
        else:
            if ranked:
                candidates.append(
                    {
                        "track_id": track["track_id"],
                        "candidate_global_id": ranked[0][1]["global_id"],
                        "similarity": round(ranked[0][0], 6),
                        "reason": "ambiguous",
                    }
                )
            cluster = {
                "global_id": f"{run_id}_person_{len(clusters) + 1:06d}",
                "members": [track],
                "features": [feature] if feature is not None else [],
            }
            clusters.append(cluster)
        mapping[track["track_id"]] = cluster["global_id"]
    return mapping, links, candidates
