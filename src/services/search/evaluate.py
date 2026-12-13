"""Offline evaluation for structured and hybrid search over frozen gold cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models.search import RecordKey, SearchScope, StructuredQuery
from src.services.search.json_repository import DatasetPaths, DatasetSnapshot, load_snapshot
from src.services.search.structured import StructuredMatch, filter_records

EXPECTED_SPLITS = {"structured": 10, "calibration": 4, "holdout": 4, "ambiguous": 2, "unsupported": 2, "no_relevant": 2}
KEY_FIELDS = ("camera_id", "video_id", "run_id", "track_id")


@dataclass
class EvaluationReport:
    document: dict[str, Any]

    def model_dump(self) -> dict[str, Any]:
        return self.document


def _key_tuple(raw: Any) -> tuple[str, str, str, str]:
    if isinstance(raw, RecordKey):
        return tuple(getattr(raw, field) for field in KEY_FIELDS)
    if not isinstance(raw, dict) or set(raw) != set(KEY_FIELDS):
        raise ValueError("record key must contain the four full-key fields")
    values = tuple(raw[field] for field in KEY_FIELDS)
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError("record key fields must be nonblank strings")
    return values


def _key_document(key: tuple[str, str, str, str]) -> dict[str, str]:
    return dict(zip(KEY_FIELDS, key, strict=True))


def _dcg(grades: list[int]) -> float:
    return math.fsum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(grades))


def _ndcg(keys: list[tuple[str, str, str, str]], relevance: dict[tuple[str, str, str, str], int], k: int = 5) -> float | None:
    if not relevance:
        return None
    if not keys or k <= 0:
        return 0.0
    actual = [relevance.get(key, 0) for key in keys[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    denominator = _dcg(ideal)
    if not denominator or denominator <= 1e-9:
        return 0.0 if any(actual) else None
    return _dcg(actual) / denominator


def _rank_metrics(keys: list[tuple[str, str, str, str]], relevance: dict[tuple[str, str, str, str], int]) -> dict[str, float | None]:
    if not relevance:
        return {"ndcg_at_5": None, "mrr": None, "precision_at_5": None, "recall_at_5": None}
    relevant_set = set(relevance)
    reciprocal = next((1 / index for index, key in enumerate(keys, start=1) if key in relevant_set), 0.0)
    recall = (sum(key in relevant_set for key in keys[:5]) / len(relevant_set)) if relevant_set else 0.0
    return {
        "ndcg_at_5": _ndcg(keys, relevance),
        "mrr": reciprocal,
        "precision_at_5": sum(key in relevant_set for key in keys[:5]) / 5,
        "recall_at_5": recall,
    }


def _validate_cases(cases: list[dict[str, Any]], available_keys: set[tuple[str, str, str, str]]) -> None:
    if not isinstance(cases, list):
        raise ValueError("evaluation cases must be a list")
    all_ids = [case.get("id") for case in cases if isinstance(case, dict)]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate case id")
    identifiers: set[str] = set()
    counts: dict[str, int] = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("evaluation case must be an object")
        case_id, split = case.get("id"), case.get("split")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case id must be nonblank")
        if case_id in identifiers:
            raise ValueError("duplicate case id")
        identifiers.add(case_id)
        if split not in EXPECTED_SPLITS:
            raise ValueError("unknown evaluation split")
        counts[split] = counts.get(split, 0) + 1
        if case.get("dataset_mode") not in {"mock", "historical", "real"}:
            raise ValueError("evaluation case dataset_mode is invalid")
        if not isinstance(case.get("text"), str) or not case["text"].strip():
            raise ValueError("evaluation case text must be nonblank")
        query_raw = case.get("gold_query")
        if not isinstance(query_raw, dict):
            raise ValueError("gold_query must be a structured query object")
        try:
            StructuredQuery.model_validate(query_raw)
        except Exception as exc:
            raise ValueError("gold_query is invalid") from exc
        expected_clarification = case.get("expected_clarification", False)
        if not isinstance(expected_clarification, bool):
            raise ValueError("expected_clarification must be boolean")
        relevance_rows = case.get("relevant")
        if not isinstance(relevance_rows, list):
            raise ValueError("relevant must be a list")
        seen_relevant: set[tuple[str, str, str, str]] = set()
        for row in relevance_rows:
            if not isinstance(row, dict) or set(row) != {"key", "grade"}:
                raise ValueError("relevance row must contain key and grade")
            key = _key_tuple(row["key"])
            if key not in available_keys:
                raise ValueError("unknown record key in relevance labels")
            if key in seen_relevant:
                raise ValueError("duplicate relevance key")
            seen_relevant.add(key)
            grade = row["grade"]
            if isinstance(grade, bool) or not isinstance(grade, int) or not 1 <= grade <= 3:
                raise ValueError("relevance grade must be an integer from 1 through 3")
        if split == "structured":
            expected_keys = case.get("expected_keys")
            if not isinstance(expected_keys, list):
                raise ValueError("structured case must provide expected_keys")
            if len({_key_tuple(key) for key in expected_keys}) != len(expected_keys):
                raise ValueError("structured expected_keys contains duplicates")
            if any(_key_tuple(key) not in available_keys for key in expected_keys):
                raise ValueError("unknown record key in expected_keys")
        elif "expected_keys" in case:
            raise ValueError("expected_keys is only valid for structured cases")
    if len(cases) != 24:
        raise ValueError("evaluation cases must contain exactly 24 rows")
    if counts != EXPECTED_SPLITS:
        raise ValueError(f"evaluation split counts are invalid: {counts}")


def evaluate_gate(measures: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons = []
    if not measures.get("structured_correct"):
        reasons.append("structured_correctness_failed")
    if measures.get("hard_filter_violations") != 0:
        reasons.append("hard_filter_violations")
    if measures.get("evidence_violations") != 0:
        reasons.append("evidence_violations")
    improvement = measures.get("holdout_ndcg_improvement")
    if not isinstance(improvement, (int, float)) or not math.isfinite(improvement) or improvement <= 0:
        reasons.append("holdout_ndcg_did_not_improve")
    if measures.get("holdout_ndcg_denominator") != EXPECTED_SPLITS["holdout"]:
        reasons.append("holdout_denominator_incomplete")
    if not isinstance(measures.get("model_fingerprint"), str) or not measures["model_fingerprint"].strip():
        reasons.append("model_fingerprint_missing")
    if measures.get("model_run_verified") is not True:
        reasons.append("actual_model_run_required")
    if measures.get("hybrid_no_relevant_false_positives", math.inf) > measures.get("baseline_no_relevant_false_positives", -math.inf):
        reasons.append("no_relevant_false_positives_increased")
    if measures.get("ranking_unavailable_cases", 0) != 0:
        reasons.append("ranking_unavailable")
    return not reasons, reasons


def _match_key(match: StructuredMatch) -> tuple[str, str, str, str]:
    record = match.record
    return record.camera_id, record.video_id, record.run_id, record.track_id


def _returned_keys(ranking: Any) -> tuple[list[Any], list[tuple[str, str, str, str]]]:
    returned = list(ranking.ranked) + list(ranking.unranked)
    keys = []
    for item in returned:
        record = item.record
        keys.append((record.camera_id, record.video_id, record.run_id, record.track_id))
    return returned, keys


def _media_counts(snapshot: DatasetSnapshot, data_root: Path | None) -> dict[str, Any]:
    if data_root is None:
        return {"available": None, "total": None, "availability": "NOT MEASURED: source root was not supplied"}
    total = available = 0
    for record in snapshot.records.values():
        for sample in record.evidence:
            total += 1
            path = (data_root / sample.image_path).resolve()
            try:
                path.relative_to(data_root.resolve())
            except (ValueError, OSError):
                continue
            available += path.is_file()
    return {"available": available, "total": total, "availability": available / total if total else None}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return round(ordered[index], 3)


def evaluate(
    cases: list[dict[str, Any]],
    snapshot: DatasetSnapshot,
    interpreter,
    ranker=None,
    *,
    data_root: Path | None = None,
    model_fingerprint: str | None = None,
    cold_prepare_ms: float | None = None,
    cache_report: dict[str, int] | None = None,
    query_encode_calls: int | None = None,
    model_run_verified: bool = False,
) -> EvaluationReport:
    """Measure parser, gold-query filtering, optional ranking, evidence, and media separately."""
    available_keys = {
        (key.camera_id, key.video_id, key.run_id, key.track_id) for key in snapshot.records
    }
    _validate_cases(cases, available_keys)
    if any(case["dataset_mode"] != snapshot.dataset_mode for case in cases):
        raise ValueError("evaluation case dataset_mode does not match the loaded snapshot")
    case_results = []
    parser_expected = parser_status_matches = parser_clarification_correct = 0
    parser_statuses = {"ok": 0, "needs_clarification": 0, "error": 0, "other": 0}
    hard_violations = evidence_violations = structured_correct_count = structured_total = 0
    ranking_unavailable_cases = 0
    latency_ms: list[float] = []
    holdout_baseline: list[float] = []
    holdout_hybrid: list[float] = []
    no_relevant_baseline_fp = no_relevant_hybrid_fp = 0

    for case in cases:
        query = StructuredQuery.model_validate(case["gold_query"])
        scope = SearchScope(camera_ids=query.camera_ids, video_ids=query.video_ids, time_range=query.time_range)
        expected_clarification = case.get("expected_clarification", False)
        parser_expected += 1
        parser_query = None
        try:
            interpreted = interpreter(case["text"], scope)
            parser_status = getattr(interpreted, "status", None)
            parser_query = getattr(interpreted, "interpreted_query", None)
            expected_status = "needs_clarification" if expected_clarification else "ok"
            parser_ok = parser_status == expected_status and (expected_clarification or parser_query is not None)
            parser_statuses[parser_status if parser_status in parser_statuses else "other"] += 1
            parser_status_matches += int(bool(parser_ok))
            parser_clarification_correct += int((parser_status == "needs_clarification") == expected_clarification)
        except Exception:
            parser_status, parser_ok = "error", False
            parser_statuses["error"] += 1

        baseline_matches = filter_records(snapshot, query)
        baseline_keys = [_match_key(item) for item in baseline_matches]
        if case["split"] == "structured":
            structured_total += 1
            expected = {_key_tuple(key) for key in case["expected_keys"]}
            if set(baseline_keys) == expected:
                structured_correct_count += 1
        relevance = {_key_tuple(row["key"]): row["grade"] for row in case["relevant"]}
        baseline_metrics = _rank_metrics(baseline_keys, relevance)
        returned = []
        returned_keys = baseline_keys
        semantic_status = "disabled"
        missing_candidate_keys: list[tuple[str, str, str, str]] = []
        elapsed_ms = 0.0
        if ranker is not None and query.semantic_query is not None:
            started = time.perf_counter()
            try:
                ranking = ranker(baseline_matches, query, snapshot=snapshot, data_root=data_root, time_range=query.time_range)
                returned, returned_keys = _returned_keys(ranking)
                semantic_status = ranking.status
            except Exception:
                returned_keys = []
                returned = []
                semantic_status = "unavailable"
            elapsed_ms = (time.perf_counter() - started) * 1000
            latency_ms.append(elapsed_ms)
            if semantic_status in {"unavailable", "disabled", "error"}:
                ranking_unavailable_cases += 1
            expected_by_key = {_match_key(item): item for item in baseline_matches}
            if len(returned_keys) != len(set(returned_keys)):
                hard_violations += len(returned_keys) - len(set(returned_keys))
            missing_keys = set(baseline_keys) - set(returned_keys)
            hard_violations += len(missing_keys)
            missing_candidate_keys = sorted(missing_keys)
            for item, key in zip(returned, returned_keys, strict=True):
                expected_match = expected_by_key.get(key)
                if expected_match is None:
                    hard_violations += 1
                    continue
                if item.record != expected_match.record:
                    evidence_violations += 1
                if item.preview_sample_id != expected_match.preview_sample_id:
                    evidence_violations += 1
                actual_refs = [(m.condition_index, tuple(m.evidence_ids)) for m in item.matched_conditions]
                expected_refs = [(m.condition_index, tuple(m.evidence_ids)) for m in expected_match.matched_conditions]
                if actual_refs != expected_refs:
                    evidence_violations += 1
        elif query.semantic_query is not None:
            ranking_unavailable_cases += 1
        hybrid_metrics = _rank_metrics(returned_keys, relevance)
        if case["split"] == "holdout" and relevance:
            holdout_baseline.append(float(baseline_metrics["ndcg_at_5"] or 0))
            holdout_hybrid.append(float(hybrid_metrics["ndcg_at_5"] or 0))
        if case["split"] == "no_relevant":
            no_relevant_baseline_fp += int(bool(baseline_keys))
            no_relevant_hybrid_fp += int(bool(returned_keys))
        case_results.append({
            "id": case["id"], "split": case["split"], "text": case["text"], "parser_status": parser_status,
            "parser_expected_correct": bool(parser_ok), "gold_query_candidate_keys": [_key_document(k) for k in baseline_keys],
            "missing_candidate_keys": [_key_document(k) for k in missing_candidate_keys],
            "parser_interpreted_query": parser_query.model_dump(mode="json") if parser_query is not None else None,
            "baseline_keys": [_key_document(k) for k in baseline_keys],
            "ranked_keys": [_key_document(k) for k in returned_keys],
            "ranked_scores": [getattr(item, "semantic_score", None) for item in returned],
            "relevance_grades": [{"key": _key_document(k), "grade": grade} for k, grade in relevance.items()],
            "baseline_metrics": baseline_metrics, "hybrid_metrics": hybrid_metrics,
            "semantic_status": semantic_status, "query_ranking_elapsed_ms": round(elapsed_ms, 3),
        })

    baseline_holdout_mean = statistics.fmean(holdout_baseline) if holdout_baseline else None
    hybrid_holdout_mean = statistics.fmean(holdout_hybrid) if holdout_hybrid else None
    holdout_improvement = hybrid_holdout_mean - baseline_holdout_mean if baseline_holdout_mean is not None and hybrid_holdout_mean is not None else None
    structured_correct = structured_total == 10 and structured_correct_count == structured_total
    gate, gate_reasons = evaluate_gate({
        "structured_correct": structured_correct, "hard_filter_violations": hard_violations,
        "evidence_violations": evidence_violations, "holdout_ndcg_improvement": holdout_improvement,
        "baseline_no_relevant_false_positives": no_relevant_baseline_fp,
        "hybrid_no_relevant_false_positives": no_relevant_hybrid_fp,
        "ranking_unavailable_cases": ranking_unavailable_cases,
        "holdout_ndcg_denominator": len(holdout_baseline),
        "dataset_mode": snapshot.dataset_mode,
        "model_fingerprint": model_fingerprint,
        "model_run_verified": model_run_verified,
    })
    report = {
        "schema_version": "1.0", "dataset_mode": snapshot.dataset_mode, "snapshot_id": snapshot.snapshot_id,
        "model_fingerprint": model_fingerprint, "case_count": len(cases),
        "split_denominators": EXPECTED_SPLITS,
        "frozen_input_sha256": {}, "structured_correct": structured_correct,
        "structured_correct_count": structured_correct_count, "structured_total": structured_total,
        "parser": {"expected_status_matches": parser_status_matches, "status_denominator": parser_expected,
                   "clarification_correct": parser_clarification_correct,
                   "interpretation_status_mismatches": parser_expected - parser_status_matches,
                   "observed_statuses": parser_statuses,
                   "content_accuracy": "NOT MEASURED: case gold queries independently define retrieval and do not specify parser-output gold.",
                   "gold_query_retrieval_is_measured_separately": True},
        "violations": {"hard_filter": hard_violations,
                        "missing_candidate_keys": sum(len(case["missing_candidate_keys"]) for case in case_results),
                        "evidence_link": evidence_violations},
        "ranking_unavailable_semantic_cases": ranking_unavailable_cases,
        "holdout": {"baseline_ndcg_at_5": baseline_holdout_mean, "hybrid_ndcg_at_5": hybrid_holdout_mean,
                    "improvement": holdout_improvement, "case_denominator": len(holdout_baseline)},
        "overall_metrics": {"baseline": _aggregate_metrics(case_results, "baseline_metrics"),
                            "hybrid": _aggregate_metrics(case_results, "hybrid_metrics")},
        "no_relevant_false_positives": {"baseline_cases_with_candidates": no_relevant_baseline_fp,
                                        "hybrid_cases_with_candidates": no_relevant_hybrid_fp,
                                        "denominator": EXPECTED_SPLITS["no_relevant"],
                                        "policy": "No rejection threshold is configured; scope-only candidates can remain."},
        "media_availability": _media_counts(snapshot, data_root),
        "evaluation_media_note": "Prepared synthetic byte media only; availability verifies local link/containment mechanics, not visual evidence.",
        "latency_ms": {"cold_model_and_cache_preparation": cold_prepare_ms,
                       "warm_query_ranking_p50": _percentile(latency_ms, 0.50),
                       "warm_query_ranking_p95": _percentile(latency_ms, 0.95),
                       "query_count": len(latency_ms), "query_encode_calls": query_encode_calls,
                       "query_cache_reused_across_cases": False},
        "cache_preparation": cache_report, "gate": {"passed": gate, "reasons": gate_reasons,
                                                       "runtime_enablement_decision": "manager review required"},
        "model_run_verified": model_run_verified,
        "annotation_accuracy": "NOT MEASURED: labels and normalized descriptions are hand-authored mock fixtures; VLM/image truth is unavailable.",
        "cases": case_results,
    }
    return EvaluationReport(report)


def _aggregate_metrics(cases: list[dict[str, Any]], field: str) -> dict[str, float | int | None]:
    eligible = [case[field] for case in cases if case[field]["ndcg_at_5"] is not None]
    if not eligible:
        return {"ndcg_at_5": None, "mrr": None, "precision_at_5": None, "recall_at_5": None, "denominator": 0}
    return {name: statistics.fmean(row[name] for row in eligible)
            for name in ("ndcg_at_5", "mrr", "precision_at_5", "recall_at_5")} | {"denominator": len(eligible)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_evaluation_data(data_root: Path, destination: Path) -> DatasetPaths:
    from src.services.search.prepare_demo import _synthetic_png

    fixture_dir = Path(__file__).parents[3] / "data" / "index" / "search_ui" / "fixtures"
    destination.mkdir(parents=True, exist_ok=True)
    records = fixture_dir / "semantic_eval_records.jsonl"
    videos = fixture_dir / "semantic_eval_videos.jsonl"
    manifest = fixture_dir / "semantic_eval_manifest.json"
    for source, name in ((records, "records.jsonl"), (videos, "videos.jsonl")):
        shutil.copyfile(source, destination / name)
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_data["source_hashes"] = {
        "records.jsonl": _sha256(destination / "records.jsonl"),
        "videos.jsonl": _sha256(destination / "videos.jsonl"),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for line in (destination / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for sample in json.loads(line)["evidence"]:
            _synthetic_png(data_root / sample["image_path"])
    for line in (destination / "videos.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        video = json.loads(line)
        target = data_root / video["video_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic video placeholder; not visual evidence")
    return DatasetPaths(destination / "videos.jsonl", destination / "records.jsonl", destination / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate structured and optional local hybrid search")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model-root", type=Path, default=Path("data/index/search_ui/models"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/index/search_ui/evaluation/embeddings"))
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--prepare-evaluation-data", action="store_true")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    if args.prepare_evaluation_data:
        paths = _prepare_evaluation_data(data_root, data_root / "index/search_ui/evaluation")
    else:
        paths = DatasetPaths(args.videos or args.manifest.parent / "videos.jsonl",
                             args.records or args.manifest.parent / "records.jsonl", args.manifest)
    snapshot = load_snapshot(paths, data_root)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    fixture_dir = Path(__file__).parents[3] / "data" / "index" / "search_ui" / "fixtures"
    source_files = [args.cases, fixture_dir / "semantic_eval_records.jsonl",
                    fixture_dir / "semantic_eval_videos.jsonl", fixture_dir / "semantic_eval_manifest.json"]
    frozen_hashes = {path.name: _sha256(path) for path in source_files}
    encoder = None
    cache_report = None
    cold_ms = None
    fingerprint = None
    ranker = None
    query_encode_calls = 0
    if args.hybrid:
        from importlib.metadata import PackageNotFoundError, version

        from src.services.search.embedding_cache import load_cache, update_cache
        from src.services.search.encoder import MODEL_CONFIG, LocalSentenceEncoder
        from src.services.search.semantic import rank_candidates

        started = time.perf_counter()
        encoder = LocalSentenceEncoder(args.model_root, MODEL_CONFIG, local_only=True)
        cache_report_obj = update_cache(snapshot, encoder, MODEL_CONFIG, args.cache_dir, data_root=data_root)
        cold_ms = (time.perf_counter() - started) * 1000
        cache_report = {"encoded": cache_report_obj.encoded, "reused": cache_report_obj.reused, "removed": cache_report_obj.removed}
        cache = load_cache(args.cache_dir, MODEL_CONFIG)
        fingerprint = hashlib.sha256(json.dumps(MODEL_CONFIG.as_document(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        package_versions = {}
        for package in ("sentence-transformers", "transformers", "torch"):
            try:
                package_versions[package] = version(package)
            except PackageNotFoundError:
                package_versions[package] = "NOT INSTALLED"

        class CountingEncoder:
            config = encoder.config

            def encode_documents(self, texts):
                return encoder.encode_documents(texts)

            def encode_query(self, text):
                nonlocal query_encode_calls
                query_encode_calls += 1
                return encoder.encode_query(text)

        query_encoder = CountingEncoder()

        def ranker(matches, query, *, snapshot, data_root, time_range):
            return rank_candidates(matches, query.semantic_query, query_encoder, cache, time_range,
                                   snapshot=snapshot, data_root=data_root, query_vector_cache={})

    from src.agents.search_parser import interpret

    report = evaluate(cases, snapshot, interpret, ranker, data_root=data_root, model_fingerprint=fingerprint,
                      cold_prepare_ms=round(cold_ms, 3) if cold_ms is not None else None, cache_report=cache_report,
                      query_encode_calls=query_encode_calls if args.hybrid else None,
                      model_run_verified=bool(args.hybrid and encoder is not None and cache_report is not None))
    document = report.model_dump()
    document["latency_ms"]["query_encode_calls"] = query_encode_calls if args.hybrid else None
    document["model_packages"] = package_versions if args.hybrid else None
    document["model_root"] = str(args.model_root) if args.hybrid else None
    document["evaluation_cache_dir"] = str(args.cache_dir) if args.hybrid else None
    document["frozen_input_sha256"] = frozen_hashes
    document["model_run"] = "actual local model" if args.hybrid else "structured only; hybrid NOT RUN"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "gate": document["gate"],
                      "model_run": document["model_run"], "snapshot_id": snapshot.snapshot_id}, ensure_ascii=False))


if __name__ == "__main__":
    main()
