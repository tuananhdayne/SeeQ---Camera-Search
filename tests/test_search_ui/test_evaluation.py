import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from src.models.search import MatchedCondition, SearchMatch
from src.services.search.evaluate import (
    _dcg,
    _prepare_evaluation_data,
    _rank_metrics,
    _validate_cases,
    evaluate,
    evaluate_gate,
)
from src.services.search.json_repository import load_snapshot
from src.services.search.semantic import RankingResult


def test_dcg_uses_exponential_relevance_and_log2_discount():
    assert _dcg([3, 0, 1]) == pytest.approx(7 + 1 / math.log2(4))
    assert _dcg([3, 1, 0]) > _dcg([3, 0, 1])


def test_recall_at_5_divides_relevant_hits_by_all_relevant_labels():
    keys = [("c", "v", "r", str(i)) for i in range(6)]
    relevance = {keys[0]: 3, keys[5]: 1}
    assert _rank_metrics(keys, relevance)["recall_at_5"] == pytest.approx(0.5)


def test_case_validation_rejects_duplicate_ids_and_unknown_relevance_keys():
    case = {
        "id": "x",
        "dataset_mode": "mock",
        "split": "structured",
        "text": "query",
        "gold_query": {"camera_ids": ["c"], "video_ids": ["v"], "time_range": None,
                       "conditions": [], "logic": "and", "semantic_query": None},
        "relevant": [{"key": {"camera_id": "c", "video_id": "v", "run_id": "r", "track_id": "t"}, "grade": 1}],
    }
    with pytest.raises(ValueError, match="duplicate case id"):
        _validate_cases([case, case], {("c", "v", "r", "t")})
    bad = {**case, "id": "y", "relevant": [{"key": {"camera_id": "z", "video_id": "v", "run_id": "r", "track_id": "t"}, "grade": 1}]}
    with pytest.raises(ValueError, match="unknown record key"):
        _validate_cases([bad], {("c", "v", "r", "t")})


def test_gate_requires_improved_holdout_without_more_no_relevant_false_positives():
    assert evaluate_gate({"structured_correct": True, "hard_filter_violations": 0, "evidence_violations": 0,
                          "holdout_ndcg_improvement": 0.01, "baseline_no_relevant_false_positives": 0,
                          "hybrid_no_relevant_false_positives": 0, "holdout_ndcg_denominator": 4,
                          "model_fingerprint": "pinned", "model_run_verified": True})[0]
    passed, reasons = evaluate_gate({"structured_correct": True, "hard_filter_violations": 0, "evidence_violations": 0,
                                     "holdout_ndcg_improvement": 0.01, "baseline_no_relevant_false_positives": 0,
                                     "hybrid_no_relevant_false_positives": 1, "holdout_ndcg_denominator": 4,
                                     "model_fingerprint": "pinned", "model_run_verified": True})
    assert not passed
    assert "no_relevant_false_positives_increased" in reasons
    passed, reasons = evaluate_gate({"structured_correct": True, "hard_filter_violations": 0, "evidence_violations": 0,
                                     "holdout_ndcg_improvement": math.inf, "baseline_no_relevant_false_positives": 0,
                                     "hybrid_no_relevant_false_positives": 0, "ranking_unavailable_cases": 1,
                                     "holdout_ndcg_denominator": 3, "model_fingerprint": None,
                                     "model_run_verified": False})
    assert not passed
    assert {"holdout_ndcg_did_not_improve", "ranking_unavailable", "holdout_denominator_incomplete",
            "model_fingerprint_missing", "actual_model_run_required"}.issubset(reasons)


def test_evaluate_separates_parser_status_and_counts_dropped_extra_and_bad_evidence():
    fixture_root = Path(__file__).parents[2] / "data" / "index" / "search_ui" / "fixtures"
    cases = json.loads((fixture_root / "evaluation_cases.json").read_text(encoding="utf-8"))
    target_case = next(case for case in cases if case["id"] == "structured-01")
    target_case["gold_query"]["semantic_query"] = "force fake ranker"

    with TemporaryDirectory(prefix="l16-eval-test-", dir=Path.cwd() / "data" / "index" / "search_ui") as temp:
        base = Path(temp)
        data_root = base / "data"
        paths = _prepare_evaluation_data(data_root, data_root / "index" / "search_ui" / "evaluation")
        snapshot = load_snapshot(paths, data_root)

        def interpreter(_text, _scope):
            return SimpleNamespace(status="error", interpreted_query=None)

        def ranker(matches, _query, **_kwargs):
            if _query.semantic_query != "force fake ranker":
                rows = [SearchMatch(record=item.record, matched_conditions=item.matched_conditions,
                                    preview_sample_id=item.preview_sample_id, semantic_score=0.0, sample_media=[])
                        for item in matches]
                return RankingResult(rows, [], "ready", [], {})
            chosen = matches[0]
            malformed = SearchMatch.model_construct(
                record=chosen.record,
                matched_conditions=[MatchedCondition(condition_index=0, evidence_ids=["missing"])],
                preview_sample_id="not-in-record",
                semantic_score=0.5,
                sample_media=[],
            )
            candidate_keys = {(item.record.camera_id, item.record.video_id, item.record.run_id, item.record.track_id)
                              for item in matches}
            outsider_key = next(key for key in snapshot.records if
                                (key.camera_id, key.video_id, key.run_id, key.track_id) not in candidate_keys)
            outsider = snapshot.records[outsider_key]
            extra = SearchMatch(record=outsider, matched_conditions=[], preview_sample_id=outsider.evidence[0].sample_id,
                                semantic_score=0.9, sample_media=[])
            return RankingResult([malformed, extra], [], "ready", [], {})

        report = evaluate(cases, snapshot, interpreter, ranker, data_root=data_root).model_dump()
    assert report["structured_correct"] is True
    assert report["parser"]["observed_statuses"]["error"] == 24
    assert report["violations"]["hard_filter"] >= 2
    assert report["violations"]["missing_candidate_keys"] >= 1
    assert report["violations"]["evidence_link"] >= 2
