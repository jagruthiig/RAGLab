"""Tests for multi-objective configuration recommendations."""

from raglab.recommendations import recommend_complete_configurations


def test_complete_recommendations_apply_constraints_and_keep_pareto_tradeoffs():
    report = {"configurations": [
        {"configuration": {"strategy": "hybrid"}, "retrieval_runs": [{"metrics": {"passage_coverage@3": .9}}],
         "generation_runs": [{"question_count": 10, "metrics": {"answer_relevance_f1_mean": .85, "mean_latency_ms": 120, "estimated_generation_cost_usd": .02}}],
         "mean_reviewed_faithfulness": .9, "retrieval_run_count": 1, "generation_run_count": 1},
        {"configuration": {"strategy": "bm25"}, "retrieval_runs": [{"metrics": {"recall@3": .8}}],
         "generation_runs": [{"question_count": 10, "metrics": {"answer_relevance_f1_mean": .8, "mean_latency_ms": 60, "estimated_generation_cost_usd": .01}}],
         "mean_reviewed_faithfulness": .85, "retrieval_run_count": 1, "generation_run_count": 1},
        {"configuration": {"strategy": "dense"}, "retrieval_runs": [], "generation_runs": [],
         "mean_reviewed_faithfulness": None},
    ]}
    result = recommend_complete_configurations(report, min_reviewed_faithfulness=.8,
                                               max_cost_per_question_usd=.002)
    assert result["eligible_configurations"] == 2
    assert len(result["pareto_frontier"]) == 2
    assert result["configurations"][0]["selected_quality"] == .85
    assert result["configurations"][0]["cost_per_question_usd"] == .002
    assert result["exclusions"]["missing_selected_quality_metric"] == 1


def test_threshold_requires_reviewed_evidence_and_excludes_missing_measurements():
    report = {"configurations": [{"configuration": {}, "retrieval_runs": [],
        "generation_runs": [{"question_count": 2, "metrics": {"answer_relevance_f1_mean": .8}}],
        "mean_reviewed_faithfulness": None}]}
    result = recommend_complete_configurations(report, min_reviewed_faithfulness=.7)
    assert result["eligible_configurations"] == 0
    assert result["exclusions"]["min_reviewed_faithfulness"] == 1


def test_invalid_quality_threshold_is_rejected():
    try:
        recommend_complete_configurations({}, min_answer_quality=1.1)
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)
    else:
        raise AssertionError("Expected invalid threshold to fail")
