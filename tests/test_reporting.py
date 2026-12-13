"""Tests for unified experiment reporting."""

from raglab.reporting import build_unified_report


def test_report_combines_matching_config_and_keeps_metric_families_separate():
    config = {"strategy": "hybrid", "top_k": 5, "rerank": False}
    report = build_unified_report(
        retrieval_records=[{
            "run_id": "retrieval-1", "name": "hybrid", "config": config,
            "metrics": {"recall@5": 0.8}, "query_results": [{"query": "q1"}],
        }],
        generation_records=[{
            "run_id": "generation-1", "name": "hybrid", "configuration": config,
            "benchmark_id": "benchmark-1", "question_count": 8,
            "metrics": {"answer_relevance_f1_mean": 0.7},
        }],
        trace_records=[{
            "configuration": config,
            "answer_evaluation": {
                "answer_relevance": {"f1": 0.9},
                "claim_grounding": {"faithfulness": 0.75},
                "cost_per_supported_claim_usd": 0.002,
            },
        }],
    )
    assert report["configuration_count"] == 1
    row = report["configurations"][0]
    assert row["retrieval_runs"][0]["metrics"]["recall@5"] == 0.8
    assert row["generation_runs"][0]["metrics"]["answer_relevance_f1_mean"] == 0.7
    assert row["mean_reviewed_faithfulness"] == 0.75
    assert row["mean_reviewed_answer_relevance_f1"] == 0.9
    assert row["evaluated_trace_count"] == 1
    assert any("separate sections" in note for note in report["interpretation_notes"])


def test_report_does_not_merge_different_configurations_or_unreviewed_traces():
    report = build_unified_report(
        retrieval_records=[{
            "config": {"strategy": "bm25", "top_k": 3},
            "metrics": {"recall@3": 0.5},
        }],
        generation_records=[{
            "configuration": {"strategy": "dense", "top_k": 3},
            "metrics": {"answer_relevance_f1_mean": 0.6},
        }],
        trace_records=[{"configuration": {"strategy": "bm25", "top_k": 3}}],
    )
    assert report["configuration_count"] == 2
    bm25 = next(row for row in report["configurations"]
                if row["configuration"]["strategy"] == "bm25")
    assert bm25["evaluated_trace_count"] == 0
    assert bm25["mean_reviewed_faithfulness"] is None


def test_report_skips_non_finite_review_scores():
    report = build_unified_report(
        [], [],
        [{
            "configuration": {"strategy": "hybrid"},
            "answer_evaluation": {
                "claim_grounding": {"faithfulness": float("nan")},
            },
        }],
    )
    row = report["configurations"][0]
    assert row["mean_reviewed_faithfulness"] is None
