"""Tests for retrieval configuration recommendations."""

from raglab.recommendations import recommend_configurations


def test_recommends_quality_fastest_and_pareto_frontier():
    records = [
        {
            "run_id": "a", "name": "high quality", "config": {"strategy": "bm25"},
            "metrics": {"passage_coverage@3": 0.9, "mean_latency_ms": 30.0},
        },
        {
            "run_id": "b", "name": "fast", "config": {"strategy": "bm25"},
            "metrics": {"passage_coverage@3": 0.7, "mean_latency_ms": 10.0},
        },
        {
            "run_id": "c", "name": "dominated", "config": {"strategy": "bm25"},
            "metrics": {"passage_coverage@3": 0.6, "mean_latency_ms": 40.0},
        },
        {
            "run_id": "d", "name": "middle", "config": {"strategy": "bm25"},
            "metrics": {"passage_coverage@3": 0.8, "mean_latency_ms": 20.0},
        },
    ]

    result = recommend_configurations(records)

    assert result["eligible_runs"] == 4
    assert result["best_quality"]["run_id"] == "a"
    assert result["fastest"]["run_id"] == "b"
    assert [item["run_id"] for item in result["pareto_frontier"]] == [
        "a", "d", "b"
    ]
    assert "no weighted score" in result["note"]


def test_latency_limit_filters_candidates_and_missing_metric_returns_empty():
    records = [
        {"run_id": "slow", "metrics": {
            "source_recall@3": 1.0, "mean_latency_ms": 50.0}},
        {"run_id": "fast", "metrics": {
            "source_recall@3": 0.7, "mean_latency_ms": 10.0}},
        {"run_id": "incomplete", "metrics": {"mean_latency_ms": 1.0}},
    ]

    result = recommend_configurations(
        records, quality_metric="source_recall@3", max_latency_ms=20
    )

    assert result["eligible_runs"] == 1
    assert result["best_quality"]["run_id"] == "fast"
    assert result["fastest"]["run_id"] == "fast"

    empty = recommend_configurations(records, quality_metric="not_a_metric")
    assert empty["eligible_runs"] == 0
    assert empty["best_quality"] is None


def test_rejects_invalid_latency_limit():
    try:
        recommend_configurations([], max_latency_ms=0)
    except ValueError as exc:
        assert "positive number" in str(exc)
    else:
        raise AssertionError("Expected invalid latency limit to be rejected")
