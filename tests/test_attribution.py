"""Tests for cross-run retrieval outcome attribution."""

from raglab.attribution import attribute_experiment_changes


def test_attributes_config_and_same_query_outcome_changes():
    first = {
        "config": {"strategy": "bm25", "chunk_size": 500, "chunk_overlap": 50},
        "metrics": {"recall@1": 0.25, "passage_coverage@3": 0.4},
        "query_results": [{
            "query": "What is retrieval?",
            "metrics": {"recall@1": 0.0, "mrr": 0.0},
            "failure_categories": ["right_source_wrong_passage"],
            "missed_relevant_chunk_ids": ["old-a", "old-b"],
        }],
    }
    second = {
        "config": {"strategy": "bm25", "chunk_size": 250, "chunk_overlap": 50},
        "metrics": {"recall@1": 0.75, "passage_coverage@3": 0.8},
        "query_results": [{
            "query": "What is retrieval?",
            "metrics": {"recall@1": 1.0, "mrr": 1.0},
            "failure_categories": ["evidence_retrieved_at_rank_1"],
            "missed_relevant_chunk_ids": [],
        }],
    }

    result = attribute_experiment_changes(first, second)

    assert result["configuration_changes"] == [
        {"parameter": "chunk_size", "first": 500, "second": 250}
    ]
    assert result["aggregate_metric_deltas"] == {
        "passage_coverage@3": 0.4, "recall@1": 0.5
    }
    query = result["query_outcomes"][0]
    assert query["metric_deltas"] == {"mrr": 1.0, "recall@1": 1.0}
    assert query["diagnostics_cleared"] == ["right_source_wrong_passage"]
    assert query["diagnostics_added"] == ["evidence_retrieved_at_rank_1"]
    assert query["first_missed_count"] == 2
    assert query["second_missed_count"] == 0
    assert "not proof" in result["interpretation_note"]


def test_attribution_aligns_only_common_queries_and_handles_missing_config():
    first = {
        "config": {"strategy": "dense"},
        "metrics": {"recall@1": 0.5},
        "query_results": [{"query": "shared", "metrics": {"recall@1": 0.5}}],
    }
    second = {
        "config": {"strategy": "hybrid"},
        "metrics": {"recall@1": 0.5},
        "query_results": [
            {"query": "shared", "metrics": {"recall@1": 0.5}},
            {"query": "new", "metrics": {"recall@1": 1.0}},
        ],
    }

    result = attribute_experiment_changes(first, second)

    assert result["common_query_count"] == 1
    assert result["query_outcomes"][0]["query"] == "shared"
    assert result["configuration_changes"][0]["parameter"] == "strategy"
    assert result["aggregate_metric_deltas"]["recall@1"] == 0.0


def test_attribution_rejects_non_object_configuration():
    try:
        attribute_experiment_changes({"config": []}, {"config": {}})
    except ValueError as exc:
        assert "configs must be objects" in str(exc)
    else:
        raise AssertionError("Expected invalid config to be rejected")
