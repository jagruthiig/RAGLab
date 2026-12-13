"""Tests for paired statistical experiment comparisons."""

import pytest

from raglab.statistical_comparison import compare_repeated_groups


def make_record(group_id, run_index, values):
    return {
        "metadata": {"run_group_id": group_id, "repetition_index": run_index},
        "query_results": [
            {"query": query, "metrics": {"recall@1": value}}
            for query, value in values.items()
        ],
    }


def test_paired_bootstrap_detects_consistent_positive_difference():
    records = [
        make_record("baseline", 1, {"q1": 0.0, "q2": 0.5, "q3": 0.0, "q4": 0.5}),
        make_record("baseline", 2, {"q1": 0.0, "q2": 0.5, "q3": 0.0, "q4": 0.5}),
        make_record("new", 1, {"q1": 0.5, "q2": 1.0, "q3": 0.5, "q4": 1.0}),
        make_record("new", 2, {"q1": 0.5, "q2": 1.0, "q3": 0.5, "q4": 1.0}),
    ]

    result = compare_repeated_groups(
        records, "baseline", "new", "recall@1",
        bootstrap_samples=1000, seed=11,
    )

    assert result["paired_query_count"] == 4
    assert result["first_repetitions"] == 2
    assert result["second_repetitions"] == 2
    assert result["mean_paired_difference"] == 0.5
    assert result["confidence_interval_95"]["lower"] == 0.5
    assert result["confidence_interval_95"]["upper"] == 0.5
    assert result["bootstrap_p_value"] < 0.01


def test_paired_bootstrap_rejects_nonmatching_query_sets():
    records = [
        make_record("a", 1, {"q1": 0.0, "q2": 0.5}),
        make_record("a", 2, {"q1": 0.0, "q2": 0.5}),
        make_record("b", 1, {"q1": 0.5, "q3": 1.0}),
        make_record("b", 2, {"q1": 0.5, "q3": 1.0}),
    ]

    with pytest.raises(ValueError, match="same benchmark"):
        compare_repeated_groups(records, "a", "b", "recall@1")


def test_paired_bootstrap_requires_two_queries():
    records = [
        make_record("a", 1, {"q1": 0.0}),
        make_record("a", 2, {"q1": 0.0}),
        make_record("b", 1, {"q1": 1.0}),
        make_record("b", 2, {"q1": 1.0}),
    ]

    with pytest.raises(ValueError, match="at least two"):
        compare_repeated_groups(records, "a", "b", "recall@1")


def test_paired_bootstrap_requires_repeated_runs_in_each_group():
    records = [
        make_record("a", 1, {"q1": 0.0, "q2": 0.5}),
        make_record("b", 1, {"q1": 0.5, "q2": 1.0}),
    ]
    with pytest.raises(ValueError, match="at least two measured"):
        compare_repeated_groups(records, "a", "b", "recall@1")
