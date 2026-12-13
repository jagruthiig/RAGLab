"""Tests for trace cost, latency, and answer-signal analysis."""

from raglab.tradeoffs import analyze_trace_tradeoffs


def test_groups_traces_and_summarizes_cost_latency_and_answer_signals():
    records = [
        {
            "trace_id": "a",
            "status": "success",
            "latency_ms": 100,
            "configuration": {"strategy": "bm25", "top_k": 5},
            "generation_usage": {
                "model": "model-a",
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "estimated_cost_usd": 0.001,
            },
            "citation_count": 2,
            "abstained": False,
            "diagnostics": {"status": "healthy"},
        },
        {
            "trace_id": "b",
            "status": "success",
            "latency_ms": 200,
            "configuration": {"strategy": "bm25", "top_k": 5},
            "generation_usage": {
                "model": "model-a",
                "prompt_tokens": 200,
                "completion_tokens": 40,
                "estimated_cost_usd": 0.003,
            },
            "citation_count": 0,
            "abstained": True,
            "diagnostics": {"status": "needs_review"},
        },
        {
            "trace_id": "c",
            "status": "error",
            "latency_ms": 50,
            "configuration": {"strategy": "hybrid", "top_k": 5},
            "generation_usage": None,
        },
    ]

    result = analyze_trace_tradeoffs(records)
    assert result["group_count"] == 2
    bm25 = next(
        item for item in result["groups"]
        if item["configuration"]["configuration"]["strategy"] == "bm25"
    )
    assert bm25["trace_count"] == 2
    assert bm25["mean_latency_ms"] == 150
    assert bm25["mean_estimated_cost_usd"] == 0.002
    assert bm25["total_estimated_cost_usd"] == 0.004
    assert bm25["mean_prompt_tokens"] == 150
    assert bm25["citation_rate"] == 0.5
    assert bm25["abstention_rate"] == 0.5
    assert bm25["diagnostic_healthy_rate"] == 0.5


def test_cost_and_quality_signals_remain_unavailable_without_evidence():
    result = analyze_trace_tradeoffs([
        {
            "status": "success",
            "latency_ms": 20,
            "configuration": {"strategy": "dense"},
            "generation_usage": None,
        }
    ])
    group = result["groups"][0]
    assert group["mean_estimated_cost_usd"] is None
    assert group["citation_rate"] is None
    assert group["diagnostic_healthy_rate"] is None
    assert "not semantic answer-quality judgments" in result["note"]


def test_groups_are_separated_by_model_and_retrieval_configuration():
    records = [
        {
            "status": "success",
            "configuration": {"strategy": "bm25"},
            "generation_usage": {"model": "model-a"},
        },
        {
            "status": "success",
            "configuration": {"strategy": "bm25"},
            "generation_usage": {"model": "model-b"},
        },
    ]
    assert analyze_trace_tradeoffs(records)["group_count"] == 2


def test_includes_manually_reviewed_answer_quality_in_configuration_summary():
    result = analyze_trace_tradeoffs([
        {
            "status": "success",
            "configuration": {"strategy": "hybrid"},
            "latency_ms": 80,
            "answer_evaluation": {
                "answer_relevance": {"f1": 0.8},
                "claim_grounding": {"faithfulness": 0.75},
                "cost_per_supported_claim_usd": 0.0004,
            },
        },
        {
            "status": "success",
            "configuration": {"strategy": "hybrid"},
            "latency_ms": 90,
            "answer_evaluation": {
                "answer_relevance": {"f1": 0.6},
                "claim_grounding": {"faithfulness": 1.0},
                "cost_per_supported_claim_usd": 0.0006,
            },
        },
    ])
    group = result["groups"][0]
    assert group["mean_answer_relevance_f1"] == 0.7
    assert group["mean_reviewed_faithfulness"] == 0.875
    assert group["mean_cost_per_supported_claim_usd"] == 0.0005
