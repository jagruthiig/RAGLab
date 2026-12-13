"""Tests for persistent trace storage and stage analytics."""
import json

import pytest

from raglab.observability import (
    load_trace_history,
    save_trace,
    summarize_trace_history,
)


def record(trace_id, *, status="success", latency=100.0, stages=None):
    return {
        "trace_id": trace_id,
        "status": status,
        "latency_ms": latency,
        "stages": stages or [
            {"name": "retrieval", "duration_ms": 20.0, "status": "success"},
            {"name": "generation", "duration_ms": 80.0, "status": "success"},
        ],
    }


def test_save_and_reload_trace(tmp_path):
    item = record("a" * 32)
    path = save_trace(item, tmp_path)
    assert path.exists()
    assert load_trace_history(tmp_path) == [item]


def test_history_returns_newest_and_respects_limit(tmp_path):
    save_trace(record("a" * 32), tmp_path)
    save_trace(record("b" * 32), tmp_path)
    history = load_trace_history(tmp_path, limit=1)
    assert len(history) == 1
    assert history[0]["trace_id"] in {"a" * 32, "b" * 32}


def test_history_skips_corrupt_json(tmp_path):
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    save_trace(record("c" * 32), tmp_path)
    assert len(load_trace_history(tmp_path)) == 1


def test_save_requires_valid_trace_id(tmp_path):
    with pytest.raises(ValueError, match="trace_id"):
        save_trace(record("bad"), tmp_path)


def test_summary_reports_stage_latency_and_failures():
    records = [
        record("a" * 32),
        record("b" * 32, status="error", stages=[
            {"name": "pipeline", "duration_ms": 250.0, "status": "error"}
        ]),
    ]
    summary = summarize_trace_history(records)
    assert summary["trace_count"] == 2
    assert summary["failed_trace_count"] == 1
    assert summary["stages"]["retrieval"]["mean_ms"] == 20.0
    assert summary["stages"]["pipeline"]["failure_count"] == 1


def test_summary_aggregates_generation_tokens_and_estimated_cost():
    records = [
        {
            **record("a" * 32),
            "generation_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "estimated_cost_usd": 0.0001,
            },
        },
        {
            **record("b" * 32),
            "generation_usage": {
                "prompt_tokens": 200,
                "completion_tokens": 30,
                "total_tokens": 230,
                "estimated_cost_usd": None,
            },
        },
    ]
    usage = summarize_trace_history(records)["generation_usage"]
    assert usage["traces_with_usage"] == 2
    assert usage["prompt_tokens"] == 300
    assert usage["completion_tokens"] == 50
    assert usage["total_tokens"] == 350
    assert usage["estimated_cost_usd"] == 0.0001
    assert usage["traces_with_cost_estimate"] == 1


def test_history_limit_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        load_trace_history(tmp_path, limit=0)
