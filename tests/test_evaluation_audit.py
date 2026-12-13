"""Tests for benchmark reliability and metric audits."""

import json

from raglab.evaluation_audit import audit_benchmark_reliability, audit_metric_record


def test_audit_finds_normalized_duplicate_and_cross_split_queries(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [
        {"id": "a", "query": "What is BM25?", "split": "development", "relevant_sources": {}, "relevant_passages": []},
        {"id": "b", "query": " what  is bm25? ", "split": "test", "relevant_sources": {}, "relevant_passages": []},
    ]}), encoding="utf-8")
    report = audit_benchmark_reliability(path)
    assert report["duplicate_query_groups"] == 1
    assert report["cross_split_query_leakage_groups"] == 1
    assert any(item["code"] == "query_split_leakage" for item in report["warnings"])


def test_audit_detects_source_passage_mismatch_and_reused_passages(tmp_path):
    passage = {"id": "p", "source": "doc.md", "text": "Evidence text", "grade": 2}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [
        {"id": "a", "query": "q1", "split": "development", "relevant_sources": {"other.md": 1}, "relevant_passages": [passage]},
        {"id": "b", "query": "q2", "split": "development", "relevant_sources": {"doc.md": 1}, "relevant_passages": [dict(passage, id="p2")]},
    ]}), encoding="utf-8")
    report = audit_benchmark_reliability(path)
    codes = {item["code"] for item in report["warnings"]}
    assert "source_without_positive_passage" in codes
    assert "passage_source_not_relevant" in codes
    assert "reused_passage_judgment" in codes


def test_metric_audit_preserves_missing_and_flags_invalid_values():
    report = audit_metric_record({"recall@5": 1.2, "mean_latency_ms": -1, "answer_f1": None, "mrr": 0.5})
    assert report["missing_metrics"] == ["answer_f1"]
    assert report["warning_count"] == 2

