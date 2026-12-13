"""Tests for the human annotation workflow."""

import json

import pytest

from raglab.annotation import create_annotation_template, validate_annotation_file


def test_create_template_keeps_benchmark_unchanged(tmp_path):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({"cases": [{"id": "q1", "query": "Question?", "split": "development", "difficulty": "easy", "query_type": "lexical"}]}), encoding="utf-8")
    output = tmp_path / "annotations" / "round1.json"
    result = create_annotation_template(benchmark, ["doc.md"], output)
    data = json.loads(output.read_text(encoding="utf-8"))
    assert result["task_count"] == 1
    assert data["tasks"][0]["case_id"] == "q1"
    assert data["annotations"] == []
    assert "source_judgments" in data["tasks"][0]


def test_validate_annotations_reports_overlap_agreement(tmp_path):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({"cases": [{"id": "q1"}]}), encoding="utf-8")
    annotations = tmp_path / "labels.json"
    annotations.write_text(json.dumps({"annotations": [
        {"case_id": "q1", "annotator_id": "a", "source_judgments": [{"source": "doc.md", "grade": 3}], "passage_judgments": [{"passage_id": "p1", "source": "doc.md", "text": "Exact evidence.", "grade": 2}]},
        {"case_id": "q1", "annotator_id": "b", "source_judgments": [{"source": "doc.md", "grade": 2}], "passage_judgments": [{"passage_id": "p1", "source": "doc.md", "text": "Exact evidence.", "grade": 2}]},
    ]}), encoding="utf-8")
    result = validate_annotation_file(annotations, benchmark, {"doc.md": "Before. Exact evidence. After."})
    assert result["annotator_count"] == 2
    assert result["source_agreement"]["exact_agreement"] == 0
    assert result["passage_agreement"]["exact_agreement"] == 1


def test_validate_annotations_rejects_non_unique_passage_text(tmp_path):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({"cases": [{"id": "q1"}]}), encoding="utf-8")
    annotations = tmp_path / "labels.json"
    annotations.write_text(json.dumps({"annotations": [{
        "case_id": "q1", "annotator_id": "a", "source_judgments": [],
        "passage_judgments": [{"passage_id": "p", "source": "doc.md", "text": "Repeated.", "grade": 3}],
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly once"):
        validate_annotation_file(annotations, benchmark, {"doc.md": "Repeated. Repeated."})

