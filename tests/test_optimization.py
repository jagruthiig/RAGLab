"""Tests for controlled retrieval ablation experiments."""

import json

import pytest

from raglab.documents import Document
from raglab.optimization import run_chunking_ablation


def make_document() -> Document:
    return Document(
        id="doc-a",
        text=("BM25 ranks documents using term frequency and inverse document frequency. "
              + "Keyword retrieval scores query term matches. " * 7),
        metadata={"source": "a.md", "file_type": ".md"},
    )


def test_chunking_ablation_runs_and_saves_each_configuration(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps({
            "cases": [
                {
                    "query": "How does BM25 rank documents?",
                    "relevant_sources": {"a.md": 1},
                    "relevant_passages": [
                        {
                            "id": "bm25-definition",
                            "source": "a.md",
                            "text": "BM25 ranks documents using term frequency and inverse document frequency.",
                            "grade": 1,
                        }
                    ],
                }
            ]
        }),
        encoding="utf-8",
    )

    results = run_chunking_ablation(
        [make_document()],
        cases_path,
        tmp_path / "runs",
        chunk_sizes=[80, 120],
        chunk_overlaps=[0],
        strategy="bm25",
        top_k=3,
    )

    assert len(results) == 2
    assert results[0].config["chunk_size"] == 80
    assert results[1].config["chunk_size"] == 120
    assert "source_recall@1" in results[0].metrics
    assert "source_ndcg@3" in results[0].metrics
    assert "source_mrr" in results[0].metrics
    assert "passage_recall@1" in results[0].metrics
    assert "passage_ndcg@3" in results[0].metrics
    assert "passage_mrr" in results[0].metrics
    assert "passage_coverage@1" in results[0].metrics
    assert "passage_complete_recall@3" in results[0].metrics
    # Relevance IDs must be rebuilt because chunk IDs change with chunk settings.
    assert len(results[0].query_results[0].relevant_chunk_ids) > len(
        results[1].query_results[0].relevant_chunk_ids
    )
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_ablation_rejects_overlap_equal_to_chunk_size(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps({"cases": [{"query": "q", "relevant_sources": {"a.md": 1}}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="smaller than chunk size"):
        run_chunking_ablation(
            [make_document()], cases_path, tmp_path / "runs",
            chunk_sizes=[50], chunk_overlaps=[50],
        )


def test_ablation_limits_matrix_size(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps({"cases": [{"query": "q", "relevant_sources": {"a.md": 1}}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="40 configurations"):
        run_chunking_ablation(
            [make_document()], cases_path, tmp_path / "runs",
            chunk_sizes=list(range(1, 42)), chunk_overlaps=[0],
        )
