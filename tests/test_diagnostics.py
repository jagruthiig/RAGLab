"""Tests for response-level RAG diagnostics."""
import pytest

from raglab.chunking import Chunk
from raglab.diagnostics import diagnose_response
from raglab.faithfulness import FaithfulnessEvaluation
from raglab.rag import RAGResponse, SourceCitation
from raglab.vector_store import SearchResult


def make_response(
    answer="A grounded answer [S1].",
    citations=None,
    retrieved=None,
    abstained=False,
    latency_ms=10.0,
):
    citation_items = tuple(citations if citations is not None else [
        SourceCitation("S1", "c1", "notes.md", "RAG combines retrieval and generation.")
    ])
    if retrieved is None:
        text = "RAG combines retrieval and generation."
        chunk = Chunk("c1", "doc1", text, {"source": "notes.md"}, 0, len(text))
        retrieved = (SearchResult(chunk, 0.9),)
    return RAGResponse("What is RAG?", answer, citation_items, tuple(retrieved),
                       abstained, latency_ms)


def test_healthy_response_has_no_findings():
    report = diagnose_response(make_response())
    assert report.status == "healthy"
    assert report.diagnostics == ()


def test_no_retrieval_is_reported():
    report = diagnose_response(make_response(
        answer="No evidence.", citations=[], retrieved=(), abstained=True
    ))
    assert report.status == "needs_review"
    assert report.diagnostics[0].code == "no_evidence_retrieved"


def test_answer_without_citations_is_error():
    report = diagnose_response(make_response(answer="An answer.", citations=[]))
    assert report.status == "failed"
    assert report.diagnostics[0].code == "answer_without_citations"


def test_invalid_and_unused_citations_are_reported():
    invalid = diagnose_response(make_response(answer="An answer [S9]."))
    assert "invalid_citation_labels" in [item.code for item in invalid.diagnostics]
    unused = diagnose_response(make_response(answer="An answer."))
    assert "citations_not_used" in [item.code for item in unused.diagnostics]


def test_semantic_verdicts_are_included():
    faithfulness = FaithfulnessEvaluation(2, 0, 1, 1, 0.0, ())
    report = diagnose_response(make_response(), faithfulness=faithfulness)
    codes = [item.code for item in report.diagnostics]
    assert "contradicted_claims" in codes
    assert "claims_without_sufficient_evidence" in codes


def test_latency_threshold_is_configurable():
    report = diagnose_response(make_response(latency_ms=250), slow_threshold_ms=200)
    assert report.diagnostics[0].code == "high_pipeline_latency"


def test_threshold_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        diagnose_response(make_response(), slow_threshold_ms=0)


def test_report_serializes():
    report = diagnose_response(make_response(answer="No citations.", citations=[])).to_dict()
    assert report["status"] == "failed"
    assert report["diagnostics"][0]["code"] == "answer_without_citations"
