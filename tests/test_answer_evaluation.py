"""Tests for structural answer and citation evaluation."""

import pytest

from raglab.answer_evaluation import evaluate_answer, validate_citations
from raglab.rag import RAGResponse, SourceCitation


@pytest.fixture
def citations():
    return (
        SourceCitation("S1", "chunk-1", "bm25.md", "BM25 uses term frequency."),
        SourceCitation("S2", "chunk-2", "metrics.md", "Recall measures relevant results found."),
    )


def make_response(answer, citations):
    return RAGResponse(
        question="What is BM25?",
        answer=answer,
        citations=citations,
        retrieved=(),
        abstained=False,
    )


def test_valid_citations_are_recognised(citations):
    result = validate_citations("BM25 uses term frequency [S1].", citations)

    assert result.referenced_labels == ("S1",)
    assert result.valid_labels == ("S1",)
    assert result.invalid_labels == ()
    assert result.is_valid is True


def test_unknown_citation_labels_are_reported(citations):
    result = validate_citations("Claim [S9] and another [S1].", citations)

    assert result.valid_labels == ("S1",)
    assert result.invalid_labels == ("S9",)
    assert result.is_valid is False


def test_duplicate_labels_are_counted_once(citations):
    result = validate_citations("[S1] supports this. [S1] supports that.", citations)

    assert result.referenced_labels == ("S1",)


def test_answer_evaluation_calculates_coverage_and_precision(citations):
    response = make_response(
        "BM25 uses term frequency [S1]. Recall measures relevant results. "
        "This claim has a missing source [S8].",
        citations,
    )

    result = evaluate_answer(response)

    assert result.sentence_count == 3
    assert result.cited_sentence_count == 1
    assert result.citation_coverage == pytest.approx(1 / 3)
    assert result.citation_precision == pytest.approx(0.5)
    assert result.citation_validation.invalid_labels == ("S8",)


def test_answer_without_citations_has_zero_metrics(citations):
    result = evaluate_answer(make_response("No citation here.", citations))

    assert result.citation_coverage == 0.0
    assert result.citation_precision == 0.0
    assert result.citation_validation.is_valid is True


def test_validate_citations_requires_string_answer(citations):
    with pytest.raises(TypeError, match="answer"):
        validate_citations(None, citations)
