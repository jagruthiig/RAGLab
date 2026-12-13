"""Tests for BM25 keyword retrieval."""

import math

import pytest

from raglab.bm25 import BM25Retriever, tokenize
from raglab.chunking import Chunk


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="doc-1",
        text=text,
        metadata={"source": "notes.txt"},
        start_char=0,
        end_char=len(text),
    )


def test_tokenize_is_case_insensitive_and_ignores_punctuation() -> None:
    assert tokenize("RAG, Retrieval-Augmented GENERATION!") == [
        "rag",
        "retrieval",
        "augmented",
        "generation",
    ]


def test_retrieves_chunks_that_contain_query_terms() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks(
        [
            make_chunk("python", "Python is used for machine learning."),
            make_chunk("cooking", "Cooking pasta requires boiling water."),
        ]
    )

    results = retriever.retrieve("PYTHON machine learning")

    assert [result.chunk.id for result in results] == ["python"]
    assert results[0].score > 0


def test_rare_term_can_score_more_than_common_term() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks(
        [
            make_chunk("one", "python python common"),
            make_chunk("two", "python common"),
            make_chunk("three", "common common"),
        ]
    )

    rare_result = retriever.retrieve("python", top_k=3)[0]
    common_result = retriever.retrieve("common", top_k=3)[0]

    assert rare_result.score > common_result.score


def test_repeated_term_in_document_has_saturating_effect() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks(
        [
            make_chunk("few", "python python"),
            make_chunk("many", "python python python python python python"),
            make_chunk("other", "java java"),
        ]
    )

    results = retriever.retrieve("python", top_k=2)

    assert results[0].chunk.id == "many"
    assert results[0].score < 2 * results[1].score


def test_long_documents_are_length_normalized() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks(
        [
            make_chunk("short", "python"),
            make_chunk("long", "python " + "filler " * 100),
        ]
    )

    results = retriever.retrieve("python", top_k=2)

    assert results[0].chunk.id == "short"


def test_incremental_addition_updates_corpus_statistics() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks([make_chunk("one", "python")])
    retriever.add_chunks([make_chunk("two", "java")])

    assert retriever.size == 2
    assert [result.chunk.id for result in retriever.retrieve("java")] == ["two"]


def test_no_match_returns_empty_results() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks([make_chunk("one", "python programming")])

    assert retriever.retrieve("astronomy") == []


def test_punctuation_only_query_returns_empty_results() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks([make_chunk("one", "python programming")])

    assert retriever.retrieve("?!...") == []


def test_empty_index_returns_no_results() -> None:
    assert BM25Retriever().retrieve("python") == []


@pytest.mark.parametrize("query", ["", "  ", None])
def test_rejects_empty_or_invalid_query(query: str | None) -> None:
    with pytest.raises(ValueError, match="query"):
        BM25Retriever().retrieve(query)  # type: ignore[arg-type]


def test_top_k_must_be_positive() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks([make_chunk("one", "python")])

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("python", top_k=0)


def test_duplicate_chunk_ids_are_rejected() -> None:
    retriever = BM25Retriever()
    chunk = make_chunk("same", "python")
    retriever.add_chunks([chunk])

    with pytest.raises(ValueError, match="Duplicate chunk id"):
        retriever.add_chunks([chunk])


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (0, 0.75),
        (-1, 0.75),
        (math.inf, 0.75),
        (1.5, -0.1),
        (1.5, 1.1),
        (1.5, math.nan),
    ],
)
def test_invalid_bm25_parameters_are_rejected(k1: float, b: float) -> None:
    with pytest.raises(ValueError):
        BM25Retriever(k1=k1, b=b)


def test_equal_scores_keep_insertion_order() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks(
        [make_chunk("first", "python"), make_chunk("second", "python")]
    )

    assert [result.chunk.id for result in retriever.retrieve("python")] == [
        "first",
        "second",
    ]


def test_bm25_trace_reports_query_and_corpus_details() -> None:
    retriever = BM25Retriever()
    retriever.add_chunks([make_chunk("one", "python retrieval"), make_chunk("two", "java")])

    results, details = retriever.retrieve_with_trace("python", top_k=3)

    assert [item.chunk.id for item in results] == ["one"]
    assert details["index_size"] == 2
    assert details["query_term_count"] == 1
    assert details["matched_count"] == 1
    assert details["query_tokenization_ms"] >= 0
    assert details["scoring_ms"] >= 0
