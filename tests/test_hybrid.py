"""Tests for hybrid retrieval and reciprocal rank fusion."""

import pytest

from raglab.chunking import Chunk
from raglab.hybrid import HybridRetriever
from raglab.vector_store import SearchResult


def make_result(chunk_id: str, score: float = 1.0) -> SearchResult:
    text = f"content for {chunk_id}"
    chunk = Chunk(
        id=chunk_id,
        document_id="doc-1",
        text=text,
        metadata={"source": "notes.txt"},
        start_char=0,
        end_char=len(text),
    )
    return SearchResult(chunk=chunk, score=score)


class FakeRetriever:
    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.results = results or []
        self.added: list[Chunk] = []

    def add_chunks(self, chunks) -> None:
        self.added.extend(chunks)

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return self.results[:top_k]


def test_fuses_rankings_and_promotes_chunks_found_by_both_methods() -> None:
    dense = FakeRetriever(
        [make_result("shared", 0.99), make_result("dense-only", 0.80)]
    )
    keyword = FakeRetriever(
        [make_result("keyword-only", 12.0), make_result("shared", 2.0)]
    )
    retriever = HybridRetriever(dense, keyword)

    results = retriever.retrieve("test query", top_k=3)

    assert [result.chunk.id for result in results] == [
        "shared",
        "keyword-only",
        "dense-only",
    ]
    assert results[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_raw_scores_do_not_affect_fusion() -> None:
    first = HybridRetriever(
        FakeRetriever([make_result("a", 0.01), make_result("b", 0.99)]),
        FakeRetriever([make_result("b", 1000), make_result("a", 0.001)]),
    )
    second = HybridRetriever(
        FakeRetriever([make_result("a", 9000), make_result("b", 1)]),
        FakeRetriever([make_result("b", 0.0001), make_result("a", 500)]),
    )

    first_ids = [item.chunk.id for item in first.retrieve("q", top_k=2)]
    second_ids = [item.chunk.id for item in second.retrieve("q", top_k=2)]

    assert first_ids == second_ids


def test_add_chunks_sends_same_chunks_to_both_retrievers() -> None:
    dense = FakeRetriever()
    keyword = FakeRetriever()
    retriever = HybridRetriever(dense, keyword)
    chunk = make_result("one").chunk

    retriever.add_chunks([chunk])

    assert dense.added == [chunk]
    assert keyword.added == [chunk]


def test_empty_results_return_empty_list() -> None:
    retriever = HybridRetriever(FakeRetriever(), FakeRetriever())

    assert retriever.retrieve("query") == []


@pytest.mark.parametrize("rrf_k", [0, -1])
def test_rrf_constant_must_be_positive(rrf_k: int) -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(FakeRetriever(), FakeRetriever(), rrf_k=rrf_k)


@pytest.mark.parametrize("query", ["", "  ", None])
def test_rejects_invalid_query(query: str | None) -> None:
    retriever = HybridRetriever(FakeRetriever(), FakeRetriever())

    with pytest.raises(ValueError, match="query"):
        retriever.retrieve(query)  # type: ignore[arg-type]


def test_top_k_must_be_positive() -> None:
    retriever = HybridRetriever(FakeRetriever(), FakeRetriever())

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("query", top_k=0)


def test_hybrid_trace_reports_component_counts_and_fusion() -> None:
    dense = FakeRetriever([make_result("shared"), make_result("dense")])
    keyword = FakeRetriever([make_result("shared"), make_result("keyword")])
    retriever = HybridRetriever(dense, keyword, rrf_k=40)

    results, details = retriever.retrieve_with_trace("query", top_k=3)

    assert len(results) == 3
    assert details["rrf_k"] == 40
    assert details["component_result_counts"] == {"dense": 2, "bm25": 2}
    assert details["unique_fused_candidates"] == 3
    assert details["returned_count"] == 3
