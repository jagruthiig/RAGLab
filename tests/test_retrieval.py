"""Tests for the dense retrieval wrapper."""

import pytest

from raglab.chunking import Chunk
from raglab.retrieval import DenseRetriever


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vectors[text] for text in texts]


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="doc-1",
        text=text,
        metadata={"source": "notes.txt"},
        start_char=0,
        end_char=len(text),
    )


def test_add_chunks_and_retrieve_with_plain_text_query() -> None:
    embedder = FakeEmbedder(
        {
            "cats": [1.0, 0.0],
            "dogs": [0.0, 1.0],
            "tell me about cats": [1.0, 0.1],
        }
    )
    retriever = DenseRetriever(embedder)
    chunks = [make_chunk("cat-chunk", "cats"), make_chunk("dog-chunk", "dogs")]

    retriever.add_chunks(chunks)
    results = retriever.retrieve("tell me about cats", top_k=1)

    assert embedder.calls == [["cats", "dogs"], ["tell me about cats"]]
    assert [result.chunk.id for result in results] == ["cat-chunk"]
    assert results[0].chunk.metadata["source"] == "notes.txt"


def test_empty_chunk_list_does_not_call_embedder() -> None:
    embedder = FakeEmbedder({})
    retriever = DenseRetriever(embedder)

    retriever.add_chunks([])

    assert embedder.calls == []
    assert retriever.index.size == 0


def test_retrieve_from_empty_index_returns_no_results() -> None:
    embedder = FakeEmbedder({"question": [1.0, 0.0]})

    assert DenseRetriever(embedder).retrieve("question") == []


def test_add_chunks_requires_one_embedding_per_chunk() -> None:
    class BrokenEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return []

    retriever = DenseRetriever(BrokenEmbedder())

    with pytest.raises(ValueError, match="one vector per chunk"):
        retriever.add_chunks([make_chunk("one", "some text")])


@pytest.mark.parametrize("query", ["", "   ", None])
def test_retrieve_rejects_empty_or_invalid_query(query: str | None) -> None:
    retriever = DenseRetriever(FakeEmbedder({}))

    with pytest.raises(ValueError, match="query"):
        retriever.retrieve(query)  # type: ignore[arg-type]


def test_retrieve_requires_positive_top_k() -> None:
    retriever = DenseRetriever(FakeEmbedder({}))

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("question", top_k=0)


def test_query_embedder_must_return_exactly_one_vector() -> None:
    class BrokenEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return []

    retriever = DenseRetriever(BrokenEmbedder())

    with pytest.raises(ValueError, match="one vector for the query"):
        retriever.retrieve("question")


def test_dense_trace_reports_embedding_and_index_details() -> None:
    embedder = FakeEmbedder({"cats": [1.0, 0.0], "question": [1.0, 0.0]})
    retriever = DenseRetriever(embedder)
    retriever.add_chunks([make_chunk("cat", "cats")])

    results, details = retriever.retrieve_with_trace("question", top_k=2)

    assert [item.chunk.id for item in results] == ["cat"]
    assert details["index_size"] == 1
    assert details["embedding_dimension"] == 2
    assert details["query_embedding_ms"] >= 0
    assert details["vector_search_ms"] >= 0
