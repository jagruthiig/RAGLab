"""Tests for the in-memory cosine-similarity index."""

import pytest

from raglab.chunking import Chunk
from raglab.vector_store import VectorIndex


def make_chunk(chunk_id: str, text: str | None = None) -> Chunk:
    content = text or f"content for {chunk_id}"
    return Chunk(
        id=chunk_id,
        document_id="doc-1",
        text=content,
        metadata={"source": "notes.txt"},
        start_char=0,
        end_char=len(content),
    )


def test_add_and_search_returns_most_similar_first() -> None:
    index = VectorIndex()
    chunks = [make_chunk("x"), make_chunk("y"), make_chunk("z")]
    vectors = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]

    index.add(chunks, vectors)
    results = index.search([0.9, 0.1], top_k=2)

    assert [result.chunk.id for result in results] == ["x", "y"]
    assert results[0].score > results[1].score


def test_search_returns_original_chunk_and_metadata() -> None:
    chunk = make_chunk("chunk-1", "source passage")
    index = VectorIndex()
    index.add([chunk], [[1.0, 2.0]])

    result = index.search([1.0, 2.0])[0]

    assert result.chunk is chunk
    assert result.chunk.metadata["source"] == "notes.txt"
    assert result.score == pytest.approx(1.0)


def test_vectors_are_normalized_before_comparison() -> None:
    index = VectorIndex()
    index.add(
        [make_chunk("same-direction"), make_chunk("different-direction")],
        [[10.0, 0.0], [0.0, 2.0]],
    )

    results = index.search([100.0, 0.0])

    assert results[0].chunk.id == "same-direction"
    assert results[0].score == pytest.approx(1.0)


def test_empty_index_returns_no_results() -> None:
    assert VectorIndex().search([1.0, 0.0]) == []


def test_add_requires_matching_chunk_and_vector_counts() -> None:
    with pytest.raises(ValueError, match="same length"):
        VectorIndex().add([make_chunk("one")], [])


def test_duplicate_chunk_ids_are_rejected() -> None:
    index = VectorIndex()
    chunk = make_chunk("duplicate")
    index.add([chunk], [[1.0, 0.0]])

    with pytest.raises(ValueError, match="Duplicate chunk id"):
        index.add([chunk], [[0.0, 1.0]])


def test_embedding_dimensions_must_match() -> None:
    index = VectorIndex()

    with pytest.raises(ValueError, match="dimensions"):
        index.add(
            [make_chunk("one"), make_chunk("two")],
            [[1.0, 0.0], [1.0, 0.0, 0.0]],
        )


def test_query_dimension_must_match_index() -> None:
    index = VectorIndex()
    index.add([make_chunk("one")], [[1.0, 0.0]])

    with pytest.raises(ValueError, match="dimensions"):
        index.search([1.0, 0.0, 0.0])


@pytest.mark.parametrize("vector", [[], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0]])
def test_invalid_vectors_are_rejected(vector: list[float]) -> None:
    with pytest.raises(ValueError):
        VectorIndex().add([make_chunk("one")], [vector])


def test_top_k_must_be_positive() -> None:
    index = VectorIndex()
    index.add([make_chunk("one")], [[1.0, 0.0]])

    with pytest.raises(ValueError, match="top_k"):
        index.search([1.0, 0.0], top_k=0)


def test_equal_scores_keep_insertion_order() -> None:
    index = VectorIndex()
    index.add(
        [make_chunk("first"), make_chunk("second")],
        [[1.0, 0.0], [1.0, 0.0]],
    )

    assert [result.chunk.id for result in index.search([1.0, 0.0])] == [
        "first",
        "second",
    ]
