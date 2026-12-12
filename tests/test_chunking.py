"""Tests for deterministic character-based document chunking."""

from dataclasses import FrozenInstanceError

import pytest

from raglab.chunking import Chunk, chunk_document
from raglab.documents import Document


def make_document(text: str = "abcdefghij") -> Document:
    return Document(
        id="document-123",
        text=text,
        metadata={"source": "chapter/notes.txt", "file_type": "txt"},
    )


def test_short_document_produces_one_chunk() -> None:
    chunks = chunk_document(make_document("short text"), chunk_size=20)

    assert len(chunks) == 1
    assert chunks[0].text == "short text"
    assert (chunks[0].start_char, chunks[0].end_char) == (0, 10)


def test_document_is_split_into_fixed_size_chunks() -> None:
    chunks = chunk_document(make_document(), chunk_size=4)

    assert [chunk.text for chunk in chunks] == ["abcd", "efgh", "ij"]
    assert [(chunk.start_char, chunk.end_char) for chunk in chunks] == [
        (0, 4),
        (4, 8),
        (8, 10),
    ]


def test_overlap_repeats_trailing_characters_in_next_chunk() -> None:
    chunks = chunk_document(make_document(), chunk_size=4, chunk_overlap=2)

    assert [chunk.text for chunk in chunks] == ["abcd", "cdef", "efgh", "ghij"]
    assert [(chunk.start_char, chunk.end_char) for chunk in chunks] == [
        (0, 4),
        (2, 6),
        (4, 8),
        (6, 10),
    ]


def test_chunk_preserves_document_identity_and_source_metadata() -> None:
    chunk = chunk_document(make_document())[0]

    assert chunk.document_id == "document-123"
    assert chunk.metadata == {
        "source": "chapter/notes.txt",
        "file_type": "txt",
    }


def test_chunk_ids_are_deterministic() -> None:
    first = chunk_document(make_document(), chunk_size=4, chunk_overlap=1)
    second = chunk_document(make_document(), chunk_size=4, chunk_overlap=1)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]


def test_different_chunk_settings_change_chunk_ids() -> None:
    non_overlapping = chunk_document(make_document(), chunk_size=4)
    overlapping = chunk_document(make_document(), chunk_size=4, chunk_overlap=1)

    assert [chunk.id for chunk in non_overlapping] != [\n        chunk.id for chunk in overlapping\n    ]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "message"),
    [
        (0, 0, "chunk_size"),
        (-1, 0, "chunk_size"),
        (4, -1, "chunk_overlap"),
        (4, 4, "smaller than chunk_size"),
        (4, 5, "smaller than chunk_size"),
    ],
)
def test_invalid_chunk_settings_raise(
    chunk_size: int,
    chunk_overlap: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_document(
            make_document(),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_chunk_validates_offsets() -> None:
    with pytest.raises(ValueError, match="offsets"):
        Chunk(
            id="chunk-1",
            document_id="document-1",
            text="abc",
            metadata={"source": "notes.txt"},
            start_char=0,
            end_char=2,
        )


def test_chunk_is_immutable() -> None:
    chunk = chunk_document(make_document())[0]

    with pytest.raises(FrozenInstanceError):
        chunk.text = "changed"  # type: ignore[misc]
