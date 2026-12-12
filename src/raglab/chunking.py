"""Deterministic character-based chunking for normalized documents."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping

from raglab.documents import Document


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable passage linked to its source document and character offsets."""

    id: str
    document_id: str
    text: str
    metadata: Mapping[str, str]
    start_char: int
    end_char: int

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Chunk id cannot be empty")
        if not self.document_id.strip():
            raise ValueError("Chunk document_id cannot be empty")
        if not self.text:
            raise ValueError("Chunk text cannot be empty")
        if self.start_char < 0 or self.end_char <= self.start_char:
            raise ValueError("Chunk offsets must satisfy 0 <= start_char < end_char")
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Chunk offsets must match the chunk text length")


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """Split a document into deterministic, overlapping character windows.

    The final chunk may be shorter than chunk_size. Character offsets refer to
    positions in the normalized document text and use Python string indexing.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    step = chunk_size - chunk_overlap

    for start in range(0, len(document.text), step):
        end = min(start + chunk_size, len(document.text))
        chunk_text = document.text[start:end]
        digest_input = (
            f"{document.id}\0{start}\0{end}\0{chunk_text}"
        ).encode("utf-8")
        chunk_id = hashlib.sha256(digest_input).hexdigest()[:16]

        chunks.append(
            Chunk(
                id=chunk_id,
                document_id=document.id,
                text=chunk_text,
                metadata=dict(document.metadata),
                start_char=start,
                end_char=end,
            )
        )

    return chunks
