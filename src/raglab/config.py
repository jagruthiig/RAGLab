"""Validated configuration for RAGLab's core pipeline settings."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RAGSettings:
    """Configuration values shared by early RAG pipeline components.

    These defaults are starting points, not universally optimal values.
    Experiments will later make it possible to compare alternative settings.
    """

    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_top_k: int = 5

    def __post_init__(self) -> None:
        """Reject invalid settings early, before a pipeline is executed."""
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        if self.retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be greater than 0")
