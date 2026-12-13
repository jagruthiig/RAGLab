"""Environment-backed runtime settings for the RAGLab API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        value = default if raw is None else int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    upload_dir: Path = Path("data/uploads")
    experiment_dir: Path = Path("reports/experiments")
    trace_dir: Path | None = None
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_strategy: str = "bm25"
    top_k: int = 5
    enable_default_pipeline: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be between zero and chunk_size - 1")
        if self.retrieval_strategy != "bm25":
            raise ValueError("The built-in local pipeline currently supports only bm25")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")

    @classmethod
    def from_env(cls) -> RuntimeSettings:
        """Read RAGLab paths and chunking values from the process environment."""
        trace_value = os.getenv("RAGLAB_TRACE_DIR")
        return cls(
            upload_dir=Path(os.getenv("RAGLAB_UPLOAD_DIR", "data/uploads")),
            experiment_dir=Path(os.getenv("RAGLAB_EXPERIMENT_DIR", "reports/experiments")),
            trace_dir=Path(trace_value) if trace_value else None,
            chunk_size=_positive_int("RAGLAB_CHUNK_SIZE", 500),
            chunk_overlap=int(os.getenv("RAGLAB_CHUNK_OVERLAP", "50")),
            retrieval_strategy=os.getenv("RAGLAB_RETRIEVAL_STRATEGY", "bm25").casefold(),
            top_k=_positive_int("RAGLAB_TOP_K", 5),
            enable_default_pipeline=os.getenv("RAGLAB_ENABLE_DEFAULT_PIPELINE", "false").casefold()
            in {"1", "true", "yes", "on"},
        )
