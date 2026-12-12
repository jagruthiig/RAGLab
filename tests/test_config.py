"""Tests for RAGLab configuration."""

import pytest

from raglab.config import RAGSettings


def test_default_settings_are_valid() -> None:
    settings = RAGSettings()

    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50
    assert settings.retrieval_top_k == 5


def test_custom_settings_are_preserved() -> None:
    settings = RAGSettings(
        chunk_size=800,
        chunk_overlap=100,
        retrieval_top_k=10,
    )

    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100
    assert settings.retrieval_top_k == 10


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chunk_size": 0}, "chunk_size"),
        ({"chunk_overlap": -1}, "chunk_overlap"),
        ({"chunk_size": 100, "chunk_overlap": 100}, "chunk_overlap"),
        ({"retrieval_top_k": 0}, "retrieval_top_k"),
    ],
)
def test_invalid_settings_raise_value_error(
    kwargs: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RAGSettings(**kwargs)
