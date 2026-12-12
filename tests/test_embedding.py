"""Tests for the local Sentence Transformers adapter."""

import sys
from types import ModuleType

import pytest

from raglab.embedding import SentenceTransformerEmbedder


class FakeSentenceTransformer:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def encode(self, texts: list[str], **kwargs: object) -> list[list[float]]:
        self.calls.append((texts, kwargs))
        return [[3.0, 4.0] for _ in texts]


def install_fake_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> list[FakeSentenceTransformer]:
    instances: list[FakeSentenceTransformer] = []

    def factory(model_name: str, device: str | None = None) -> FakeSentenceTransformer:
        instance = FakeSentenceTransformer(model_name, device)
        instances.append(instance)
        return instance

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return instances


def test_embedder_loads_model_and_returns_float_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances = install_fake_sentence_transformers(monkeypatch)
    embedder = SentenceTransformerEmbedder("test-model", device="cpu", batch_size=8)

    vectors = embedder.embed(["hello", "world"])

    assert instances[0].model_name == "test-model"
    assert instances[0].device == "cpu"
    assert vectors == [[3.0, 4.0], [3.0, 4.0]]
    assert instances[0].calls[0][1]["batch_size"] == 8
    assert instances[0].calls[0][1]["normalize_embeddings"] is True


def test_empty_input_does_not_call_model(monkeypatch: pytest.MonkeyPatch) -> None:
    instances = install_fake_sentence_transformers(monkeypatch)
    embedder = SentenceTransformerEmbedder()

    assert embedder.embed([]) == []
    assert instances[0].calls == []


def test_empty_text_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_sentence_transformers(monkeypatch)
    embedder = SentenceTransformerEmbedder()

    with pytest.raises(ValueError, match="non-empty strings"):
        embedder.embed(["valid", " "])


def test_batch_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        SentenceTransformerEmbedder(batch_size=0)
