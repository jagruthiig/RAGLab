"""Tests for the no-paid-API local pipeline factory."""

from raglab.chunking import chunk_document
from raglab.documents import Document
from raglab.pipeline_factory import ExtractiveGenerator, build_local_pipeline


def test_extractive_generator_returns_first_evidence_with_citation():
    generator = ExtractiveGenerator()
    prompt = (
        "Question?\n\n[S1] Source: notes.md\nBM25 ranks documents using term statistics."
        "\n\n[S2] Source: other.md\nOther evidence."
    )
    answer = generator.generate(prompt)
    assert "[S1]" in answer
    assert "BM25 ranks documents" in answer


def test_extractive_generator_abstains_without_evidence():
    answer = ExtractiveGenerator().generate("No evidence here")
    assert answer.startswith("[ABSTAIN]")


def test_local_pipeline_retrieves_added_chunks():
    pipeline = build_local_pipeline()
    document = Document(
        "doc-1",
        "BM25 uses term frequency and inverse document frequency.",
        {"source": "notes.md"},
    )
    pipeline.retriever.add_chunks(chunk_document(document, chunk_size=100))
    response = pipeline.answer("How does BM25 work?")
    assert response.citations
    assert "BM25" in response.answer
    assert not response.abstained


def test_configured_pipeline_uses_separate_openai_provider_credential(monkeypatch):
    from types import SimpleNamespace

    import raglab.rag as rag_module
    from raglab.pipeline_factory import build_configured_pipeline

    captured = {}

    class FakeOpenAIChatGenerator:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(rag_module, "OpenAIChatGenerator", FakeOpenAIChatGenerator)
    settings = SimpleNamespace(
        generator_provider="openai",
        openai_model="test-model",
        openai_api_key="provider-secret",
        api_key="service-secret",
        top_k=7,
    )

    pipeline = build_configured_pipeline(settings)

    assert isinstance(pipeline.generator, FakeOpenAIChatGenerator)
    assert captured == {"model": "test-model", "api_key": "provider-secret"}
    assert pipeline.top_k == 7
