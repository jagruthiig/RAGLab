"""Build a usable local RAG pipeline from runtime settings."""

from __future__ import annotations

import re

from raglab.rag import RAGPipeline


class ExtractiveGenerator:
    """No-API baseline that returns the first retrieved evidence passage.

    This is deliberately extractive: it does not paraphrase, synthesize, or
    claim semantic understanding. It provides a working local smoke-test path.
    """

    _evidence_pattern = re.compile(
        r"\[(S\d+)\] Source: [^\n]*\n(.*?)(?=\n\n\[S\d+\] Source:|\Z)",
        re.DOTALL,
    )

    def generate(self, prompt: str) -> str:
        matches = self._evidence_pattern.findall(prompt)
        if not matches:
            return "[ABSTAIN] No usable evidence was supplied."
        label, passage = matches[0]
        passage = passage.strip()
        if not passage:
            return "[ABSTAIN] No usable evidence was supplied."
        return f"The retrieved documents contain this relevant passage: [{label}] {passage}"


def build_local_pipeline(*, top_k: int = 5) -> RAGPipeline:
    """Create a deterministic BM25 + extractive pipeline with no model downloads."""
    from raglab.bm25 import BM25Retriever

    return RAGPipeline(BM25Retriever(), ExtractiveGenerator(), top_k=top_k)


def build_configured_pipeline(settings) -> RAGPipeline:
    """Build the configured BM25 pipeline and optional generation provider."""
    from raglab.bm25 import BM25Retriever

    if settings.generator_provider == "extractive":
        generator = ExtractiveGenerator()
    elif settings.generator_provider == "openai":
        from raglab.rag import OpenAIChatGenerator

        generator = OpenAIChatGenerator(model=settings.openai_model, api_key=settings.openai_api_key)
    else:
        raise ValueError(f"Unsupported generator provider: {settings.generator_provider}")
    return RAGPipeline(BM25Retriever(), generator, top_k=settings.top_k)
