"""Tests for grounded RAG question answering."""

import pytest

from raglab.chunking import Chunk
from raglab.rag import RAGPipeline, SourceCitation, build_grounded_prompt
from raglab.vector_store import SearchResult


def make_result(chunk_id: str, source: str, text: str, score: float = 0.8):
    chunk = Chunk(
        id=chunk_id,
        document_id=f"doc-{chunk_id}",
        text=text,
        metadata={"source": source},
        start_char=0,
        end_char=len(text),
    )
    return SearchResult(chunk, score)


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.requested_top_k = None

    def retrieve(self, query: str, *, top_k: int = 5):
        self.requested_top_k = top_k
        return self.results[:top_k]


class FakeGenerator:
    def __init__(self, answer: str = "BM25 uses term frequency [S1]."):
        self.answer_text = answer
        self.prompt = None

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return self.answer_text


def test_rag_pipeline_builds_context_and_returns_source_citations() -> None:
    retriever = FakeRetriever(
        [make_result("chunk-1", "bm25.md", "BM25 uses term frequency.")]
    )
    generator = FakeGenerator()

    response = RAGPipeline(retriever, generator, top_k=3).answer(
        "How does BM25 work?"
    )

    assert response.answer == "BM25 uses term frequency [S1]."
    assert response.citations == (
        SourceCitation("S1", "chunk-1", "bm25.md", "BM25 uses term frequency."),
    )
    assert response.abstained is False
    assert "[S1]" in generator.prompt
    assert "Use only facts supported" in generator.prompt
    assert retriever.requested_top_k == 3


def test_rag_pipeline_abstains_when_no_evidence_is_retrieved() -> None:
    generator = FakeGenerator()
    response = RAGPipeline(FakeRetriever([]), generator).answer("Unknown?")

    assert response.abstained is True
    assert response.citations == ()
    assert generator.prompt is None


def test_rag_pipeline_can_filter_low_scoring_results() -> None:
    results = [
        make_result("weak", "weak.md", "Weak match", score=0.1),
        make_result("strong", "strong.md", "Strong match", score=0.9),
    ]
    response = RAGPipeline(
        FakeRetriever(results),
        FakeGenerator(),
        min_score=0.5,
    ).answer("question")

    assert [citation.chunk_id for citation in response.citations] == ["strong"]


def test_rag_pipeline_validates_question_and_generator_output() -> None:
    pipeline = RAGPipeline(
        FakeRetriever([make_result("a", "a.md", "Evidence")]),
        FakeGenerator(" "),
    )
    with pytest.raises(ValueError, match="question"):
        pipeline.answer(" ")
    with pytest.raises(ValueError, match="empty answer"):
        pipeline.answer("question")


def test_prompt_requires_question_and_evidence() -> None:
    citation = SourceCitation("S1", "a", "a.md", "evidence")
    with pytest.raises(ValueError, match="question"):
        build_grounded_prompt("", [citation])
    with pytest.raises(ValueError, match="citation"):
        build_grounded_prompt("question", [])


def test_openai_generator_import_is_lazy(monkeypatch) -> None:
    import sys
    import types

    class FakeOpenAI:
        def __init__(self, api_key=None, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=lambda **kwargs: types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                message=types.SimpleNamespace(content="Generated [S1].")
                            )
                        ]
                    )
                )
            )

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", module)

    from raglab.rag import OpenAIChatGenerator

    generator = OpenAIChatGenerator(api_key="test-key")
    assert generator.generate("prompt") == "Generated [S1]."


def test_rag_pipeline_marks_explicit_generator_abstention():
    retriever = FakeRetriever(
        [make_result("chunk-1", "bm25.md", "BM25 uses term frequency.")]
    )
    generator = FakeGenerator("[ABSTAIN] The documents do not contain enough information.")

    response = RAGPipeline(retriever, generator).answer("Who founded the company?")

    assert response.abstained is True
    assert response.answer == "The documents do not contain enough information."
    assert "[ABSTAIN]" in generator.prompt


def test_rag_pipeline_keeps_supported_answer_non_abstained():
    retriever = FakeRetriever(
        [make_result("chunk-1", "bm25.md", "BM25 uses term frequency.")]
    )
    generator = FakeGenerator("BM25 uses term frequency [S1].")

    response = RAGPipeline(retriever, generator).answer("How does BM25 work?")

    assert response.abstained is False
    assert response.answer == "BM25 uses term frequency [S1]."


def test_rag_pipeline_records_non_negative_end_to_end_latency():
    retriever = FakeRetriever(
        [make_result("chunk-1", "bm25.md", "BM25 uses term frequency.")]
    )
    response = RAGPipeline(retriever, FakeGenerator("Supported answer [S1].")).answer(
        "How does BM25 work?"
    )

    assert response.latency_ms >= 0


def test_rag_pipeline_records_latency_when_no_evidence_is_found():
    response = RAGPipeline(FakeRetriever([]), FakeGenerator("unused")).answer(
        "Question without evidence?"
    )

    assert response.abstained is True
    assert response.latency_ms >= 0


def test_pipeline_trace_records_successful_stages():
    response = RAGPipeline(
        FakeRetriever([make_result("c1", "notes.md", "RAG combines retrieval and generation.")]),
        FakeGenerator(),
    ).answer("What is RAG?")
    assert response.trace is not None
    assert len(response.trace.trace_id) == 32
    assert [stage.name for stage in response.trace.stages] == [
        "retrieval", "score_filter", "prompt_construction", "generation"
    ]
    assert all(stage.duration_ms >= 0 for stage in response.trace.stages)


def test_pipeline_trace_marks_skipped_stages_when_no_evidence():
    response = RAGPipeline(FakeRetriever([]), FakeGenerator()).answer("Unknown?")
    assert response.trace is not None
    assert [stage.status for stage in response.trace.stages] == [
        "success", "success", "skipped", "skipped"
    ]


def test_pipeline_trace_preserves_retriever_execution_details():
    class TracedRetriever(FakeRetriever):
        def retrieve_with_trace(self, query, *, top_k=5):
            return self.retrieve(query, top_k=top_k), {
                "query_embedding_ms": 1.25,
                "index_size": 12,
                "returned_count": 1,
            }

    pipeline = RAGPipeline(
        TracedRetriever([make_result("c1", "notes.md", "RAG combines retrieval and generation.")]),
        FakeGenerator(),
    )
    response = pipeline.answer("What does RAG combine?")
    retrieval_stage = response.trace.stages[0]

    assert retrieval_stage.details["query_embedding_ms"] == 1.25
    assert retrieval_stage.details["index_size"] == 12
    assert retrieval_stage.details["returned_count"] == 1


def test_pipeline_captures_generator_usage_in_response_and_trace():
    from raglab.rag import GenerationResult, GenerationUsage

    class UsageGenerator:
        def generate(self, prompt):
            return "Generated answer [S1]."

        def generate_with_usage(self, prompt):
            return GenerationResult(
                text="Generated answer [S1].",
                usage=GenerationUsage(
                    prompt_tokens=120,
                    completion_tokens=18,
                    total_tokens=138,
                    provider="openai",
                    model="test-model",
                    estimated_cost_usd=0.000042,
                ),
            )

    response = RAGPipeline(
        FakeRetriever([make_result("c1", "notes.md", "Evidence.")]),
        UsageGenerator(),
    ).answer("Question?")

    assert response.generation_usage.prompt_tokens == 120
    assert response.generation_usage.total_tokens == 138
    generation_stage = response.trace.stages[-1]
    assert generation_stage.name == "generation"
    assert generation_stage.details["prompt_tokens"] == 120
    assert generation_stage.details["estimated_cost_usd"] == 0.000042


def test_openai_generator_returns_provider_usage_and_estimated_cost(monkeypatch):
    import sys
    import types

    class FakeOpenAI:
        def __init__(self, api_key=None, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=lambda **kwargs: types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                message=types.SimpleNamespace(content="Generated [S1].")
                            )
                        ],
                        usage=types.SimpleNamespace(
                            prompt_tokens=1000,
                            completion_tokens=200,
                            total_tokens=1200,
                        ),
                    )
                )
            )

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", module)

    from raglab.rag import OpenAIChatGenerator

    generator = OpenAIChatGenerator(
        model="test-model",
        api_key="test-key",
        input_cost_per_million_tokens=0.15,
        output_cost_per_million_tokens=0.60,
    )
    result = generator.generate_with_usage("prompt")
    assert result.text == "Generated [S1]."
    assert result.usage.prompt_tokens == 1000
    assert result.usage.completion_tokens == 200
    assert result.usage.total_tokens == 1200
    assert result.usage.estimated_cost_usd == 0.00027


def test_openai_generator_leaves_cost_unavailable_without_configured_rates(monkeypatch):
    import sys
    import types

    class FakeOpenAI:
        def __init__(self, api_key=None, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=lambda **kwargs: types.SimpleNamespace(
                        choices=[
                            types.SimpleNamespace(
                                message=types.SimpleNamespace(content="Answer.")
                            )
                        ],
                        usage=types.SimpleNamespace(
                            prompt_tokens=10,
                            completion_tokens=5,
                            total_tokens=15,
                        ),
                    )
                )
            )

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", module)

    from raglab.rag import OpenAIChatGenerator

    usage = OpenAIChatGenerator(api_key="test").generate_with_usage("prompt").usage
    assert usage.prompt_tokens == 10
    assert usage.estimated_cost_usd is None


@pytest.mark.parametrize("rate", [-0.01, float("nan"), float("inf"), True])
def test_openai_generator_rejects_invalid_pricing_rates(monkeypatch, rate):
    import sys
    import types

    module = types.ModuleType("openai")
    module.OpenAI = lambda api_key=None: object()
    monkeypatch.setitem(sys.modules, "openai", module)

    from raglab.rag import OpenAIChatGenerator

    with pytest.raises(ValueError, match="input_cost_per_million_tokens"):
        OpenAIChatGenerator(input_cost_per_million_tokens=rate)
