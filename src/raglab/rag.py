"""Grounded question answering over retrieved document chunks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Protocol
from uuid import uuid4

from raglab.vector_store import SearchResult


class TextGenerator(Protocol):
    """Interface implemented by language-model providers."""

    def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True, slots=True)
class GenerationUsage:
    """Provider-reported token usage and an optional locally estimated cost."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    provider: str | None = None
    model: str | None = None
    estimated_cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Generated text together with optional provider usage metadata."""

    text: str
    usage: GenerationUsage | None = None


@dataclass(frozen=True, slots=True)
class SourceCitation:
    """A source used to build the answer context."""

    label: str
    chunk_id: str
    source: str
    text: str


@dataclass(frozen=True, slots=True)
class TraceStage:
    name: str
    duration_ms: float
    status: Literal['success', 'skipped'] = 'success'
    details: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class PipelineTrace:
    trace_id: str
    stages: tuple[TraceStage, ...]


@dataclass(frozen=True, slots=True)
class RAGResponse:
    """Generated answer and the evidence supplied to the model."""

    question: str
    answer: str
    citations: tuple[SourceCitation, ...]
    retrieved: tuple[SearchResult, ...]
    abstained: bool
    latency_ms: float = 0.0
    trace: PipelineTrace | None = None
    generation_usage: GenerationUsage | None = None


class RAGPipeline:
    """Retrieve evidence and ask a text generator to answer from that evidence."""

    def __init__(
        self,
        retriever: object,
        generator: TextGenerator,
        *,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if min_score is not None and not isinstance(min_score, (int, float)):
            raise ValueError("min_score must be numeric or None")

        retrieve = getattr(retriever, "retrieve", None)
        if not callable(retrieve):
            raise TypeError("retriever must provide retrieve()")

        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.min_score = min_score

    def answer(self, question: str) -> RAGResponse:
        """Retrieve context, generate a grounded answer, and attach source labels."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        started = perf_counter()
        trace_id = uuid4().hex
        stages: list[TraceStage] = []

        stage_started = perf_counter()
        traced_retrieve = getattr(self.retriever, "retrieve_with_trace", None)
        if callable(traced_retrieve):
            results, retrieval_details = traced_retrieve(question, top_k=self.top_k)
        else:
            results = self.retriever.retrieve(question, top_k=self.top_k)
            retrieval_details = {"strategy": type(self.retriever).__name__}
        stages.append(TraceStage(
            "retrieval", (perf_counter() - stage_started) * 1000,
            details={"strategy": type(self.retriever).__name__,
                     "requested_top_k": self.top_k,
                     "returned_count": len(results),
                     **retrieval_details},
        ))

        stage_started = perf_counter()
        if self.min_score is not None:
            results = [result for result in results if result.score >= self.min_score]
        stages.append(TraceStage('score_filter', (perf_counter() - stage_started) * 1000))

        if not results:
            stages.append(TraceStage('prompt_construction', 0.0, 'skipped'))
            stages.append(TraceStage('generation', 0.0, 'skipped'))
            return RAGResponse(
                question=question,
                answer="I couldn't find relevant information in the provided documents.",
                citations=(), retrieved=(), abstained=True,
                latency_ms=(perf_counter() - started) * 1000,
                trace=PipelineTrace(trace_id, tuple(stages)),
            )

        stage_started = perf_counter()
        citations = tuple(
            SourceCitation(
                label=f'S{index}',
                chunk_id=result.chunk.id,
                source=result.chunk.metadata.get('source', 'unknown'),
                text=result.chunk.text,
            )
            for index, result in enumerate(results, start=1)
        )
        prompt = build_grounded_prompt(question, citations)
        stages.append(TraceStage('prompt_construction', (perf_counter() - stage_started) * 1000))

        stage_started = perf_counter()
        generate_with_usage = getattr(self.generator, "generate_with_usage", None)
        if callable(generate_with_usage):
            generation_result = generate_with_usage(prompt)
            if not isinstance(generation_result, GenerationResult):
                raise TypeError("generate_with_usage() must return GenerationResult")
            generated = generation_result.text.strip()
            generation_usage = generation_result.usage
        else:
            generated = self.generator.generate(prompt).strip()
            generation_usage = None
        generation_ms = (perf_counter() - stage_started) * 1000
        usage_details = (
            {
                "provider": generation_usage.provider,
                "model": generation_usage.model,
                "prompt_tokens": generation_usage.prompt_tokens,
                "completion_tokens": generation_usage.completion_tokens,
                "total_tokens": generation_usage.total_tokens,
                "estimated_cost_usd": generation_usage.estimated_cost_usd,
                "cost_available": generation_usage.estimated_cost_usd is not None,
            }
            if generation_usage is not None else {"usage_available": False}
        )
        stages.append(
            TraceStage(
                "generation", generation_ms,
                details={"generation_latency_ms": generation_ms, **usage_details},
            )
        )
        if not generated:
            raise ValueError('The text generator returned an empty answer')
        abstained = generated.startswith('[ABSTAIN]')
        answer = generated.removeprefix('[ABSTAIN]').strip() if abstained else generated
        if not answer:
            raise ValueError('The text generator returned an empty answer')

        return RAGResponse(
            question=question, answer=answer, citations=citations,
            retrieved=tuple(results), abstained=abstained,
            latency_ms=(perf_counter() - started) * 1000,
            trace=PipelineTrace(trace_id, tuple(stages)),
            generation_usage=generation_usage,
        )


def build_grounded_prompt(
    question: str,
    citations: Sequence[SourceCitation],
) -> str:
    """Build a prompt that limits answers to supplied evidence."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not citations:
        raise ValueError("at least one citation is required")

    context = "\n\n".join(
        f"[{citation.label}] Source: {citation.source}\n{citation.text}"
        for citation in citations
    )
    return (
        "You are answering a question using only the evidence below.\n"
        "Rules:\n"
        "- Use only facts supported by the supplied evidence.\n"
        "- If the evidence does not answer the question, begin your response "
        "with the exact marker [ABSTAIN], then briefly say the documents do not "
        "contain enough information. Do not use this marker for an answer "
        "supported by the evidence.\n"
        "- Cite supporting evidence inline using its exact label, such as [S1].\n"
        "- Do not invent sources, facts, or citation labels.\n"
        "- Be concise and distinguish evidence from uncertainty.\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Evidence:\n{context}\n\n"
        "Answer:"
    )


class OpenAIChatGenerator:
    """Generate answers through the OpenAI chat completions API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        input_cost_per_million_tokens: float | None = None,
        output_cost_per_million_tokens: float | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        for label, rate in (
            ("input_cost_per_million_tokens", input_cost_per_million_tokens),
            ("output_cost_per_million_tokens", output_cost_per_million_tokens),
        ):
            if rate is not None and (
                isinstance(rate, bool) or not isinstance(rate, (int, float))
                or not math.isfinite(rate) or rate < 0
            ):
                raise ValueError(f"{label} must be a non-negative number or None")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI generation requires the optional openai package. "
                'Install it with pip install -e ".[generation]".'
            ) from exc

        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.input_cost_per_million_tokens = input_cost_per_million_tokens
        self.output_cost_per_million_tokens = output_cost_per_million_tokens
        self._client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=2)

    def generate(self, prompt: str) -> str:
        """Send a grounded prompt and return only the generated text."""
        return self.generate_with_usage(prompt).text

    def generate_with_usage(self, prompt: str) -> GenerationResult:
        """Generate text and retain token counts reported by the provider."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The model returned no text content")

        raw_usage = getattr(response, "usage", None)
        prompt_tokens = getattr(raw_usage, "prompt_tokens", None)
        completion_tokens = getattr(raw_usage, "completion_tokens", None)
        total_tokens = getattr(raw_usage, "total_tokens", None)
        if (
            total_tokens is None
            and prompt_tokens is not None
            and completion_tokens is not None
        ):
            total_tokens = prompt_tokens + completion_tokens
        token_values = (prompt_tokens, completion_tokens, total_tokens)
        if any(
            value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            )
            for value in token_values
        ):
            raise ValueError("The provider returned invalid token usage")
        estimated_cost = None
        if (
            prompt_tokens is not None
            and completion_tokens is not None
            and self.input_cost_per_million_tokens is not None
            and self.output_cost_per_million_tokens is not None
        ):
            estimated_cost = (
                prompt_tokens * self.input_cost_per_million_tokens
                + completion_tokens * self.output_cost_per_million_tokens
            ) / 1_000_000
        usage = (
            GenerationUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                provider="openai",
                model=self.model,
                estimated_cost_usd=estimated_cost,
            )
            if raw_usage is not None else None
        )
        return GenerationResult(text=content, usage=usage)
