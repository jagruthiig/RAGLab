"""Grounded question answering over retrieved document chunks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Protocol
from collections.abc import Mapping
from uuid import uuid4

from raglab.vector_store import SearchResult


class TextGenerator(Protocol):
    """Interface implemented by language-model providers."""

    def generate(self, prompt: str) -> str: ...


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
        generated = self.generator.generate(prompt).strip()
        stages.append(TraceStage('generation', (perf_counter() - stage_started) * 1000))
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
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI generation requires the optional openai package. "
                'Install it with pip install -e ".[generation]".'
            ) from exc

        self.model = model
        self.temperature = temperature
        self._client = OpenAI(api_key=api_key)

    def generate(self, prompt: str) -> str:
        """Send a grounded prompt and return the model's text response."""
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
        return content
