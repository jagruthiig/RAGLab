"""Tests for cross-encoder reranking and the reranked retriever wrapper."""

import sys
import types

import pytest

from raglab.chunking import Chunk
from raglab.reranking import CrossEncoderReranker, RerankedRetriever
from raglab.vector_store import SearchResult


def make_result(chunk_id: str, text: str, score: float = 0.0) -> SearchResult:
    chunk = Chunk(
        id=chunk_id,
        document_id=f"doc-{chunk_id}",
        text=text,
        metadata={"source": f"{chunk_id}.md"},
        start_char=0,
        end_char=len(text),
    )
    return SearchResult(chunk, score)


class FakeCrossEncoderModel:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.pairs = []
        self.kwargs = {}

    def predict(self, pairs, **kwargs):
        self.pairs = pairs
        self.kwargs = kwargs
        return self.scores


def install_fake_sentence_transformers(monkeypatch, model) -> None:
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = lambda model_name, device=None: model
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_cross_encoder_reranks_by_score_and_keeps_stable_ties(monkeypatch) -> None:
    model = FakeCrossEncoderModel([0.2, 0.9, 0.9])
    install_fake_sentence_transformers(monkeypatch, model)
    reranker = CrossEncoderReranker()

    candidates = [
        make_result("a", "first passage", 10.0),
        make_result("b", "second passage", 0.1),
        make_result("c", "third passage", 0.5),
    ]
    results = reranker.rerank("question", candidates)

    assert [result.chunk.id for result in results] == ["b", "c", "a"]
    assert model.pairs == [
        ("question", "first passage"),
        ("question", "second passage"),
        ("question", "third passage"),
    ]
    assert results[0].score == 0.9


def test_cross_encoder_can_limit_output(monkeypatch) -> None:
    model = FakeCrossEncoderModel([0.1, 0.8])
    install_fake_sentence_transformers(monkeypatch, model)
    reranker = CrossEncoderReranker()

    results = reranker.rerank(
        "question",
        [make_result("a", "A"), make_result("b", "B")],
        top_k=1,
    )

    assert [result.chunk.id for result in results] == ["b"]


def test_cross_encoder_validates_score_count_and_finiteness(monkeypatch) -> None:
    model = FakeCrossEncoderModel([float("nan")])
    install_fake_sentence_transformers(monkeypatch, model)
    reranker = CrossEncoderReranker()

    with pytest.raises(ValueError, match="finite"):
        reranker.rerank("question", [make_result("a", "A")])

    model.scores = []
    with pytest.raises(ValueError, match="one score"):
        reranker.rerank("question", [make_result("a", "A")])


def test_cross_encoder_validates_inputs(monkeypatch) -> None:
    model = FakeCrossEncoderModel([])
    install_fake_sentence_transformers(monkeypatch, model)
    reranker = CrossEncoderReranker()

    with pytest.raises(ValueError, match="query"):
        reranker.rerank("", [])
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("question", [], top_k=0)
    assert reranker.rerank("question", []) == []


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.requested_k = None
        self.added_chunks = []

    def add_chunks(self, chunks):
        self.added_chunks.extend(chunks)

    def retrieve(self, query, *, top_k=5):
        self.requested_k = top_k
        return self.results[:top_k]


class ReverseReranker:
    def __init__(self):
        self.received = None

    def rerank(self, query, candidates, *, top_k=None):
        self.received = (query, list(candidates), top_k)
        return list(reversed(candidates))[:top_k]


def test_reranked_retriever_fetches_candidates_then_reranks() -> None:
    candidates = [
        make_result("a", "A"),
        make_result("b", "B"),
        make_result("c", "C"),
    ]
    base = FakeRetriever(candidates)
    reranker = ReverseReranker()
    retriever = RerankedRetriever(base, reranker, candidate_k=10)

    results = retriever.retrieve("question", top_k=2)

    assert base.requested_k == 10
    assert [result.chunk.id for result in results] == ["c", "b"]
    assert reranker.received[0] == "question"
    assert reranker.received[2] == 2


def test_reranked_retriever_delegates_indexing() -> None:
    base = FakeRetriever([])
    retriever = RerankedRetriever(base, ReverseReranker())
    chunk = make_result("a", "A").chunk

    retriever.add_chunks([chunk])

    assert base.added_chunks == [chunk]


def test_reranked_retriever_validates_candidate_k() -> None:
    with pytest.raises(ValueError, match="candidate_k"):
        RerankedRetriever(FakeRetriever([]), ReverseReranker(), candidate_k=0)


def test_reranked_retriever_trace_reports_candidate_and_rerank_work():
    candidates = [make_result("a", "A"), make_result("b", "B")]
    base = FakeRetriever(candidates)
    wrapper = RerankedRetriever(base, ReverseReranker(), candidate_k=4)

    results, details = wrapper.retrieve_with_trace("question", top_k=1)

    assert len(results) == 1
    assert details["candidate_k"] == 4
    assert details["candidate_count"] == 2
    assert details["reranked_count"] == 1
    assert details["first_stage_latency_ms"] >= 0
    assert details["reranking_latency_ms"] >= 0
