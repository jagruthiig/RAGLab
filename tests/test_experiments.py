"""Tests for experiment records and per-query failure analysis."""

import json

import pytest

from raglab.chunking import Chunk
from raglab.evaluation import EvaluationCase
from raglab.experiments import load_experiment_history, run_experiment, save_experiment
from raglab.vector_store import SearchResult


def make_chunk(chunk_id: str, source: str) -> Chunk:
    text = f"Evidence from {source}"
    return Chunk(
        id=chunk_id,
        document_id=f"doc-{source}",
        text=text,
        metadata={"source": source},
        start_char=0,
        end_char=len(text),
    )


class FakeRetriever:
    def __init__(self, chunks: list[Chunk], ranking: list[str]) -> None:
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.ranking = ranking

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        return [
            SearchResult(self.chunks[chunk_id], float(len(self.ranking) - rank))
            for rank, chunk_id in enumerate(self.ranking[:top_k])
        ]


def test_run_experiment_records_metrics_and_missed_chunks() -> None:
    chunks = [make_chunk("a", "a.md"), make_chunk("b", "b.md")]
    retriever = FakeRetriever(chunks, ["b", "a"])
    cases = [EvaluationCase("find a", {"a": 3, "b": 1})]

    result = run_experiment("bm25-baseline", retriever, cases, ks=(1, 2))

    assert result.name == "bm25-baseline"
    assert result.metrics["recall@1"] == 0.5
    assert result.metrics["recall@2"] == 1.0
    assert result.query_results[0].missed_relevant_chunk_ids == ()
    assert result.query_results[0].retrieved[0]["source"] == "b.md"
    assert result.metrics["mean_latency_ms"] >= 0


def test_run_experiment_identifies_retrieval_failure() -> None:
    chunks = [make_chunk("a", "a.md"), make_chunk("b", "b.md")]
    retriever = FakeRetriever(chunks, ["b"])
    cases = [EvaluationCase("find a", {"a": 3})]

    result = run_experiment("incomplete", retriever, cases, ks=(1,))

    assert result.query_results[0].missed_relevant_chunk_ids == ("a",)
    assert result.query_results[0].metrics["recall@1"] == 0.0


def test_save_and_load_experiment_history(tmp_path) -> None:
    chunks = [make_chunk("a", "a.md")]
    result = run_experiment(
        "test-run",
        FakeRetriever(chunks, ["a"]),
        [EvaluationCase("q", {"a": 1})],
        ks=(1,),
        config={"model": "fake-model", "top_k": 1},
    )

    saved_path = save_experiment(result, tmp_path)
    history = load_experiment_history(tmp_path)

    assert saved_path.exists()
    assert json.loads(saved_path.read_text(encoding="utf-8"))["run_id"] == result.run_id
    assert len(history) == 1
    assert history[0]["config"]["model"] == "fake-model"


def test_load_history_returns_empty_for_missing_directory(tmp_path) -> None:
    assert load_experiment_history(tmp_path / "missing") == []


def test_run_experiment_validates_inputs() -> None:
    with pytest.raises(ValueError, match="name"):
        run_experiment("", object(), [EvaluationCase("q", {"a": 1})])
    with pytest.raises(ValueError, match="unique"):
        run_experiment(
            "bad-ks",
            object(),
            [EvaluationCase("q", {"a": 1})],
            ks=(1, 1),
        )
