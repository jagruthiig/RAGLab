"""Tests for end-to-end generation benchmarking."""

import json

import pytest

from raglab.answer_evaluation import AnswerabilityCase, AnswerReferenceCase
from raglab.generation_benchmark import run_generation_benchmark
from raglab.rag import RAGResponse, SourceCitation


class FakePipeline:
    def __init__(self, latency=12.0):
        self.latency = latency
        self.calls = []

    def answer(self, question):
        self.calls.append(question)
        return RAGResponse(
            question=question,
            answer="BM25 uses term frequency [S1].",
            citations=(SourceCitation("S1", "chunk-1", "notes.md", "BM25 uses term frequency."),),
            retrieved=(),
            abstained=False,
            latency_ms=self.latency,
        )


def test_benchmark_runs_same_questions_and_persists_each_configuration(tmp_path):
    questions = ["What does BM25 use?", "What is IDF?"]
    bm25, hybrid = FakePipeline(), FakePipeline(latency=8.0)
    result = run_generation_benchmark(
        {"bm25": bm25, "hybrid": hybrid}, questions, tmp_path,
        reference_cases=[AnswerReferenceCase(questions[0], "BM25 uses term frequency")],
        configurations={"bm25": {"strategy": "bm25"}, "hybrid": {"strategy": "hybrid"}},
    )
    assert bm25.calls == hybrid.calls == questions
    assert set(result["results"]) == {"bm25", "hybrid"}
    assert result["results"]["bm25"]["metrics"]["mean_latency_ms"] == 12.0
    assert result["results"]["hybrid"]["metrics"]["mean_latency_ms"] == 8.0
    record = json.loads((tmp_path / f"{result['results']['bm25']['run_id']}.json").read_text())
    assert record["configuration"] == {"strategy": "bm25"}
    assert record["per_query"][0]["citations"][0]["chunk_id"] == "chunk-1"
    assert "answer_relevance_f1_mean" in record["metrics"]


def test_benchmark_evaluates_abstention_when_question_order_matches(tmp_path):
    questions = ["Can the docs answer this?", "Who founded the company?"]
    class AbstainingPipeline:
        def answer(self, question):
            return RAGResponse(
                question=question, answer="No evidence.", citations=(), retrieved=(),
                abstained=question == questions[1], latency_ms=2.0,
            )
    labels = [AnswerabilityCase(questions[0], True), AnswerabilityCase(questions[1], False)]
    result = run_generation_benchmark(
        {"test": AbstainingPipeline()}, questions, tmp_path, answerability_cases=labels
    )
    assert result["results"]["test"]["metrics"]["abstention_f1"] == 1.0
    assert result["results"]["test"]["metrics"]["false_answer_rate"] == 0.0


def test_benchmark_requires_answerability_order_to_match(tmp_path):
    with pytest.raises(ValueError, match="exactly match"):
        run_generation_benchmark(
            {"test": FakePipeline()}, ["Different question?"], tmp_path,
            answerability_cases=[AnswerabilityCase("Expected question?", True)],
        )


def test_benchmark_rejects_empty_pipelines_and_duplicate_questions(tmp_path):
    with pytest.raises(ValueError, match="pipelines"):
        run_generation_benchmark({}, ["Question?"], tmp_path)
    with pytest.raises(ValueError, match="unique"):
        run_generation_benchmark(
            {"test": FakePipeline()}, ["Question?", "Question?"], tmp_path
        )


def test_benchmark_rejects_non_pipeline_response(tmp_path):
    class InvalidPipeline:
        def answer(self, question):
            return "not a response"
    with pytest.raises(TypeError, match="non-RAGResponse"):
        run_generation_benchmark({"invalid": InvalidPipeline()}, ["Question?"], tmp_path)



def test_benchmark_aggregates_provider_usage_and_estimated_cost(tmp_path):
    from raglab.rag import GenerationUsage

    class UsagePipeline(FakePipeline):
        def answer(self, question):
            response = super().answer(question)
            return RAGResponse(
                question=response.question,
                answer=response.answer,
                citations=response.citations,
                retrieved=response.retrieved,
                abstained=response.abstained,
                latency_ms=response.latency_ms,
                generation_usage=GenerationUsage(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                    provider="test",
                    model="fake-model",
                    estimated_cost_usd=0.001,
                ),
            )

    result = run_generation_benchmark(
        {"with_usage": UsagePipeline()},
        ["Question one?", "Question two?"],
        tmp_path,
    )
    metrics = result["results"]["with_usage"]["metrics"]
    assert metrics["prompt_tokens_total"] == 200.0
    assert metrics["completion_tokens_total"] == 40.0
    assert metrics["total_tokens_total"] == 240.0
    assert metrics["estimated_generation_cost_usd"] == pytest.approx(0.002)
    assert metrics["responses_with_cost"] == 2.0
