"""End-to-end generation benchmarks across named RAG pipeline configurations."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from raglab.answer_evaluation import AnswerReferenceCase, AnswerabilityCase, evaluate_rag_run
from raglab.rag import RAGPipeline, RAGResponse


def run_generation_benchmark(
    pipelines: Mapping[str, RAGPipeline],
    questions: Sequence[str],
    output_dir: str | Path,
    *,
    reference_cases: Sequence[AnswerReferenceCase] = (),
    answerability_cases: Sequence[AnswerabilityCase] | None = None,
    configurations: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Run identical questions through each pipeline and save answers and metrics."""
    if not pipelines:
        raise ValueError("pipelines cannot be empty")
    if any(not isinstance(name, str) or not name.strip() for name in pipelines):
        raise ValueError("pipeline names must be non-empty strings")
    if not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError("questions must contain non-empty strings")
    if len(set(questions)) != len(questions):
        raise ValueError("questions must be unique")
    if answerability_cases is not None:
        if list(questions) != [case.question for case in answerability_cases]:
            raise ValueError("questions must exactly match answerability case order")
    reference_questions = [case.question for case in reference_cases]
    if len(set(reference_questions)) != len(reference_questions):
        raise ValueError("reference questions must be unique")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    benchmark_id = uuid.uuid4().hex
    results: dict[str, object] = {}

    for name, pipeline in pipelines.items():
        answer = getattr(pipeline, "answer", None)
        if not callable(answer):
            raise TypeError(f"Pipeline '{name}' must provide answer()")
        responses: list[RAGResponse] = []
        for question in questions:
            response = answer(question)
            if not isinstance(response, RAGResponse):
                raise TypeError(f"Pipeline '{name}' returned a non-RAGResponse value")
            if response.question != question:
                raise ValueError(f"Pipeline '{name}' returned a response for a different question")
            responses.append(response)

        evaluation = evaluate_rag_run(
            responses,
            answerability_cases=answerability_cases,
            reference_cases=reference_cases,
        )
        usage = [response.generation_usage for response in responses]
        prompt_tokens = [item.prompt_tokens for item in usage if item and item.prompt_tokens is not None]
        completion_tokens = [
            item.completion_tokens for item in usage
            if item and item.completion_tokens is not None
        ]
        total_tokens = [item.total_tokens for item in usage if item and item.total_tokens is not None]
        costs = [
            item.estimated_cost_usd for item in usage
            if item and item.estimated_cost_usd is not None
        ]
        metrics = dict(evaluation.metrics)
        metrics.update({
            "responses_with_usage": float(sum(item is not None for item in usage)),
            "prompt_tokens_total": float(sum(prompt_tokens)),
            "completion_tokens_total": float(sum(completion_tokens)),
            "total_tokens_total": float(sum(total_tokens)),
            "estimated_generation_cost_usd": math.fsum(costs),
            "responses_with_cost": float(len(costs)),
        })

        per_query = []
        for response, evaluated in zip(responses, evaluation.per_query, strict=True):
            item = response.generation_usage
            per_query.append({
                **dict(evaluated),
                "answer": response.answer,
                "citations": [
                    {"label": c.label, "chunk_id": c.chunk_id, "source": c.source, "text": c.text}
                    for c in response.citations
                ],
                "usage": None if item is None else {
                    "provider": item.provider, "model": item.model,
                    "prompt_tokens": item.prompt_tokens,
                    "completion_tokens": item.completion_tokens,
                    "total_tokens": item.total_tokens,
                    "estimated_cost_usd": item.estimated_cost_usd,
                },
            })

        run_id = uuid.uuid4().hex
        abstention = evaluation.abstention
        record = {
            "benchmark_id": benchmark_id,
            "run_id": run_id,
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "configuration": dict((configurations or {}).get(name, {})),
            "question_count": len(questions),
            "metrics": metrics,
            "per_query": per_query,
            "abstention": None if abstention is None else {
                "true_positive": abstention.true_positive,
                "false_positive": abstention.false_positive,
                "false_negative": abstention.false_negative,
                "true_negative": abstention.true_negative,
                "accuracy": abstention.accuracy,
                "precision": abstention.abstention_precision,
                "recall": abstention.abstention_recall,
                "f1": abstention.abstention_f1,
                "false_answer_rate": abstention.false_answer_rate,
                "false_abstention_rate": abstention.false_abstention_rate,
            },
        }
        (output_path / f"{run_id}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        results[name] = {"run_id": run_id, "metrics": metrics, "question_count": len(questions)}

    return {
        "benchmark_id": benchmark_id,
        "questions": list(questions),
        "results": results,
        "interpretation_note": (
            "All configurations receive the same ordered questions. Reference-answer F1 is "
            "lexical, citation checks are structural, and abstention labels depend on model "
            "behavior; none proves semantic faithfulness. Hold corpus, generator, prompt, and "
            "runtime conditions constant for controlled comparisons. Runs are sequential."
        ),
    }
