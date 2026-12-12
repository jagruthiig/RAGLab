"""Run controlled retrieval ablations over chunking and ranking parameters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from raglab.benchmark import (
    load_benchmark_cases,
    load_passage_benchmark_cases,
    load_source_benchmark_cases,
)
from raglab.bm25 import BM25Retriever
from raglab.chunking import Chunk, chunk_document
from raglab.documents import Document
from raglab.evaluation import (
    evaluate_retriever_by_passage,
    evaluate_retriever_by_source,
)
from raglab.experiments import (
    ExperimentResult,
    diagnose_experiment,
    run_experiment,
    save_experiment,
)
from raglab.hybrid import HybridRetriever
from raglab.reranking import CrossEncoderReranker, RerankedRetriever
from raglab.retrieval import DenseRetriever


def run_chunking_ablation(
    documents: Sequence[Document],
    cases_path: str | Path,
    output_dir: str | Path,
    *,
    chunk_sizes: Sequence[int],
    chunk_overlaps: Sequence[int],
    strategy: str = "bm25",
    top_k: int = 5,
    rrf_constants: Sequence[int] = (60,),
    rerank: bool = False,
    candidate_ks: Sequence[int] = (20,),
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> list[ExperimentResult]:
    """Run a bounded Cartesian experiment matrix and save every configuration.

    Each run uses the same documents and benchmark questions. Only the
    parameters represented by the matrix vary between runs.
    """
    if not documents:
        raise ValueError("documents cannot be empty")
    if strategy not in {"bm25", "dense", "hybrid"}:
        raise ValueError("strategy must be bm25, dense, or hybrid")
    if not chunk_sizes or not chunk_overlaps or not rrf_constants or not candidate_ks:
        raise ValueError("all ablation parameter lists must be non-empty")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    effective_rrf_constants = rrf_constants if strategy == "hybrid" else (rrf_constants[0],)
    effective_candidate_ks = candidate_ks if rerank else (candidate_ks[0],)
    variants: list[tuple[int, int, int, int]] = []
    for size in chunk_sizes:
        for overlap in chunk_overlaps:
            if (
                not isinstance(size, int) or isinstance(size, bool) or size <= 0
                or not isinstance(overlap, int) or isinstance(overlap, bool)
                or overlap < 0 or overlap >= size
            ):
                raise ValueError("each overlap must be non-negative and smaller than chunk size")
            for rrf_k in effective_rrf_constants:
                if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k <= 0:
                    raise ValueError("RRF constants must be positive integers")
                for candidate_k in effective_candidate_ks:
                    if (
                        not isinstance(candidate_k, int) or isinstance(candidate_k, bool)
                        or candidate_k <= 0
                    ):
                        raise ValueError("candidate_k values must be positive integers")
                    variants.append((size, overlap, rrf_k, candidate_k))
    if len(variants) > 40:
        raise ValueError("ablation matrix is limited to 40 configurations")

    embedder = None
    reranker = None
    if strategy in {"dense", "hybrid"}:
        from raglab.embedding import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(model_name=embedding_model)
    if rerank:
        reranker = CrossEncoderReranker(model_name=reranker_model)

    source_cases = load_source_benchmark_cases(cases_path)
    passage_cases = load_passage_benchmark_cases(cases_path, documents)
    results: list[ExperimentResult] = []
    for size, overlap, rrf_k, candidate_k in variants:
        chunks: list[Chunk] = [
            chunk
            for document in documents
            for chunk in chunk_document(
                document, chunk_size=size, chunk_overlap=overlap
            )
        ]
        # Chunk IDs depend on chunk size and overlap, so relevance labels
        # must be remapped for every configuration rather than reused.
        cases = load_benchmark_cases(cases_path, chunks)

        if strategy == "bm25":
            retriever = BM25Retriever()
        elif strategy == "dense":
            assert embedder is not None
            retriever = DenseRetriever(embedder)
        else:
            assert embedder is not None
            retriever = HybridRetriever(
                DenseRetriever(embedder), BM25Retriever(), rrf_k=rrf_k
            )

        if rerank:
            assert reranker is not None
            retriever = RerankedRetriever(
                retriever, reranker, candidate_k=candidate_k
            )

        retriever.add_chunks(chunks)
        config = {
            "strategy": strategy,
            "chunk_size": size,
            "chunk_overlap": overlap,
            "rrf_k": rrf_k if strategy == "hybrid" else None,
            "rerank": rerank,
            "candidate_k": candidate_k if rerank else None,
            "top_k": top_k,
            "embedding_model": embedding_model if strategy in {"dense", "hybrid"} else None,
            "reranker_model": reranker_model if rerank else None,
        }
        name = f"{strategy}_size{size}_overlap{overlap}"
        if strategy == "hybrid":
            name += f"_rrf{rrf_k}"
        if rerank:
            name += f"_candidate{candidate_k}"
        result = run_experiment(
            name, retriever, cases, ks=tuple(sorted({1, 3, top_k})), config=config
        )
        source_metrics = evaluate_retriever_by_source(
            retriever,
            source_cases,
            ks=tuple(sorted({1, 3, top_k})),
            candidate_k=len(chunks),
        )
        passage_metrics = evaluate_retriever_by_passage(
            retriever,
            passage_cases,
            ks=tuple(sorted({1, 3, top_k})),
            candidate_k=len(chunks),
        )
        result = replace(
            result,
            metrics={**result.metrics, **source_metrics, **passage_metrics},
        )
        result = diagnose_experiment(result, source_cases, passage_cases)
        save_experiment(result, output_dir)
        results.append(result)

    return results
