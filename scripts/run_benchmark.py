"""Run and save dense, BM25, hybrid, and reranked retrieval experiments."""

from dataclasses import replace
from pathlib import Path

from raglab.benchmark import (
    load_benchmark_cases,
    load_passage_benchmark_cases,
    load_source_benchmark_cases,
    validate_benchmark_dataset,
)
from raglab.bm25 import BM25Retriever
from raglab.chunking import chunk_document
from raglab.documents import load_directory
from raglab.embedding import SentenceTransformerEmbedder
from raglab.evaluation import evaluate_retriever_by_passage
from raglab.experiments import diagnose_experiment, run_experiment, save_experiment
from raglab.hybrid import HybridRetriever
from raglab.reranking import CrossEncoderReranker, RerankedRetriever
from raglab.retrieval import DenseRetriever


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "benchmark" / "documents"
CASES_FILE = ROOT / "data" / "benchmark" / "cases.json"
OUTPUT_DIR = ROOT / "reports" / "experiments"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main() -> None:
    documents = load_directory(DATA_DIR)
    validation = validate_benchmark_dataset(CASES_FILE, documents)
    print(
        f"Validated benchmark: {validation['case_count']} cases, "
        f"{validation['passage_judgment_count']} passage judgments, "
        f"splits={validation['split_counts']}"
    )
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, chunk_size=1000, chunk_overlap=0)
    ]
    cases = load_benchmark_cases(CASES_FILE, chunks)
    passage_cases = load_passage_benchmark_cases(CASES_FILE, documents)
    source_cases = load_source_benchmark_cases(CASES_FILE)

    embedder = SentenceTransformerEmbedder(model_name=EMBEDDING_MODEL)
    hybrid = HybridRetriever(DenseRetriever(embedder), BM25Retriever())
    reranked_hybrid = RerankedRetriever(
        hybrid,
        CrossEncoderReranker(model_name=RERANKER_MODEL),
        candidate_k=20,
    )
    retrievers = {
        "dense": DenseRetriever(embedder),
        "bm25": BM25Retriever(),
        "hybrid": HybridRetriever(DenseRetriever(embedder), BM25Retriever()),
        "hybrid_reranked": reranked_hybrid,
    }

    print(f"Benchmark: {len(documents)} documents, {len(cases)} queries")
    for name, retriever in retrievers.items():
        retriever.add_chunks(chunks)
        result = run_experiment(
            name,
            retriever,
            cases,
            ks=(1, 3, 5),
            config={
                "corpus_documents": len(documents),
                "corpus_chunks": len(chunks),
                "queries": len(cases),
                "top_k": 5,
                "candidate_k": 20 if name == "hybrid_reranked" else None,
                "embedding_model": EMBEDDING_MODEL if name in {
                    "dense", "hybrid", "hybrid_reranked"
                } else None,
                "reranker_model": RERANKER_MODEL if name == "hybrid_reranked" else None,
            },
        )
        passage_metrics = evaluate_retriever_by_passage(
            retriever, passage_cases, ks=(1, 3, 5), candidate_k=len(chunks)
        )
        result = replace(result, metrics={**result.metrics, **passage_metrics})
        result = diagnose_experiment(result, source_cases, passage_cases)
        saved_path = save_experiment(result, OUTPUT_DIR)
        print(f"\n{name}")
        for metric, value in result.metrics.items():
            print(f"  {metric}: {value:.4f}")
        print(f"  saved: {saved_path.relative_to(ROOT)}")
        failures = [
            item for item in result.query_results if item.missed_relevant_chunk_ids
        ]
        print(f"  queries with missed relevant chunks: {len(failures)}/{len(cases)}")


if __name__ == "__main__":
    main()
