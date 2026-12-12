"""Run the local dense, BM25, and hybrid retrieval benchmark."""

from pathlib import Path

from raglab.benchmark import compare_retrievers, format_comparison, load_benchmark_cases
from raglab.bm25 import BM25Retriever
from raglab.chunking import chunk_document
from raglab.documents import load_directory
from raglab.embedding import SentenceTransformerEmbedder
from raglab.hybrid import HybridRetriever
from raglab.retrieval import DenseRetriever


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "benchmark" / "documents"
CASES_FILE = ROOT / "data" / "benchmark" / "cases.json"


def main() -> None:
    documents = load_directory(DATA_DIR)
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document, chunk_size=1000, chunk_overlap=0)
    ]
    cases = load_benchmark_cases(CASES_FILE, chunks)

    dense = DenseRetriever(SentenceTransformerEmbedder())
    keyword = BM25Retriever()
    hybrid = HybridRetriever(
        DenseRetriever(SentenceTransformerEmbedder()),
        BM25Retriever(),
    )
    retrievers = {
        "dense": dense,
        "bm25": keyword,
        "hybrid": hybrid,
    }

    results = compare_retrievers(retrievers, chunks, cases, ks=(1, 3, 5))
    print(f"Benchmark: {len(documents)} documents, {len(cases)} queries")
    print(format_comparison(results))


if __name__ == "__main__":
    main()
