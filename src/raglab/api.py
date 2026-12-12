"""HTTP API for document Q&A, retrieval configuration, and benchmark experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from raglab.chunking import chunk_document
from raglab.documents import load_directory, load_text_file
from raglab.rag import RAGPipeline
from raglab.retrieval import DenseRetriever

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_SUFFIXES = {".txt", ".md"}
ROOT = Path(__file__).resolve().parents[2]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class RetrievalConfigRequest(BaseModel):
    strategy: Literal["bm25", "dense", "hybrid"]
    top_k: int = Field(default=5, ge=1, le=100)
    rerank: bool = False
    candidate_k: int = Field(default=20, ge=1, le=200)


class ExperimentRequest(BaseModel):
    strategies: list[Literal["bm25", "dense", "hybrid"]] = Field(
        default_factory=lambda: ["bm25", "dense", "hybrid"], min_length=1
    )
    top_k: int = Field(default=5, ge=1, le=100)
    rerank_hybrid: bool = False


class CitationOutput(BaseModel):
    label: str
    chunk_id: str
    source: str
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[CitationOutput]


class UploadResponse(BaseModel):
    filename: str
    document_id: str
    chunks_added: int


class HealthResponse(BaseModel):
    status: str
    pipeline_configured: bool
    indexed_documents: int


def _build_retriever(strategy: str, *, rerank: bool = False, candidate_k: int = 20):
    """Create a fresh retrieval stack. Dense models load only when requested."""
    from raglab.bm25 import BM25Retriever
    from raglab.hybrid import HybridRetriever

    if strategy == "bm25":
        retriever = BM25Retriever()
    else:
        from raglab.embedding import SentenceTransformerEmbedder

        dense = DenseRetriever(SentenceTransformerEmbedder())
        retriever = dense if strategy == "dense" else HybridRetriever(dense, BM25Retriever())

    if rerank:
        from raglab.reranking import CrossEncoderReranker, RerankedRetriever

        retriever = RerankedRetriever(
            retriever, CrossEncoderReranker(), candidate_k=candidate_k
        )
    return retriever


def create_app(
    pipeline: RAGPipeline | None = None,
    *,
    upload_dir: str | Path = "data/uploads",
    experiment_dir: str | Path = "reports/experiments",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> FastAPI:
    """Create an API around a configured pipeline and a rebuildable in-memory corpus."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    app = FastAPI(title="RAGLab API", version="0.2.0")
    app.state.pipeline = pipeline
    app.state.upload_dir = Path(upload_dir)
    app.state.experiment_dir = Path(experiment_dir)
    app.state.chunk_size = chunk_size
    app.state.chunk_overlap = chunk_overlap
    app.state.documents = {}
    app.state.chunks = []
    app.state.retrieval_config = {
        "strategy": "custom",
        "top_k": pipeline.top_k if pipeline else 5,
        "rerank": False,
        "candidate_k": 20,
    }

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            pipeline_configured=app.state.pipeline is not None,
            indexed_documents=len(app.state.documents),
        )

    @app.get("/documents", response_model=list[UploadResponse])
    def list_documents() -> list[UploadResponse]:
        return list(app.state.documents.values())

    @app.post("/documents/upload", response_model=UploadResponse, status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
        active: RAGPipeline | None = app.state.pipeline
        if active is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is not configured.")
        original_name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(original_name).suffix.lower()
        if not original_name or suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=415, detail="Only .txt and .md files are supported.")
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 5 MB upload limit.")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400, detail="File must contain valid UTF-8 text."
            ) from exc

        app.state.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = app.state.upload_dir / f"{uuid4().hex}{suffix}"
        stored_path.write_bytes(content)
        try:
            document = load_text_file(stored_path, source=original_name)
            if document.id in app.state.documents:
                raise HTTPException(status_code=409, detail="This document was already uploaded.")
            chunks = chunk_document(
                document, chunk_size=app.state.chunk_size,
                chunk_overlap=app.state.chunk_overlap,
            )
            active.retriever.add_chunks(chunks)
        except HTTPException:
            stored_path.unlink(missing_ok=True)
            raise
        except (OSError, UnicodeError, ValueError) as exc:
            stored_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        app.state.chunks.extend(chunks)
        result = UploadResponse(
            filename=original_name, document_id=document.id, chunks_added=len(chunks)
        )
        app.state.documents[document.id] = result
        return result

    @app.post("/query", response_model=QueryResponse)
    def query_documents(request: QueryRequest) -> QueryResponse:
        active: RAGPipeline | None = app.state.pipeline
        if active is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is not configured.")
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="question must not be blank.")
        if not app.state.documents:
            raise HTTPException(status_code=409, detail="Upload at least one document first.")
        try:
            response = active.answer(request.question)
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Retrieval or generation failed.") from exc
        return QueryResponse(
            question=response.question, answer=response.answer, abstained=response.abstained,
            citations=[
                CitationOutput(label=c.label, chunk_id=c.chunk_id, source=c.source, text=c.text)
                for c in response.citations
            ],
        )

    @app.get("/retrieval/config")
    def get_retrieval_config() -> dict[str, object]:
        return dict(app.state.retrieval_config)

    @app.put("/retrieval/config")
    def update_retrieval_config(request: RetrievalConfigRequest) -> dict[str, object]:
        active: RAGPipeline | None = app.state.pipeline
        if active is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is not configured.")
        try:
            retriever = _build_retriever(
                request.strategy, rerank=request.rerank, candidate_k=request.candidate_k
            )
            if app.state.chunks:
                retriever.add_chunks(app.state.chunks)
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Could not build retrieval index.") from exc
        active.retriever = retriever
        active.top_k = request.top_k
        app.state.retrieval_config = (
            request.model_dump() if hasattr(request, "model_dump") else request.dict()
        )
        return dict(app.state.retrieval_config)

    @app.post("/experiments/run")
    def run_benchmark(request: ExperimentRequest) -> dict[str, object]:
        """Run selected retrieval methods against the project's fixed benchmark."""
        from raglab.benchmark import load_benchmark_cases
        from raglab.chunking import chunk_document
        from raglab.experiments import run_experiment, save_experiment

        data_dir = ROOT / "data" / "benchmark" / "documents"
        cases_path = ROOT / "data" / "benchmark" / "cases.json"
        if not data_dir.exists() or not cases_path.exists():
            raise HTTPException(status_code=500, detail="Benchmark dataset is missing.")
        try:
            documents = load_directory(data_dir)
            chunks = [
                chunk for document in documents
                for chunk in chunk_document(document, chunk_size=1000, chunk_overlap=0)
            ]
            cases = load_benchmark_cases(cases_path, chunks)
            results = {}
            for strategy in dict.fromkeys(request.strategies):
                retriever = _build_retriever(
                    strategy, rerank=request.rerank_hybrid and strategy == "hybrid"
                )
                retriever.add_chunks(chunks)
                result = run_experiment(
                    strategy if not (request.rerank_hybrid and strategy == "hybrid")
                    else "hybrid_reranked",
                    retriever, cases, ks=tuple(sorted({1, 3, request.top_k})),
                    config={"strategy": strategy, "top_k": request.top_k,
                            "rerank": request.rerank_hybrid and strategy == "hybrid"},
                )
                save_experiment(result, app.state.experiment_dir)
                results[result.name] = {"run_id": result.run_id, "metrics": dict(result.metrics),
                                        "queries": len(result.query_results)}
            return {"benchmark_documents": len(documents), "benchmark_queries": len(cases),
                    "results": results}
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Benchmark execution failed.") from exc

    @app.get("/experiments/history")
    def experiment_history() -> list[dict[str, object]]:
        from raglab.experiments import load_experiment_history

        return load_experiment_history(app.state.experiment_dir)

    return app


app = create_app()
