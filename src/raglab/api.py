"""HTTP API for document Q&A, retrieval configuration, and benchmark experiments."""

from __future__ import annotations

import hmac
import json
import re
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from raglab.chunking import chunk_document
from raglab.diagnostics import diagnose_response
from raglab.documents import load_directory, load_text_file
from raglab.observability import (
    load_trace_history,
    save_trace,
    summarize_trace_history,
    utc_timestamp,
)
from raglab.rag import RAGPipeline, RAGResponse, SourceCitation
from raglab.retrieval import DenseRetriever
from raglab.settings import RuntimeSettings

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_SUFFIXES = {".txt", ".md"}
ROOT = Path(__file__).resolve().parents[2]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] | None = None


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


class GenerationBenchmarkRequest(BaseModel):
    strategies: list[Literal["bm25", "dense", "hybrid"]] = Field(
        default_factory=lambda: ["bm25", "hybrid"], min_length=1
    )
    top_k: int = Field(default=5, ge=1, le=100)
    rerank_hybrid: bool = False
    dataset: Literal["reference", "answerability"] = "reference"


class ExperimentCompareRequest(BaseModel):
    run_ids: list[str] = Field(min_length=2, max_length=2)


class AblationRequest(BaseModel):
    strategy: Literal["bm25", "dense", "hybrid"] = "bm25"
    chunk_sizes: list[int] = Field(default_factory=lambda: [250, 500, 1000], min_length=1)
    chunk_overlaps: list[int] = Field(default_factory=lambda: [0, 50], min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    rrf_constants: list[int] = Field(default_factory=lambda: [20, 60, 100], min_length=1)
    rerank: bool = False
    candidate_ks: list[int] = Field(default_factory=lambda: [10, 20, 40], min_length=1)


class RepeatedExperimentRequest(BaseModel):
    strategy: Literal["bm25", "dense", "hybrid"] = "bm25"
    top_k: int = Field(default=5, ge=1, le=100)
    repetitions: int = Field(default=3, ge=1, le=10)
    warmup_runs: int = Field(default=1, ge=0, le=3)
    rerank: bool = False
    candidate_k: int = Field(default=20, ge=1, le=200)
    seed: int | None = Field(default=None, ge=0)


class StatisticalComparisonRequest(BaseModel):
    first_group_id: str = Field(min_length=1, max_length=64)
    second_group_id: str = Field(min_length=1, max_length=64)
    metric: str = Field(default="recall@3", min_length=1, max_length=64)
    bootstrap_samples: int = Field(default=5000, ge=100, le=50000)
    seed: int = 42


class OptimizationRecommendationRequest(BaseModel):
    quality_metric: str = Field(default="passage_coverage@3", min_length=1, max_length=64)
    max_latency_ms: float | None = Field(default=None, gt=0)




class CompleteRecommendationRequest(BaseModel):
    quality_metric: str = Field(default="answer_relevance_f1_mean", min_length=1, max_length=80)
    min_retrieval_quality: float | None = Field(default=None, ge=0, le=1)
    min_answer_quality: float | None = Field(default=None, ge=0, le=1)
    min_reviewed_faithfulness: float | None = Field(default=None, ge=0, le=1)
    max_mean_latency_ms: float | None = Field(default=None, gt=0)
    max_cost_per_question_usd: float | None = Field(default=None, ge=0)


class CitationOutput(BaseModel):
    label: str
    chunk_id: str
    source: str
    text: str


class DiagnosticOutput(BaseModel):
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    evidence: dict[str, object]


class TraceStageOutput(BaseModel):
    name: str
    duration_ms: float
    status: Literal['success', 'skipped']
    details: dict[str, object] | None = None


class GenerationUsageOutput(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    provider: str | None = None
    model: str | None = None
    estimated_cost_usd: float | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    latency_ms: float
    citations: list[CitationOutput]
    diagnostics: list[DiagnosticOutput]
    trace_id: str
    stages: list[TraceStageOutput]
    generation_usage: GenerationUsageOutput | None = None


class ClaimAssessmentInput(BaseModel):
    claim: str = Field(min_length=1, max_length=4000)
    is_supported: bool
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class TraceEvaluationRequest(BaseModel):
    reference_answer: str | None = Field(default=None, min_length=1, max_length=8000)
    claim_assessments: list[ClaimAssessmentInput] = Field(default_factory=list, max_length=100)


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
    upload_dir: str | Path | None = None,
    experiment_dir: str | Path | None = None,
    trace_dir: str | Path | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> FastAPI:
    """Create an API around a configured pipeline and a rebuildable in-memory corpus."""
    defaults = RuntimeSettings.from_env()
    upload_dir = upload_dir if upload_dir is not None else defaults.upload_dir
    experiment_dir = experiment_dir if experiment_dir is not None else defaults.experiment_dir
    trace_dir = trace_dir if trace_dir is not None else defaults.trace_dir
    chunk_size = chunk_size if chunk_size is not None else defaults.chunk_size
    chunk_overlap = chunk_overlap if chunk_overlap is not None else defaults.chunk_overlap
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    if pipeline is None and defaults.enable_default_pipeline:
        from raglab.pipeline_factory import build_configured_pipeline

        pipeline = build_configured_pipeline(defaults)

    app = FastAPI(title="RAGLab API", version="0.2.0")
    app.state.pipeline = pipeline

    @app.middleware("http")
    async def protect_api(request: Request, call_next):
        """Require the configured shared API key on application endpoints."""
        public_paths = {"/health", "/ready", "/docs", "/openapi.json", "/redoc"}
        configured_key = defaults.api_key
        if configured_key and request.url.path not in public_paths:
            supplied_key = request.headers.get("x-api-key", "")
            authorization = request.headers.get("authorization", "")
            if authorization.startswith("Bearer "):
                supplied_key = authorization[7:]
            if not hmac.compare_digest(supplied_key, configured_key):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "A valid API key is required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response
    app.state.upload_dir = Path(upload_dir)
    app.state.experiment_dir = Path(experiment_dir)
    app.state.chunk_size = chunk_size
    app.state.chunk_overlap = chunk_overlap
    app.state.documents = {}
    app.state.trace_dir = (
        Path(trace_dir) if trace_dir is not None else Path(experiment_dir) / "traces"
    )
    app.state.traces = {
        record["trace_id"]: record
        for record in load_trace_history(app.state.trace_dir, limit=10000)
    }
    app.state.chunks = []
    app.state.retrieval_config = {
        "strategy": "bm25" if defaults.enable_default_pipeline else "custom",
        "top_k": pipeline.top_k if pipeline else defaults.top_k,
        "rerank": False,
        "candidate_k": 20,
    }

    # Uploaded files are the source of truth; rebuild the in-memory index.
    if pipeline is not None:
        app.state.upload_dir.mkdir(parents=True, exist_ok=True)
        for stored_path in sorted(app.state.upload_dir.iterdir()):
            if not stored_path.is_file() or stored_path.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            metadata_path = stored_path.with_suffix(stored_path.suffix + ".meta.json")
            original_name = stored_path.name
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                original_name = metadata.get("filename")
                if not isinstance(original_name, str) or not original_name.strip():
                    raise ValueError(f"Invalid upload metadata: {metadata_path}")
            document = load_text_file(stored_path, source=original_name)
            if document.id in app.state.documents:
                continue
            chunks = chunk_document(
                document,
                chunk_size=app.state.chunk_size,
                chunk_overlap=app.state.chunk_overlap,
            )
            pipeline.retriever.add_chunks(chunks)
            app.state.chunks.extend(chunks)
            app.state.documents[document.id] = UploadResponse(
                filename=original_name, document_id=document.id, chunks_added=len(chunks)
            )

    @app.get("/ready")
    def readiness() -> dict[str, object]:
        """Report HTTP service readiness, not successful pipeline configuration."""
        return {
            "status": "ready",
            "pipeline_configured": app.state.pipeline is not None,
            "query_service_available": app.state.pipeline is not None,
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

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str) -> dict[str, str]:
        if document_id not in app.state.documents:
            raise HTTPException(status_code=404, detail="Document not found.")
        target_path = None
        for stored_path in app.state.upload_dir.iterdir():
            if not stored_path.is_file() or stored_path.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            metadata_path = stored_path.with_suffix(stored_path.suffix + ".meta.json")
            source_name = stored_path.name
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                source_name = metadata.get("filename", stored_path.name)
            document = load_text_file(stored_path, source=source_name)
            if document.id == document_id:
                target_path = stored_path
                break
        if target_path is None:
            raise HTTPException(status_code=404, detail="Stored document file not found.")
        target_path.unlink(missing_ok=True)
        target_path.with_suffix(target_path.suffix + ".meta.json").unlink(missing_ok=True)
        del app.state.documents[document_id]

        active: RAGPipeline | None = app.state.pipeline
        if active is not None:
            strategy = app.state.retrieval_config.get("strategy", "bm25")
            if strategy in {"bm25", "dense", "hybrid"}:
                rebuilt_retriever = _build_retriever(
                    strategy,
                    rerank=app.state.retrieval_config.get("rerank", False),
                    candidate_k=app.state.retrieval_config.get("candidate_k", 20),
                )
            else:
                try:
                    rebuilt_retriever = type(active.retriever)()
                except TypeError:
                    raise HTTPException(
                        status_code=501,
                        detail="This custom retriever cannot be rebuilt after deletion.",
                    )
            app.state.chunks = []
            for stored_path in sorted(app.state.upload_dir.iterdir()):
                if not stored_path.is_file() or stored_path.suffix.lower() not in ALLOWED_SUFFIXES:
                    continue
                metadata_path = stored_path.with_suffix(stored_path.suffix + ".meta.json")
                source_name = stored_path.name
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    source_name = metadata.get("filename", stored_path.name)
                document = load_text_file(stored_path, source=source_name)
                chunks = chunk_document(
                    document, chunk_size=app.state.chunk_size,
                    chunk_overlap=app.state.chunk_overlap,
                )
                rebuilt_retriever.add_chunks(chunks)
                app.state.chunks.extend(chunks)
            active.retriever = rebuilt_retriever
        return {"deleted_document_id": document_id, "status": "deleted"}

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
        metadata_path = stored_path.with_suffix(stored_path.suffix + ".meta.json")
        stored_path.write_bytes(content)
        try:
            document = load_text_file(stored_path, source=original_name)
            if document.id in app.state.documents:
                raise HTTPException(status_code=409, detail="This document was already uploaded.")
            chunks = chunk_document(
                document, chunk_size=app.state.chunk_size,
                chunk_overlap=app.state.chunk_overlap,
            )
            metadata_path.write_text(
                json.dumps({"filename": original_name}, ensure_ascii=False),
                encoding="utf-8",
            )
            active.retriever.add_chunks(chunks)
        except HTTPException:
            stored_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise
        except (OSError, UnicodeError, ValueError) as exc:
            stored_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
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
        selected_ids = request.document_ids
        if selected_ids is not None:
            unknown = set(selected_ids) - set(app.state.documents)
            if unknown:
                raise HTTPException(status_code=404, detail="One or more selected documents were not found.")
            if not selected_ids:
                raise HTTPException(status_code=422, detail="Select at least one document.")
            selected_sources = {
                app.state.documents[doc_id].filename for doc_id in selected_ids
            }
            class SelectedDocumentRetriever:
                def retrieve(self, query, *, top_k=5):
                    candidates = active.retriever.retrieve(query, top_k=max(top_k, len(app.state.chunks)))
                    return [
                        item for item in candidates
                        if item.chunk.metadata.get("source", "unknown") in selected_sources
                    ][:top_k]
            scoped_pipeline = RAGPipeline(
                SelectedDocumentRetriever(), active.generator,
                top_k=active.top_k, min_score=active.min_score,
            )
        else:
            scoped_pipeline = active
        request_started = perf_counter()
        try:
            response = scoped_pipeline.answer(request.question)
        except Exception as exc:
            trace_id = uuid4().hex
            duration_ms = (perf_counter() - request_started) * 1000
            record = {
                "trace_id": trace_id,
                "configuration": dict(app.state.retrieval_config),
                "timestamp": utc_timestamp(),
                "question": request.question,
                "status": "error",
                "latency_ms": duration_ms,
                "stages": [{"name": "pipeline", "duration_ms": duration_ms,
                            "status": "error", "error_type": type(exc).__name__}],
                "error": {
                    "type": type(exc).__name__,
                    "message": "Pipeline execution raised an exception.",
                },
            }
            save_trace(record, app.state.trace_dir)
            app.state.traces[trace_id] = record
            raise HTTPException(status_code=502, detail="Retrieval or generation failed.",
                                headers={"X-Trace-ID": trace_id}) from exc
        diagnostic_record = diagnose_response(response).to_dict()
        if response.trace is not None:
            record = {
                "trace_id": response.trace.trace_id,
                "configuration": dict(app.state.retrieval_config),
                "citation_count": len(response.citations),
                "diagnostics": {
                    "status": diagnostic_record["status"],
                    "counts_by_severity": {
                        severity: sum(
                            item["severity"] == severity
                            for item in diagnostic_record["diagnostics"]
                        )
                        for severity in ("info", "warning", "error")
                    },
                },
                "timestamp": utc_timestamp(),
                "question": response.question,
                "answer": response.answer,
                "abstained": response.abstained,
                "citations": [
                    {
                        "label": citation.label,
                        "chunk_id": citation.chunk_id,
                        "source": citation.source,
                        "text": citation.text,
                    }
                    for citation in response.citations
                ],
                "status": "success",
                "latency_ms": response.latency_ms,
                "generation_usage": (
                    {
                        "prompt_tokens": response.generation_usage.prompt_tokens,
                        "completion_tokens": response.generation_usage.completion_tokens,
                        "total_tokens": response.generation_usage.total_tokens,
                        "provider": response.generation_usage.provider,
                        "model": response.generation_usage.model,
                        "estimated_cost_usd": response.generation_usage.estimated_cost_usd,
                    }
                    if response.generation_usage is not None else None
                ),
                "stages": [
                    {
                        "name": stage.name,
                        "duration_ms": stage.duration_ms,
                        "status": stage.status,
                        "details": dict(stage.details or {}),
                    }
                    for stage in response.trace.stages
                ],
            }
            save_trace(record, app.state.trace_dir)
            app.state.traces[response.trace.trace_id] = record
        return QueryResponse(
            question=response.question,
            answer=response.answer,
            abstained=response.abstained,
            latency_ms=response.latency_ms,
            citations=[
                CitationOutput(label=c.label, chunk_id=c.chunk_id, source=c.source, text=c.text)
                for c in response.citations
            ],
            diagnostics=[
                DiagnosticOutput(**item)
                for item in diagnostic_record["diagnostics"]
            ],
            trace_id=response.trace.trace_id if response.trace else "",
            stages=[
                TraceStageOutput(
                    name=stage.name,
                    duration_ms=stage.duration_ms,
                    status=stage.status,
                    details=dict(stage.details or {}),
                )
                for stage in (response.trace.stages if response.trace else ())
            ],
            generation_usage=(
                GenerationUsageOutput(
                    prompt_tokens=response.generation_usage.prompt_tokens,
                    completion_tokens=response.generation_usage.completion_tokens,
                    total_tokens=response.generation_usage.total_tokens,
                    provider=response.generation_usage.provider,
                    model=response.generation_usage.model,
                    estimated_cost_usd=response.generation_usage.estimated_cost_usd,
                )
                if response.generation_usage is not None else None
            ),
        )

    @app.get("/traces")
    def list_traces(limit: int = 100) -> dict[str, object]:
        if limit < 1 or limit > 1000:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 1000.")
        records = load_trace_history(app.state.trace_dir, limit=limit)
        return {"traces": records, "summary": summarize_trace_history(records)}

    @app.get("/traces/tradeoffs")
    def trace_tradeoffs(limit: int = 1000) -> dict[str, object]:
        """Compare observed cost, latency, and answer-quality signals by config."""
        if limit < 1 or limit > 5000:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 5000.")
        from raglab.tradeoffs import analyze_trace_tradeoffs

        records = load_trace_history(app.state.trace_dir, limit=limit)
        return analyze_trace_tradeoffs(records)

    @app.post("/traces/{trace_id}/evaluate")
    def evaluate_trace(
        trace_id: str,
        request: TraceEvaluationRequest,
    ) -> dict[str, object]:
        """Attach reference and reviewed claim assessments to a saved answer trace."""
        if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
            raise HTTPException(status_code=400, detail="Invalid trace ID.")
        record = app.state.traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Trace not found.")
        if record.get("status") != "success":
            raise HTTPException(status_code=409, detail="Only successful query traces can be evaluated.")
        citations_data = record.get("citations", [])
        if not isinstance(citations_data, list):
            raise HTTPException(status_code=500, detail="Trace citations are invalid.")
        try:
            citations = tuple(SourceCitation(**item) for item in citations_data)
            response = RAGResponse(
                question=record["question"],
                answer=record["answer"],
                citations=citations,
                retrieved=(),
                abstained=record["abstained"],
                latency_ms=record["latency_ms"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=409,
                detail="Trace predates answer-evaluation data or is incomplete.",
            ) from exc

        from raglab.answer_evaluation import (
            ClaimAssessment,
            answer_relevance,
            evaluate_answer,
            evaluate_claim_support,
        )

        structural = evaluate_answer(response)
        relevance = (
            answer_relevance(
                re.sub(r"\[[A-Za-z][A-Za-z0-9_-]*\]", "", response.answer),
                request.reference_answer,
            )
            if request.reference_answer is not None and not response.abstained
            else None
        )
        grounding = (
            evaluate_claim_support(
                response,
                [
                    ClaimAssessment(
                        claim=item.claim,
                        is_supported=item.is_supported,
                        evidence_chunk_ids=tuple(item.evidence_chunk_ids),
                    )
                    for item in request.claim_assessments
                ],
            )
            if request.claim_assessments else None
        )
        usage = record.get("generation_usage")
        cost = usage.get("estimated_cost_usd") if isinstance(usage, dict) else None
        evaluation = {
            "evaluated_at": utc_timestamp(),
            "citation_validity": structural.citation_validation.is_valid,
            "citation_coverage": structural.citation_coverage,
            "citation_precision": structural.citation_precision,
            "answer_relevance": (
                {"precision": relevance.precision, "recall": relevance.recall, "f1": relevance.f1}
                if relevance is not None else None
            ),
            "claim_grounding": (
                {
                    "claim_count": grounding.claim_count,
                    "supported_claim_count": grounding.supported_claim_count,
                    "faithfulness": grounding.faithfulness,
                    "unsupported_claims": list(grounding.unsupported_claims),
                    "invalid_evidence_claims": list(grounding.invalid_evidence_claims),
                }
                if grounding is not None else None
            ),
            "estimated_cost_usd": cost,
            "cost_per_supported_claim_usd": (
                cost / grounding.supported_claim_count
                if isinstance(cost, (int, float)) and not isinstance(cost, bool)
                and grounding is not None and grounding.supported_claim_count > 0
                else None
            ),
            "evaluation_note": (
                "Reference-answer token overlap is a lexical baseline. Claim support "
                "labels must come from human review or a separately validated judge; "
                "this endpoint checks their evidence IDs but does not judge entailment."
            ),
        }
        record["answer_evaluation"] = evaluation
        save_trace(record, app.state.trace_dir)
        app.state.traces[trace_id] = record
        return {"trace_id": trace_id, "answer_evaluation": evaluation}

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict[str, object]:
        if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
            raise HTTPException(status_code=400, detail="Invalid trace ID.")
        trace = app.state.traces.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="Trace not found in this API process.")
        return trace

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
        from raglab.benchmark import (
            load_benchmark_cases,
            load_passage_benchmark_cases,
            load_source_benchmark_cases,
        )
        from raglab.chunking import chunk_document
        from raglab.experiments import diagnose_experiment, run_experiment, save_experiment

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
            source_cases = load_source_benchmark_cases(cases_path)
            passage_cases = load_passage_benchmark_cases(cases_path, documents)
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
                result = diagnose_experiment(result, source_cases, passage_cases)
                save_experiment(result, app.state.experiment_dir)
                results[result.name] = {"run_id": result.run_id, "metrics": dict(result.metrics),
                                        "queries": len(result.query_results)}
            return {"benchmark_documents": len(documents), "benchmark_queries": len(cases),
                    "results": results}
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Benchmark execution failed.") from exc



    @app.post("/experiments/generation-run")
    def run_generation_benchmark_endpoint(
        request: GenerationBenchmarkRequest,
    ) -> dict[str, object]:
        """Run complete answer-generation pipelines on a fixed answer dataset."""
        from raglab.answer_evaluation import load_answer_cases, load_answerability_cases
        from raglab.generation_benchmark import run_generation_benchmark as run_answers

        active: RAGPipeline | None = app.state.pipeline
        if active is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is not configured.")
        data_dir = ROOT / "data" / "benchmark" / "documents"
        if not data_dir.exists():
            raise HTTPException(status_code=500, detail="Benchmark documents are missing.")
        try:
            documents = load_directory(data_dir)
            chunks = [
                chunk for document in documents
                for chunk in chunk_document(document, chunk_size=1000, chunk_overlap=0)
            ]
            if request.dataset == "reference":
                cases = load_answer_cases(ROOT / "data" / "benchmark" / "answer_cases.json")
                questions = [case.question for case in cases]
                answerability = None
            else:
                cases = []
                answerability = load_answerability_cases(
                    ROOT / "data" / "benchmark" / "answerability_cases.json",
                    split="development",
                )
                questions = [case.question for case in answerability]
            pipelines = {}
            configurations = {}
            for strategy in dict.fromkeys(request.strategies):
                rerank = request.rerank_hybrid and strategy == "hybrid"
                retriever = _build_retriever(strategy, rerank=rerank)
                retriever.add_chunks(chunks)
                pipelines[strategy + ("_reranked" if rerank else "")] = RAGPipeline(
                    retriever, active.generator, top_k=request.top_k
                )
                configurations[strategy + ("_reranked" if rerank else "")] = {
                    "strategy": strategy, "top_k": request.top_k, "rerank": rerank,
                }
            result = run_answers(
                pipelines,
                questions,
                app.state.experiment_dir / "generation",
                reference_cases=cases,
                answerability_cases=answerability,
                configurations=configurations,
            )
            return {
                "benchmark_id": result["benchmark_id"],
                "dataset": request.dataset,
                "question_count": len(questions),
                "results": result["results"],
                "interpretation_note": result["interpretation_note"],
            }
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail="Generation benchmark execution failed."
            ) from exc


    @app.post("/experiments/ablation")
    def run_ablation(request: AblationRequest) -> dict[str, object]:
        """Run a bounded chunking/RRF/reranking parameter sweep on the fixed benchmark."""
        from raglab.optimization import run_chunking_ablation

        data_dir = ROOT / "data" / "benchmark" / "documents"
        cases_path = ROOT / "data" / "benchmark" / "cases.json"
        if not data_dir.exists() or not cases_path.exists():
            raise HTTPException(status_code=500, detail="Benchmark dataset is missing.")
        try:
            documents = load_directory(data_dir)
            results = run_chunking_ablation(
                documents,
                cases_path,
                app.state.experiment_dir,
                chunk_sizes=request.chunk_sizes,
                chunk_overlaps=request.chunk_overlaps,
                strategy=request.strategy,
                top_k=request.top_k,
                rrf_constants=request.rrf_constants,
                rerank=request.rerank,
                candidate_ks=request.candidate_ks,
            )
            return {
                "configurations_run": len(results),
                "results": [
                    {"run_id": item.run_id, "name": item.name, "metrics": dict(item.metrics),
                     "config": dict(item.config)}
                    for item in results
                ],
                "ground_truth_note": (
                    "Ablation records include chunk-, source-, and passage-level metrics. "
                    "Passage judgments are exact text spans resolved to source offsets; a retrieved "
                    "chunk is credited when its character range overlaps a judged passage. "
                    "Source-level metrics remain useful for document discovery. Passage-level "
                    "metrics provide finer evidence retrieval checks, but this small hand-labelled "
                    "benchmark is not a broad quality claim."
                ),
            }
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Ablation execution failed.") from exc


    @app.post("/experiments/repeat")
    def repeat_benchmark(request: RepeatedExperimentRequest) -> dict[str, object]:
        """Repeat one fixed-benchmark configuration and summarize run variation."""
        from raglab.benchmark import load_benchmark_cases
        from raglab.chunking import chunk_document
        from raglab.experiments import run_repeated_experiment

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
            retriever = _build_retriever(
                request.strategy, rerank=request.rerank,
                candidate_k=request.candidate_k,
            )
            retriever.add_chunks(chunks)
            return run_repeated_experiment(
                request.strategy, retriever, cases, app.state.experiment_dir,
                repetitions=request.repetitions, warmup_runs=request.warmup_runs,
                ks=tuple(sorted({1, 3, request.top_k})),
                config={
                    "strategy": request.strategy, "top_k": request.top_k,
                    "rerank": request.rerank,
                    "candidate_k": request.candidate_k if request.rerank else None,
                    "embedding_model": (
                        "sentence-transformers/all-MiniLM-L6-v2"
                        if request.strategy in {"dense", "hybrid"} else None
                    ),
                    "reranker_model": (
                        "cross-encoder/ms-marco-MiniLM-L-6-v2"
                        if request.rerank else None
                    ),
                },
                seed=request.seed,
            )
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Repeated experiment failed.") from exc


    @app.post("/experiments/statistical-compare")
    def statistical_compare(request: StatisticalComparisonRequest) -> dict[str, object]:
        """Compare two repeated-run groups using paired query-level bootstrap."""
        from raglab.experiments import load_experiment_history
        from raglab.statistical_comparison import compare_repeated_groups

        try:
            records = load_experiment_history(app.state.experiment_dir)
            return compare_repeated_groups(
                records,
                request.first_group_id,
                request.second_group_id,
                request.metric,
                bootstrap_samples=request.bootstrap_samples,
                seed=request.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/experiments/history")
    def experiment_history() -> list[dict[str, object]]:
        from raglab.experiments import load_experiment_history

        return load_experiment_history(app.state.experiment_dir)

    @app.get("/experiments/report")
    def unified_experiment_report() -> dict[str, object]:
        """Combine retrieval runs, answer benchmarks, and reviewed query traces."""
        from raglab.experiments import load_experiment_history
        from raglab.reporting import build_unified_report

        generation_records = []
        generation_dir = app.state.experiment_dir / "generation"
        if generation_dir.exists():
            import json

            for path in generation_dir.glob("*.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(record, dict):
                    generation_records.append(record)
        retrieval_records = load_experiment_history(app.state.experiment_dir)
        trace_records = load_trace_history(app.state.trace_dir, limit=5000)
        return build_unified_report(
            retrieval_records, generation_records, trace_records
        )

    @app.post("/experiments/recommend")
    def recommend_optimization(request: OptimizationRecommendationRequest) -> dict[str, object]:
        """Recommend saved configurations using quality and latency trade-offs."""
        from raglab.experiments import load_experiment_history
        from raglab.recommendations import recommend_configurations

        history = load_experiment_history(app.state.experiment_dir)
        return recommend_configurations(
            history,
            quality_metric=request.quality_metric,
            max_latency_ms=request.max_latency_ms,
        )



    @app.post("/experiments/recommend-complete")
    def recommend_complete(request: CompleteRecommendationRequest) -> dict[str, object]:
        """Shortlist configurations using available end-to-end quality and cost evidence."""
        from raglab.experiments import load_experiment_history
        from raglab.reporting import build_unified_report
        from raglab.recommendations import recommend_complete_configurations

        generation_records = []
        generation_dir = app.state.experiment_dir / "generation"
        if generation_dir.exists():
            import json
            for path in generation_dir.glob("*.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(record, dict):
                    generation_records.append(record)
        report = build_unified_report(
            load_experiment_history(app.state.experiment_dir),
            generation_records,
            load_trace_history(app.state.trace_dir, limit=5000),
        )
        return recommend_complete_configurations(
            report,
            quality_metric=request.quality_metric,
            min_retrieval_quality=request.min_retrieval_quality,
            min_answer_quality=request.min_answer_quality,
            min_reviewed_faithfulness=request.min_reviewed_faithfulness,
            max_mean_latency_ms=request.max_mean_latency_ms,
            max_cost_per_question_usd=request.max_cost_per_question_usd,
        )

    def read_experiment(run_id: str) -> dict[str, object]:
        """Read a saved run after validating its generated UUID-style identifier."""
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise HTTPException(status_code=400, detail="Invalid experiment run ID.")
        path = app.state.experiment_dir / f"{run_id}.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Experiment run not found.")
        import json

        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=500, detail="Experiment record is unreadable.") from exc
        if not isinstance(record, dict) or record.get("run_id") != run_id:
            raise HTTPException(status_code=500, detail="Experiment record is invalid.")
        return record

    @app.get("/experiments/{run_id}")
    def experiment_detail(run_id: str) -> dict[str, object]:
        """Return aggregate and per-query diagnostics for one saved run."""
        return read_experiment(run_id)

    @app.post("/experiments/compare")
    def compare_experiments(request: ExperimentCompareRequest) -> dict[str, object]:
        """Compare two saved runs and report metric and per-query differences."""
        first_id, second_id = request.run_ids
        if first_id == second_id:
            raise HTTPException(status_code=422, detail="Choose two different experiment runs.")
        first = read_experiment(first_id)
        second = read_experiment(second_id)
        first_metrics = first.get("metrics", {})
        second_metrics = second.get("metrics", {})
        if not isinstance(first_metrics, dict) or not isinstance(second_metrics, dict):
            raise HTTPException(status_code=500, detail="Experiment metrics are invalid.")

        metric_names = sorted(
            key for key in first_metrics.keys() & second_metrics.keys()
            if isinstance(first_metrics[key], (int, float))
            and isinstance(second_metrics[key], (int, float))
        )
        metric_comparison = {
            key: {
                "first": first_metrics[key],
                "second": second_metrics[key],
                "delta": second_metrics[key] - first_metrics[key],
            }
            for key in metric_names
        }

        def query_map(record: dict[str, object]) -> dict[str, dict[str, object]]:
            rows = record.get("query_results", [])
            if not isinstance(rows, list):
                return {}
            return {
                row["query"]: row for row in rows
                if isinstance(row, dict) and isinstance(row.get("query"), str)
            }

        first_queries = query_map(first)
        second_queries = query_map(second)
        common_queries = sorted(first_queries.keys() & second_queries.keys())
        query_comparison = []
        for query in common_queries:
            left, right = first_queries[query], second_queries[query]
            left_metrics = left.get("metrics", {})
            right_metrics = right.get("metrics", {})
            if not isinstance(left_metrics, dict) or not isinstance(right_metrics, dict):
                continue
            shared = left_metrics.keys() & right_metrics.keys()
            query_comparison.append({
                "query": query,
                "metric_deltas": {
                    key: right_metrics[key] - left_metrics[key]
                    for key in shared
                    if isinstance(left_metrics[key], (int, float))
                    and isinstance(right_metrics[key], (int, float))
                },
                "first_missed": left.get("missed_relevant_chunk_ids", []),
                "second_missed": right.get("missed_relevant_chunk_ids", []),
                "first_latency_ms": left.get("latency_ms"),
                "second_latency_ms": right.get("latency_ms"),
            })

        from raglab.attribution import attribute_experiment_changes

        return {
            "first": {"run_id": first_id, "name": first.get("name"), "config": first.get("config", {})},
            "second": {"run_id": second_id, "name": second.get("name"), "config": second.get("config", {})},
            "metrics": metric_comparison,
            "common_query_count": len(common_queries),
            "query_comparison": query_comparison,
            "attribution": attribute_experiment_changes(first, second),
        }

    return app


app = create_app()
