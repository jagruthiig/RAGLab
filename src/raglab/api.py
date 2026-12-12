"""HTTP API for uploading documents and asking questions with RAGLab."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from raglab.chunking import chunk_document
from raglab.documents import load_text_file
from raglab.rag import RAGPipeline


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_SUFFIXES = {".txt", ".md"}


class QueryRequest(BaseModel):
    """Question submitted to the RAG pipeline."""

    question: str = Field(min_length=1, max_length=4000)


class CitationOutput(BaseModel):
    """Source information attached to a generated answer."""

    label: str
    chunk_id: str
    source: str
    text: str


class QueryResponse(BaseModel):
    """Answer and the retrieved evidence returned to the caller."""

    question: str
    answer: str
    abstained: bool
    citations: list[CitationOutput]


class UploadResponse(BaseModel):
    """Summary of a document added to the current in-memory retriever."""

    filename: str
    document_id: str
    chunks_added: int


class HealthResponse(BaseModel):
    """API readiness information."""

    status: str
    pipeline_configured: bool
    indexed_documents: int


def create_app(
    pipeline: RAGPipeline | None = None,
    *,
    upload_dir: str | Path = "data/uploads",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> FastAPI:
    """Create an API app around an already configured RAG pipeline.

    The supplied pipeline owns the retriever and generator. Uploaded documents
    are added to that retriever; the API does not create models or API clients
    during module import.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    app = FastAPI(
        title="RAGLab API",
        description="Upload text documents and ask evidence-grounded questions.",
        version="0.1.0",
    )
    app.state.pipeline = pipeline
    app.state.upload_dir = Path(upload_dir)
    app.state.chunk_size = chunk_size
    app.state.chunk_overlap = chunk_overlap
    app.state.documents = {}

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report whether a pipeline has been supplied."""
        return HealthResponse(
            status="ok",
            pipeline_configured=app.state.pipeline is not None,
            indexed_documents=len(app.state.documents),
        )

    @app.get("/documents", response_model=list[UploadResponse])
    def list_documents() -> list[UploadResponse]:
        """List documents uploaded during this API process."""
        return list(app.state.documents.values())

    @app.post("/documents/upload", response_model=UploadResponse, status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
        """Validate, chunk and index one UTF-8 text or Markdown upload."""
        active_pipeline: RAGPipeline | None = app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="RAG pipeline is not configured for this API process.",
            )

        original_name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(original_name).suffix.lower()
        if not original_name or suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail="Only .txt and .md files are supported.",
            )

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 5 MB upload limit.")

        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="File must contain valid UTF-8 text.",
            ) from exc

        app.state.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = app.state.upload_dir / f"{uuid4().hex}{suffix}"
        stored_path.write_bytes(content)

        try:
            document = load_text_file(stored_path, source=original_name)
            if document.id in app.state.documents:
                stored_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=409,
                    detail="This document has already been uploaded in this API process.",
                )

            chunks = chunk_document(
                document,
                chunk_size=app.state.chunk_size,
                chunk_overlap=app.state.chunk_overlap,
            )
            add_chunks = getattr(active_pipeline.retriever, "add_chunks", None)
            if not callable(add_chunks):
                raise HTTPException(
                    status_code=500,
                    detail="The configured retriever does not support document indexing.",
                )
            add_chunks(chunks)
        except HTTPException:
            stored_path.unlink(missing_ok=True)
            raise
        except (OSError, UnicodeError, ValueError) as exc:
            stored_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        result = UploadResponse(
            filename=original_name,
            document_id=document.id,
            chunks_added=len(chunks),
        )
        app.state.documents[document.id] = result
        return result

    @app.post("/query", response_model=QueryResponse)
    def query_documents(request: QueryRequest) -> QueryResponse:
        """Answer a question using the currently indexed documents."""
        active_pipeline: RAGPipeline | None = app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="RAG pipeline is not configured for this API process.",
            )
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="question must not be blank.")
        if not app.state.documents:
            raise HTTPException(
                status_code=409,
                detail="Upload at least one document before asking a question.",
            )

        try:
            response = active_pipeline.answer(request.question)
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail="The retrieval or generation provider failed.",
            ) from exc

        return QueryResponse(
            question=response.question,
            answer=response.answer,
            abstained=response.abstained,
            citations=[
                CitationOutput(
                    label=citation.label,
                    chunk_id=citation.chunk_id,
                    source=citation.source,
                    text=citation.text,
                )
                for citation in response.citations
            ],
        )

    return app


# Importing this module is safe: models and API keys are supplied by the caller.
app = create_app()
