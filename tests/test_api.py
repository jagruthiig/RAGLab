"""API tests using a fake retriever and generator."""

from fastapi.testclient import TestClient

from raglab.api import create_app
from raglab.chunking import Chunk
from raglab.rag import RAGPipeline
from raglab.vector_store import SearchResult


class FakeRetriever:
    def __init__(self):
        self.chunks = []

    def add_chunks(self, chunks):
        self.chunks.extend(chunks)

    def retrieve(self, query, *, top_k=5):
        return [
            SearchResult(
                chunk=chunk,
                score=0.9,
            )
            for chunk in self.chunks[:top_k]
        ]


class FakeGenerator:
    def generate(self, prompt):
        return "The document says this is a test [S1]."


def make_client(tmp_path):
    retriever = FakeRetriever()
    pipeline = RAGPipeline(retriever, FakeGenerator())
    app = create_app(pipeline, upload_dir=tmp_path / "uploads", chunk_size=100)
    return TestClient(app), retriever


def test_health_reports_unconfigured_pipeline():
    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["pipeline_configured"] is False


def test_upload_then_query_returns_answer_and_sources(tmp_path):
    client, retriever = make_client(tmp_path)
    upload = client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )

    assert upload.status_code == 201
    assert upload.json()["chunks_added"] == 1
    assert len(retriever.chunks) == 1

    answer = client.post("/query", json={"question": "What does RAG combine?"})

    assert answer.status_code == 200
    assert answer.json()["answer"] == "The document says this is a test [S1]."
    assert answer.json()["citations"][0]["source"] == "notes.md"


def test_query_requires_documents(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post("/query", json={"question": "Question?"})

    assert response.status_code == 409


def test_upload_rejects_unsupported_extension(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 415


def test_upload_rejects_invalid_utf8(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"\xff\xfe", "text/plain")},
    )

    assert response.status_code == 400


def test_upload_rejects_duplicate_document(tmp_path):
    client, _ = make_client(tmp_path)
    payload = {"file": ("notes.txt", b"same document", "text/plain")}
    assert client.post("/documents/upload", files=payload).status_code == 201
    assert client.post("/documents/upload", files=payload).status_code == 409


def test_query_validates_question(tmp_path):
    client, _ = make_client(tmp_path)
    client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Some content.", "text/plain")},
    )
    response = client.post("/query", json={"question": " "})

    assert response.status_code == 422
