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


def test_retrieval_config_can_switch_to_bm25_and_rebuild_index(tmp_path):
    client, retriever = make_client(tmp_path)
    upload = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"BM25 keyword retrieval.", "text/plain")},
    )
    assert upload.status_code == 201

    response = client.put(
        "/retrieval/config",
        json={"strategy": "bm25", "top_k": 3, "rerank": False, "candidate_k": 20},
    )

    assert response.status_code == 200
    assert response.json()["strategy"] == "bm25"
    assert response.json()["top_k"] == 3
    assert client.get("/retrieval/config").json()["strategy"] == "bm25"


def test_experiment_history_is_empty_when_no_runs_exist(tmp_path):
    from raglab.api import create_app

    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))
    assert client.get("/experiments/history").json() == []


def test_retrieval_config_rejects_invalid_values(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.put(
        "/retrieval/config",
        json={"strategy": "unknown", "top_k": 0},
    )
    assert response.status_code == 422


def test_bm25_experiment_endpoint_saves_history(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))

    response = client.post(
        "/experiments/run",
        json={"strategies": ["bm25"], "top_k": 5, "rerank_hybrid": False},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["benchmark_documents"] == 4
    assert payload["benchmark_queries"] == 5
    assert "bm25" in payload["results"]
    assert "recall@1" in payload["results"]["bm25"]["metrics"]
    history = client.get("/experiments/history")
    assert history.status_code == 200
    assert len(history.json()) == 1
