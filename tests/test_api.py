"""API tests using a fake retriever and generator."""

import json

from fastapi.testclient import TestClient

from raglab.api import create_app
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
    app = create_app(
        pipeline,
        upload_dir=tmp_path / "uploads",
        experiment_dir=tmp_path / "experiments",
        trace_dir=tmp_path / "traces",
        chunk_size=100,
    )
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
    assert answer.json()["latency_ms"] >= 0
    assert answer.json()["citations"][0]["source"] == "notes.md"
    assert answer.json()["diagnostics"] == []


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
    assert payload["benchmark_documents"] == 8
    assert payload["benchmark_queries"] == 13
    assert "bm25" in payload["results"]
    assert "recall@1" in payload["results"]["bm25"]["metrics"]
    history = client.get("/experiments/history")
    assert history.status_code == 200
    assert len(history.json()) == 1



def test_experiment_detail_returns_saved_record(tmp_path):
    run_id = "a" * 32
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    record = {
        "run_id": run_id,
        "name": "bm25",
        "created_at": "2026-01-01T00:00:00+00:00",
        "config": {"strategy": "bm25"},
        "metrics": {"recall@1": 0.5},
        "query_results": [{"query": "What is BM25?", "retrieved": []}],
    }
    (run_dir / f"{run_id}.json").write_text(json.dumps(record), encoding="utf-8")
    client = TestClient(create_app(experiment_dir=run_dir))

    response = client.get(f"/experiments/{run_id}")

    assert response.status_code == 200
    assert response.json() == record


def test_experiment_detail_rejects_invalid_and_missing_ids(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))

    assert client.get("/experiments/../../secrets").status_code in {400, 404}
    assert client.get(f"/experiments/{'b' * 32}").status_code == 404


def test_experiment_compare_reports_metric_and_query_deltas(tmp_path):
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    first_id, second_id = "1" * 32, "2" * 32
    first = {
        "run_id": first_id, "name": "bm25", "config": {"strategy": "bm25"},
        "metrics": {"recall@1": 0.4, "mean_latency_ms": 10.0},
        "query_results": [{
            "query": "What is BM25?", "metrics": {"recall@1": 0.0},
            "missed_relevant_chunk_ids": ["chunk-a"], "latency_ms": 10.0,
        }],
    }
    second = {
        "run_id": second_id, "name": "hybrid", "config": {"strategy": "hybrid"},
        "metrics": {"recall@1": 0.8, "mean_latency_ms": 12.0},
        "query_results": [{
            "query": "What is BM25?", "metrics": {"recall@1": 1.0},
            "missed_relevant_chunk_ids": [], "latency_ms": 12.0,
        }],
    }
    for record in (first, second):
        (run_dir / f"{record['run_id']}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    client = TestClient(create_app(experiment_dir=run_dir))

    response = client.post(
        "/experiments/compare", json={"run_ids": [first_id, second_id]}
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["metrics"]["recall@1"]["delta"] == 0.4
    assert payload["metrics"]["mean_latency_ms"]["delta"] == 2.0
    assert payload["query_comparison"][0]["metric_deltas"]["recall@1"] == 1.0
    assert payload["query_comparison"][0]["first_missed"] == ["chunk-a"]
    assert payload["query_comparison"][0]["second_missed"] == []
    assert payload["attribution"]["configuration_changes"] == [
        {"parameter": "strategy", "first": "bm25", "second": "hybrid"}
    ]
    assert payload["attribution"]["query_outcomes"][0]["first_missed_count"] == 1
    assert payload["attribution"]["query_outcomes"][0]["second_missed_count"] == 0
    assert "not proof" in payload["attribution"]["interpretation_note"]


def test_experiment_compare_requires_two_distinct_runs(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))
    response = client.post("/experiments/compare", json={"run_ids": ["a" * 32, "a" * 32]})
    assert response.status_code == 422



def test_bm25_ablation_endpoint_saves_multiple_configurations(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))

    response = client.post(
        "/experiments/ablation",
        json={
            "strategy": "bm25",
            "chunk_sizes": [250, 500],
            "chunk_overlaps": [0],
            "top_k": 5,
            "rrf_constants": [60],
            "rerank": False,
            "candidate_ks": [20],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["configurations_run"] == 2
    assert len(payload["results"]) == 2
    assert "source_recall@1" in payload["results"][0]["metrics"]
    assert "source_ndcg@3" in payload["results"][0]["metrics"]
    assert "source_mrr" in payload["results"][0]["metrics"]
    assert "passage_recall@1" in payload["results"][0]["metrics"]
    assert "passage_ndcg@3" in payload["results"][0]["metrics"]
    assert "passage_mrr" in payload["results"][0]["metrics"]
    assert "passage_coverage@1" in payload["results"][0]["metrics"]
    assert "passage_complete_recall@3" in payload["results"][0]["metrics"]
    assert "ground_truth_note" in payload
    detail = client.get(f"/experiments/{payload['results'][0]['run_id']}")
    assert detail.status_code == 200
    query = detail.json()["query_results"][0]
    assert query["failure_categories"]
    assert query["diagnostic_notes"]
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_ablation_endpoint_rejects_invalid_chunk_overlap(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))

    response = client.post(
        "/experiments/ablation",
        json={
            "strategy": "bm25",
            "chunk_sizes": [100],
            "chunk_overlaps": [100],
            "rrf_constants": [60],
            "candidate_ks": [20],
        },
    )

    assert response.status_code == 422


def test_optimization_recommendations_endpoint_ranks_saved_runs(tmp_path):
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    records = [
        {
            "run_id": "a" * 32, "name": "quality", "config": {"strategy": "bm25"},
            "metrics": {"passage_coverage@3": 0.9, "mean_latency_ms": 30.0},
        },
        {
            "run_id": "b" * 32, "name": "fast", "config": {"strategy": "bm25"},
            "metrics": {"passage_coverage@3": 0.7, "mean_latency_ms": 10.0},
        },
    ]
    for record in records:
        (run_dir / f"{record['run_id']}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    client = TestClient(create_app(experiment_dir=run_dir))

    response = client.post(
        "/experiments/recommend",
        json={"quality_metric": "passage_coverage@3", "max_latency_ms": 20},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["eligible_runs"] == 1
    assert payload["best_quality"]["run_id"] == "b" * 32
    assert payload["fastest"]["run_id"] == "b" * 32



def test_repeated_experiment_endpoint_saves_grouped_runs(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))

    response = client.post(
        "/experiments/repeat",
        json={
            "strategy": "bm25",
            "top_k": 3,
            "repetitions": 2,
            "warmup_runs": 0,
            "seed": 7,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["repetitions"] == 2
    assert len(payload["run_ids"]) == 2
    assert "recall@1" in payload["summary"]
    assert "median" in payload["query_latency_ms"]
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_repeated_experiment_endpoint_validates_limits(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))

    response = client.post(
        "/experiments/repeat",
        json={"strategy": "bm25", "repetitions": 11},
    )

    assert response.status_code == 422


def test_statistical_compare_endpoint_uses_repeated_run_groups(tmp_path):
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    for group, values in [
        ("baseline", [0.0, 0.5, 0.0]),
        ("candidate", [0.5, 1.0, 0.5]),
    ]:
        for repetition in range(2):
            record = {
                "run_id": f"{group}-{repetition}",
                "name": group,
                "created_at": f"2026-12-13T00:0{repetition}:00+00:00",
                "config": {"strategy": group},
                "metrics": {"recall@1": sum(values) / len(values)},
                "metadata": {
                    "run_group_id": group,
                    "repetition_index": repetition + 1,
                },
                "query_results": [
                    {"query": f"q{index}", "metrics": {"recall@1": value}}
                    for index, value in enumerate(values)
                ],
            }
            (run_dir / f"{group}-{repetition}.json").write_text(
                json.dumps(record), encoding="utf-8"
            )

    client = TestClient(create_app(experiment_dir=run_dir))
    response = client.post(
        "/experiments/statistical-compare",
        json={
            "first_group_id": "baseline",
            "second_group_id": "candidate",
            "metric": "recall@1",
            "bootstrap_samples": 500,
            "seed": 3,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["paired_query_count"] == 3
    assert payload["mean_paired_difference"] == 0.5
    assert payload["bootstrap_p_value"] < 0.01


def test_statistical_compare_endpoint_rejects_unknown_group(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))
    response = client.post(
        "/experiments/statistical-compare",
        json={
            "first_group_id": "missing-a",
            "second_group_id": "missing-b",
            "metric": "recall@1",
        },
    )
    assert response.status_code == 422


def test_query_returns_trace_and_trace_can_be_inspected(tmp_path):
    client, _ = make_client(tmp_path)
    client.post(
        "/documents/upload",
        files={"file": ("trace.txt", b"RAG combines retrieval and generation.", "text/plain")},
    )
    response = client.post("/query", json={"question": "What does RAG combine?"})
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["trace_id"]) == 32
    assert [stage["name"] for stage in payload["stages"]] == [
        "retrieval", "score_filter", "prompt_construction", "generation"
    ]
    assert payload["stages"][0]["details"]["strategy"] == "FakeRetriever"
    assert payload["stages"][0]["details"]["returned_count"] == 1
    trace = client.get(f"/traces/{payload['trace_id']}")
    assert trace.status_code == 200
    assert trace.json()["trace_id"] == payload["trace_id"]


def test_trace_endpoint_rejects_unknown_and_invalid_ids(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/traces/not-a-trace").status_code == 400
    assert client.get(f"/traces/{'a' * 32}").status_code == 404


def test_trace_history_persists_across_api_instances(tmp_path):
    trace_dir = tmp_path / "trace-store"
    client, _ = make_client(tmp_path)
    # Rebuild the app with an explicit trace directory for this test.
    app = create_app(
        RAGPipeline(FakeRetriever(), FakeGenerator()),
        upload_dir=tmp_path / "uploads-persistent",
        trace_dir=trace_dir,
        chunk_size=100,
    )
    first = TestClient(app)
    first.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )
    result = first.post("/query", json={"question": "What does RAG combine?"})
    assert result.status_code == 200

    restarted = TestClient(create_app(trace_dir=trace_dir))
    history = restarted.get("/traces")
    assert history.status_code == 200
    assert history.json()["summary"]["trace_count"] == 1
    assert history.json()["traces"][0]["trace_id"] == result.json()["trace_id"]


def test_failed_query_persists_error_trace(tmp_path):
    class BrokenGenerator:
        def generate(self, prompt):
            raise RuntimeError("simulated generation failure")

    trace_dir = tmp_path / "trace-store"
    app = create_app(
        RAGPipeline(FakeRetriever(), BrokenGenerator()),
        upload_dir=tmp_path / "uploads",
        trace_dir=trace_dir,
        chunk_size=100,
    )
    client = TestClient(app)
    client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )
    response = client.post("/query", json={"question": "What does RAG combine?"})
    assert response.status_code == 502
    trace_id = response.headers["X-Trace-ID"]
    trace = client.get(f"/traces/{trace_id}")
    assert trace.status_code == 200
    assert trace.json()["status"] == "error"
    assert trace.json()["error"]["type"] == "RuntimeError"


def test_query_returns_and_persists_generation_usage(tmp_path):
    from raglab.rag import GenerationResult, GenerationUsage

    class UsageGenerator:
        def generate(self, prompt):
            return "The document says this is a test [S1]."

        def generate_with_usage(self, prompt):
            return GenerationResult(
                text="The document says this is a test [S1].",
                usage=GenerationUsage(
                    prompt_tokens=80,
                    completion_tokens=12,
                    total_tokens=92,
                    provider="openai",
                    model="test-model",
                    estimated_cost_usd=0.00003,
                ),
            )

    retriever = FakeRetriever()
    app = create_app(
        RAGPipeline(retriever, UsageGenerator()),
        upload_dir=tmp_path / "uploads",
        trace_dir=tmp_path / "traces",
        chunk_size=100,
    )
    client = TestClient(app)
    client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )
    response = client.post("/query", json={"question": "What does RAG combine?"})

    assert response.status_code == 200
    assert response.json()["generation_usage"]["prompt_tokens"] == 80
    trace = client.get(f"/traces/{response.json()['trace_id']}").json()
    assert trace["generation_usage"]["estimated_cost_usd"] == 0.00003


def test_trace_tradeoffs_endpoint_groups_queries_by_active_configuration(tmp_path):
    client, _ = make_client(tmp_path)
    client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )
    first = client.post("/query", json={"question": "What does RAG combine?"})
    assert first.status_code == 200

    response = client.get("/traces/tradeoffs")
    assert response.status_code == 200
    payload = response.json()
    assert payload["group_count"] == 1
    group = payload["groups"][0]
    assert group["configuration"]["configuration"]["strategy"] == "custom"
    assert group["trace_count"] == 1
    assert group["mean_latency_ms"] >= 0
    assert group["citation_rate"] == 1.0
    assert group["mean_estimated_cost_usd"] is None


def test_trace_tradeoffs_endpoint_validates_limit(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/traces/tradeoffs", params={"limit": 0})
    assert response.status_code == 422


def test_trace_answer_evaluation_persists_reference_and_reviewed_grounding(tmp_path):
    from raglab.rag import GenerationResult, GenerationUsage

    class UsageGenerator:
        def generate(self, prompt):
            return "RAG combines retrieval and generation [S1]."

        def generate_with_usage(self, prompt):
            return GenerationResult(
                text="RAG combines retrieval and generation [S1].",
                usage=GenerationUsage(
                    prompt_tokens=50,
                    completion_tokens=10,
                    total_tokens=60,
                    provider="test",
                    model="test-model",
                    estimated_cost_usd=0.002,
                ),
            )

    retriever = FakeRetriever()
    app = create_app(
        RAGPipeline(retriever, UsageGenerator()),
        upload_dir=tmp_path / "uploads",
        trace_dir=tmp_path / "traces",
        chunk_size=100,
    )
    client = TestClient(app)
    client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )
    query = client.post("/query", json={"question": "What does RAG combine?"})
    assert query.status_code == 200
    trace_id = query.json()["trace_id"]
    chunk_id = query.json()["citations"][0]["chunk_id"]

    evaluated = client.post(
        f"/traces/{trace_id}/evaluate",
        json={
            "reference_answer": "RAG combines retrieval and generation.",
            "claim_assessments": [
                {
                    "claim": "RAG combines retrieval and generation.",
                    "is_supported": True,
                    "evidence_chunk_ids": [chunk_id],
                }
            ],
        },
    )
    assert evaluated.status_code == 200
    result = evaluated.json()["answer_evaluation"]
    assert result["citation_validity"] is True
    assert result["answer_relevance"]["f1"] > 0.9
    assert result["claim_grounding"]["faithfulness"] == 1.0
    assert result["estimated_cost_usd"] == 0.002
    assert result["cost_per_supported_claim_usd"] == 0.002

    persisted = client.get(f"/traces/{trace_id}").json()
    assert persisted["answer_evaluation"] == result
    assert persisted["answer"] == "RAG combines retrieval and generation [S1]."


def test_trace_answer_evaluation_rejects_unknown_trace_and_invalid_evidence(tmp_path):
    client, retriever = make_client(tmp_path)
    assert client.post(
        f"/traces/{'a' * 32}/evaluate", json={}
    ).status_code == 404

    client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"RAG combines retrieval and generation.", "text/markdown")},
    )
    query = client.post("/query", json={"question": "What does RAG combine?"})
    trace_id = query.json()["trace_id"]
    response = client.post(
        f"/traces/{trace_id}/evaluate",
        json={
            "claim_assessments": [
                {
                    "claim": "Unsupported evidence reference.",
                    "is_supported": True,
                    "evidence_chunk_ids": ["not-a-real-chunk"],
                }
            ]
        },
    )
    assert response.status_code == 200
    grounding = response.json()["answer_evaluation"]["claim_grounding"]
    assert grounding["faithfulness"] == 0.0
    assert grounding["invalid_evidence_claims"] == ["Unsupported evidence reference."]



def test_generation_benchmark_endpoint_runs_reference_dataset(tmp_path):
    from raglab.api import create_app

    pipeline = RAGPipeline(FakeRetriever(), FakeGenerator())
    client = TestClient(create_app(
        pipeline,
        upload_dir=tmp_path / "uploads",
        experiment_dir=tmp_path / "experiments",
        chunk_size=100,
    ))
    response = client.post(
        "/experiments/generation-run",
        json={"strategies": ["bm25"], "top_k": 3, "dataset": "reference"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"] == "reference"
    assert payload["question_count"] == 8
    assert "bm25" in payload["results"]
    assert "mean_latency_ms" in payload["results"]["bm25"]["metrics"]
    assert len(list((tmp_path / "experiments" / "generation").glob("*.json"))) == 1


def test_generation_benchmark_requires_configured_pipeline(tmp_path):
    client = TestClient(create_app(experiment_dir=tmp_path / "runs"))
    response = client.post("/experiments/generation-run", json={"strategies": ["bm25"]})
    assert response.status_code == 503



def test_unified_experiment_report_endpoint_combines_saved_records(tmp_path):
    from raglab.observability import save_trace

    experiment_dir = tmp_path / "experiments"
    generation_dir = experiment_dir / "generation"
    generation_dir.mkdir(parents=True)
    config = {"strategy": "bm25", "top_k": 5, "rerank": False}
    retrieval_id = "1" * 32
    (experiment_dir / f"{retrieval_id}.json").write_text(json.dumps({
        "run_id": retrieval_id, "name": "bm25", "config": config,
        "metrics": {"recall@5": 0.8}, "query_results": [{"query": "q"}],
    }), encoding="utf-8")
    (generation_dir / "generation.json").write_text(json.dumps({
        "run_id": "generation-1", "name": "bm25", "configuration": config,
        "benchmark_id": "benchmark-1", "question_count": 8,
        "metrics": {"answer_relevance_f1_mean": 0.7},
    }), encoding="utf-8")
    trace_dir = tmp_path / "traces"
    save_trace({
        "trace_id": "2" * 32, "configuration": config, "status": "success",
        "answer_evaluation": {
            "claim_grounding": {"faithfulness": 1.0},
            "answer_relevance": {"f1": 0.9},
        },
    }, trace_dir)

    client = TestClient(create_app(
        experiment_dir=experiment_dir,
        trace_dir=trace_dir,
    ))
    response = client.get("/experiments/report")
    assert response.status_code == 200
    report = response.json()
    assert report["configuration_count"] == 1
    row = report["configurations"][0]
    assert row["retrieval_run_count"] == 1
    assert row["generation_run_count"] == 1
    assert row["mean_reviewed_faithfulness"] == 1.0
    assert row["mean_reviewed_answer_relevance_f1"] == 0.9


def test_readiness_reports_http_service_and_pipeline_state():
    client = TestClient(create_app())
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "pipeline_configured": False,
        "query_service_available": False,
    }


def test_uploaded_document_is_restored_into_new_pipeline(tmp_path):
    upload_dir = tmp_path / "uploads"
    first_client, _ = make_client(tmp_path)
    first_client.post(
        "/documents/upload",
        files={"file": ("restart-notes.md", b"Persistent BM25 evidence after restart.", "text/markdown")},
    )

    second_retriever = FakeRetriever()
    second_pipeline = RAGPipeline(second_retriever, FakeGenerator())
    second_client = TestClient(create_app(
        second_pipeline, upload_dir=upload_dir, experiment_dir=tmp_path / "runs",
        chunk_size=100,
    ))

    documents = second_client.get("/documents")
    assert documents.status_code == 200
    assert documents.json()[0]["filename"] == "restart-notes.md"
    assert len(second_retriever.chunks) == 1
    answer = second_client.post("/query", json={"question": "What evidence persists?"})
    assert answer.status_code == 200
    assert answer.json()["citations"][0]["source"] == "restart-notes.md"


def test_environment_can_enable_local_pipeline_without_paid_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGLAB_ENABLE_DEFAULT_PIPELINE", "true")
    monkeypatch.setenv("RAGLAB_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAGLAB_EXPERIMENT_DIR", str(tmp_path / "runs"))
    client = TestClient(create_app())

    readiness = client.get("/ready").json()
    assert readiness["pipeline_configured"] is True
    upload = client.post(
        "/documents/upload",
        files={"file": ("local.md", b"BM25 is a keyword retrieval algorithm.", "text/markdown")},
    )
    assert upload.status_code == 201
    answer = client.post("/query", json={"question": "What is BM25?"})
    assert answer.status_code == 200
    assert "BM25" in answer.json()["answer"]
    assert answer.json()["citations"][0]["source"] == "local.md"


def test_api_key_protects_application_routes_but_not_health(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGLAB_API_KEY", "test-secret-key")
    monkeypatch.setenv("RAGLAB_REQUIRE_API_KEY", "true")
    monkeypatch.setenv("RAGLAB_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAGLAB_EXPERIMENT_DIR", str(tmp_path / "runs"))
    client = TestClient(create_app())

    assert client.get("/health").status_code == 200
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "test-secret-key"}).status_code == 200
    assert client.get("/documents", headers={"Authorization": "Bearer test-secret-key"}).status_code == 200


def test_required_api_key_fails_fast_when_missing(monkeypatch):
    monkeypatch.setenv("RAGLAB_REQUIRE_API_KEY", "true")
    monkeypatch.delenv("RAGLAB_API_KEY", raising=False)
    import pytest

    with pytest.raises(ValueError, match="RAGLAB_API_KEY is required"):
        create_app()


def test_query_can_be_limited_to_selected_documents(tmp_path):
    client, _ = make_client(tmp_path)
    first = client.post(
        "/documents/upload",
        files={"file": ("first.txt", b"First document evidence.", "text/plain")},
    ).json()
    client.post(
        "/documents/upload",
        files={"file": ("second.txt", b"Second document evidence.", "text/plain")},
    )

    response = client.post(
        "/query",
        json={"question": "What is in the document?", "document_ids": [first["document_id"]]},
    )

    assert response.status_code == 200
    assert [item["source"] for item in response.json()["citations"]] == ["first.txt"]


def test_delete_document_removes_file_and_rebuilds_index(tmp_path):
    client, retriever = make_client(tmp_path)
    uploaded = client.post(
        "/documents/upload",
        files={"file": ("remove-me.txt", b"Document that should be removed.", "text/plain")},
    ).json()
    client.post(
        "/documents/upload",
        files={"file": ("keep-me.txt", b"Document that should remain.", "text/plain")},
    )

    response = client.delete(f"/documents/{uploaded['document_id']}")

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    remaining = client.get("/documents").json()
    assert [item["filename"] for item in remaining] == ["keep-me.txt"]
    assert len(client.app.state.pipeline.retriever.chunks) == 1
    assert client.post(
        "/query",
        json={"question": "What is here?", "document_ids": [uploaded["document_id"]]},
    ).status_code == 404


def test_delete_unknown_document_returns_404(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.delete(f"/documents/{'a' * 32}").status_code == 404



def test_query_selection_distinguishes_documents_with_the_same_filename(tmp_path):
    client, _ = make_client(tmp_path)
    first = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Evidence about apples.", "text/plain")},
    ).json()
    client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Evidence about oranges.", "text/plain")},
    )

    response = client.post(
        "/query",
        json={
            "question": "What evidence is available?",
            "document_ids": [first["document_id"]],
        },
    )

    assert response.status_code == 200
    assert response.json()["citations"]
    assert all(
        citation["text"] == "Evidence about apples."
        for citation in response.json()["citations"]
    )
