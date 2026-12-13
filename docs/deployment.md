# Running RAGLab with Docker Compose

The Compose setup starts the FastAPI service and Streamlit dashboard. It keeps
uploaded documents and experiment/trace records in named Docker volumes so they
survive container recreation.

## Start

Install Docker Desktop (or Docker Engine with the Compose plugin), then run from
the repository root:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Open the dashboard at http://localhost:8501 and the API documentation at
http://localhost:8000/docs. The API liveness endpoint is
http://localhost:8000/health; the Compose health check uses /ready.

## Runtime settings

| Variable | Default | Purpose |
|---|---:|---|
| `RAGLAB_UPLOAD_DIR` | `data/uploads` | Uploaded document storage |
| `RAGLAB_EXPERIMENT_DIR` | `reports/experiments` | Experiment and trace storage |
| `RAGLAB_TRACE_DIR` | unset | Optional separate trace directory |
| `RAGLAB_CHUNK_SIZE` | `500` | Character chunk size |
| `RAGLAB_CHUNK_OVERLAP` | `50` | Character overlap |
| `RAGLAB_API_URL` | `http://127.0.0.1:8000` | Dashboard's backend URL |
| `RAGLAB_RETRIEVAL_STRATEGY` | `bm25` | Built-in local retrieval strategy |
| `RAGLAB_TOP_K` | `5` | Number of retrieved chunks |
| `RAGLAB_ENABLE_DEFAULT_PIPELINE` | `true` in Compose | Enable the built-in local pipeline |

The API also reads these settings directly from its process environment when
created with the default `create_app()` arguments. Explicit arguments passed to
`create_app()` take precedence over environment defaults.

## Local pipeline and restart recovery

The Compose configuration enables a no-paid-API local pipeline by default:

- Retrieval: BM25 keyword ranking.
- Generation: a deliberately simple extractive baseline that returns the first retrieved evidence passage with its citation label.
- Embeddings/model downloads: not required.

This baseline proves the ingestion, retrieval, citation, and persistence path works end to end. It is **not** an LLM and does not synthesize or paraphrase an answer. Use it as a local smoke-test mode, not as a measure of generative answer quality.

The API stores each uploaded document and a small sidecar JSON file containing its original filename. When a pipeline is configured, application startup scans the upload directory, reloads supported .txt and .md files, recreates chunks using the configured chunk size/overlap, and adds them to the in-memory retriever. The document files remain the source of truth; the index is rebuilt rather than serialized.

Set RAGLAB_ENABLE_DEFAULT_PIPELINE=false to start the API without the built-in pipeline. The Python create_app() default remains disabled so tests and custom applications can inject their own pipeline. Docker Compose defaults it to true. The built-in factory currently supports RAGLAB_RETRIEVAL_STRATEGY=bm25 and RAGLAB_TOP_K only; dense and hybrid startup require an embedding model and are not silently enabled.

## Before public deployment

- Configure a real retriever and generator in an application entry point.
- Add authentication and authorization; the current API is not protected.
- Put TLS and a trusted reverse proxy in front of the services.
- Set upload limits and storage retention appropriate to your environment.
- Treat saved traces as sensitive: they can contain user questions, generated
  answers, and retrieved passage text.
- Add monitoring, backups, and a persistent index before relying on this for
  production traffic.

Do not expose the default Compose ports directly to an untrusted network.
