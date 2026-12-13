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
| `RAGLAB_GENERATOR` | `extractive` | `extractive` or `openai` |
| `RAGLAB_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model when selected |
| `OPENAI_API_KEY` | unset | Provider credential; required for OpenAI generation |
| `RAGLAB_API_KEY` | unset | Shared API key; when set, protects application endpoints |
| `RAGLAB_REQUIRE_API_KEY` | `false` | Fail startup unless an API key is configured |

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


## Authentication and public deployment

The local Compose defaults are intended for development. Before exposing the
application through a public reverse proxy, configure a high-entropy shared key
in the server's secret environment and set:

```env
RAGLAB_API_KEY=replace-with-a-long-random-secret
RAGLAB_REQUIRE_API_KEY=true
```

The API accepts the key in the X-API-Key header or as a Bearer token. The
Streamlit server forwards the same key to the API. Health and readiness probes
remain public so container orchestration can monitor the service. OpenAPI docs
are also public by default; disable or restrict them at the reverse proxy for
a public deployment. This shared key is a basic service gate, not user-level
identity, roles, or per-user authorization.

Compose binds both application ports to 127.0.0.1. Put a TLS-enabled reverse
proxy in front of them and expose only the proxy. Configure the proxy to
restrict access to the dashboard too. Store secrets in the hosting platform's
secret manager, not in the repository or image.

For OpenAI generation, set RAGLAB_GENERATOR=openai and OPENAI_API_KEY. Keep
RAGLAB_API_KEY and OPENAI_API_KEY distinct. The default extractive provider
does not call an external model and is suitable for smoke tests, not production
answer synthesis.

## Runtime and persistence constraints

The current API uses an in-memory retrieval index rebuilt from uploaded files
at startup. Run a single API replica with a persistent writable volume mounted
at the configured upload and experiment paths. Multiple API replicas would
have independent in-memory indexes and inconsistent document visibility.
Use scheduled volume backups and test restoration before relying on this data.
The JSON trace and experiment stores are appropriate for a small single-node
deployment, not high-write multi-user workloads. Move to a shared database and
persistent vector store before horizontal scaling.

The container runs as an unprivileged user. The default image includes the API,
dashboard, and OpenAI client; dense retrieval and cross-encoder reranking need
the optional embeddings dependencies and model storage/network planning.


## Backup and restore

Compose mounts a separate persistent volume at /app/backups. Create a ZIP
snapshot of uploaded source files, experiment records, and traces with:

```powershell
docker compose exec api python scripts/backup_data.py --upload-dir /app/data/uploads --experiment-dir /app/reports/experiments --output-dir /app/backups
```

List archives with:

```powershell
docker compose exec api ls -lh /app/backups
```

Copy an archive out of the container with Docker Desktop or the Docker CLI,
and store an off-host copy. A backup kept only in the same Docker host is not
a disaster-recovery plan.

To restore an archive, stop the API first so it cannot serve a stale in-memory
index. Copy the archive into /app/backups, then run:

```powershell
docker compose stop api
docker compose run --no-deps --entrypoint python api scripts/restore_data.py /app/backups/backup.zip --upload-dir /app/data/uploads --experiment-dir /app/reports/experiments
docker compose up -d api
```

Restoration refuses to overwrite existing files unless --overwrite is passed.
The restore utility rejects path traversal and symbolic-link entries. Take a
fresh backup before any restore, and verify the restored document list and
queries after the API has rebuilt its index.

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
