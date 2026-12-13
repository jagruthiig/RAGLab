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

The API also reads these settings directly from its process environment when
created with the default `create_app()` arguments. Explicit arguments passed to
`create_app()` take precedence over environment defaults.

## Important current limitation

The container starts the HTTP API and dashboard, but the module-level API app is
created without a retrieval pipeline or text generator. Therefore /ready means
the HTTP service is responsive; it does **not** mean document Q&A is configured.
The health payload exposes `pipeline_configured` and
`query_service_available`. Query and upload endpoints return a service-unavailable
response until an application supplies a configured `RAGPipeline`. This setup is
useful for packaging and API/benchmark exploration, not a claim of a fully
configured production inference deployment.

The current index is in memory. Uploaded files persist in the volume, but the
index is not automatically rebuilt after a container restart. Re-indexing and
persistent vector storage remain separate work.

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
