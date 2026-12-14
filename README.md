# RAGLab — Retrieval-Augmented Generation Engineering Lab

[![CI](https://github.com/jagruthiig/RAGLab/actions/workflows/ci.yml/badge.svg)](https://github.com/jagruthiig/RAGLab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**RAGLab is an interactive engineering workspace for building, inspecting, benchmarking, and evaluating retrieval-augmented generation (RAG) pipelines.**

Instead of treating RAG as a black box, this project exposes the stages that influence answer quality: document ingestion, chunking, retrieval, ranking, evidence selection, generation, and evaluation. You can change retrieval strategies, inspect the evidence returned for a question, and compare experiment results.

## Why this project?

A RAG system can produce a convincing answer while retrieving incomplete or irrelevant evidence. RAGLab helps investigate *where* that happens and *why* by making retrieval decisions and evaluation results visible.

## Core capabilities

| Area | What is implemented |
|---|---|
| Document ingestion | Upload UTF-8 plain-text and Markdown files |
| Chunking | Split documents into configurable, overlapping chunks |
| Retrieval | BM25 keyword, dense vector, and hybrid retrieval |
| Ranking | Reciprocal Rank Fusion (RRF) and optional cross-encoder reranking |
| Answers | Evidence-backed extractive baseline; optional OpenAI generator |
| Transparency | Source passages, citation labels, per-question diagnostics, and pipeline traces |
| Evaluation | Recall@K, MRR, nDCG@K, answer-overlap and citation-oriented checks |
| Experiments | Included benchmark, saved runs, and side-by-side retrieval comparisons |

## Technology

- **Backend:** Python, FastAPI
- **Interactive UI:** Streamlit
- **Retrieval:** BM25, Sentence Transformers embeddings, cosine similarity, Reciprocal Rank Fusion
- **Optional reranking:** Sentence Transformers cross-encoder
- **Testing and quality:** pytest, Ruff, GitHub Actions
- **Packaging and deployment:** Python packaging, Docker, Docker Compose

## Important scope notes

- The default local pipeline uses BM25 and an extractive answer baseline; an OpenAI API key is not required.
- Dense retrieval and cross-encoder reranking are optional and require model dependencies.
- The current upload flow supports UTF-8 `.txt` and `.md` files. PDF ingestion is not implemented.
- The retrieval index is in memory and rebuilt from the configured document directory at API startup; this is not a persistent vector database.
- The checked-in benchmark contains eight documents and thirteen questions. It is a development/demo benchmark, not a held-out dataset or evidence of general performance.

## Contents

- [Architecture](#how-the-pieces-fit-together)
- [Run locally](#run-raglab-locally)
- [Try the dashboard](#try-it-in-the-dashboard)
- [Benchmark retrieval](#run-the-included-benchmark)
- [Tests and lint](#run-the-tests)
- [Optional OpenAI generator](#optional-use-an-openai-generator)
- [Docker Compose](#optional-run-with-docker-compose)
- [Project layout](#project-layout)
- [Implementation details and limits](#a-few-implementation-details-and-limits)
- [Full documentation](#documentation)

RAGLab is designed as a learning and experimentation project: the goal is to make RAG pipeline behavior measurable and explainable, not to claim production-scale performance.

---

## How the pieces fit together

```text
       .txt / .md documents
                |
                v
          Load documents
                |
                v
          Split into chunks
                |
        +-------+--------+
        |                |
        v                v
   Dense retrieval   BM25 retrieval
        |                |
        +-------+--------+
                |
                v
        Hybrid ranking (RRF)
                |
                v
        Optional reranking
                |
                v
       Retrieved evidence
                |
                v
       Answer + citations
                |
                v
      Evaluation and traces
```

The API is built with FastAPI and the browser interface uses Streamlit. The retrieval and evaluation components can also be used directly from Python.

---

## Run RAGLab locally

These instructions run the API and dashboard on your own computer. You do not need Docker or a paid model API for the default setup.

### 1. What you need

- Python **3.10 or newer**
- Git
- A terminal (PowerShell on Windows, Terminal on macOS/Linux)

### 2. Download the project

Open a terminal and run:

```bash
git clone https://github.com/jagruthiig/RAGLab.git
cd RAGLab
```

### 3. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` at the start of your terminal prompt.

### 4. Install the project

From the repository root, install the API, dashboard, and development dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[api,dashboard,dev]"
```

This installs RAGLab in editable mode. You can run the app and tests without separately setting a Python path.

### 5. Start the API

The local API needs the built-in pipeline enabled. Without this setting, FastAPI can start and report that it is healthy, but document uploads and questions will return a `503 RAG pipeline is not configured` error.

**Windows PowerShell**

```powershell
$env:RAGLAB_ENABLE_DEFAULT_PIPELINE = "true"
python -m uvicorn raglab.api:app --reload
```

**macOS / Linux**

```bash
export RAGLAB_ENABLE_DEFAULT_PIPELINE=true
python -m uvicorn raglab.api:app --reload
```

Keep this terminal open. The default pipeline uses BM25 retrieval and a simple extractive answer baseline, so no OpenAI API key or model download is needed.

The API should be available at:

- API: http://127.0.0.1:8000
- Interactive API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

The default local configuration starts with BM25 retrieval and an extractive answer baseline. It does not need an OpenAI API key.

### 6. Start the dashboard

Open a **second terminal**. Navigate to the same RAGLab folder and activate the virtual environment again.

Windows PowerShell:

```powershell
cd path\to\RAGLab
.venv\Scripts\Activate.ps1
python -m streamlit run streamlit_app.py
```

macOS / Linux:

```bash
cd path/to/RAGLab
source .venv/bin/activate
python -m streamlit run streamlit_app.py
```

Streamlit will print a local URL. Open:

**http://localhost:8501**

Leave both terminals running while you use the app: the dashboard sends requests to the FastAPI backend.

### Check that the backend is running

Before opening the dashboard, visit **http://127.0.0.1:8000/health** in your browser. You should see a JSON health response from the API. You can also open **http://127.0.0.1:8000/docs** to confirm that the FastAPI documentation loads.

In PowerShell, you can check it with:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

If the health URL does not respond, the dashboard will show an error such as:

```text
Could not reach http://127.0.0.1:8000. Is FastAPI running?
```

This usually means the API server is not running, is running on a different port, or the dashboard is pointed at the wrong address. It does not usually mean Streamlit itself failed to start.

To fix it:

1. Go back to the first terminal and make sure the API command is still running. If it has stopped, activate `.venv` and start it again with `python -m uvicorn raglab.api:app --reload`.
2. Keep that terminal open. Do not close it while using the dashboard.
3. In the second terminal, start Streamlit with `python -m streamlit run streamlit_app.py`.
4. In the dashboard's **FastAPI URL** field in the left sidebar, use `http://127.0.0.1:8000` unless you deliberately started the API on another address or port.
5. Refresh the dashboard page.

If you changed the API port, update the **FastAPI URL** field to match it. If you configured API-key protection, set the same `RAGLAB_API_KEY` environment variable before starting both processes.

To stop the app, press **Ctrl+C** in each terminal.

---

## Try it in the dashboard

Once the dashboard is open:

1. Go to **Upload** and choose a UTF-8 `.txt` or `.md` file from your computer.
2. Select **Upload and index**. RAGLab splits the document into chunks and adds them to the active retriever.
3. Open **Ask**, enter a question that the document should answer, and select **Get answer**.
4. Inspect the answer, source citations, retrieved evidence, and pipeline trace.
5. Open **Documents** to see the files in the API's configured document library. Uploaded files are stored locally and are reloaded when the API starts with a configured pipeline.
6. Open **Retrieval lab** to change the retrieval method or run the fixed benchmark.

The default extractive generator returns an evidence passage with a citation. It is a simple baseline for checking the retrieval flow, not an LLM-generated response.

## Run the included benchmark

RAGLab includes a small development benchmark in `data/benchmark/` with eight documents and thirteen questions. It is useful for checking that the experiment workflow runs and for comparing retrieval methods on the same questions. It is not a held-out test set and should not be used to claim that one method is universally better.

The runner compares BM25, dense, and hybrid retrieval, so install the optional embeddings dependency first:

```bash
python -m pip install -e ".[embeddings]"
```

Then validate the benchmark annotations and run it:

```bash
python scripts/validate_benchmark.py
python scripts/run_benchmark.py
```

The runner saves experiment records under `reports/experiments/`. The first dense or reranking run may download a model, so it can take longer and needs an internet connection.

## Run the tests

Install the development dependencies if you have not already:

```bash
python -m pip install -e ".[dev,api,dashboard]"
```

Run the full test suite:

```bash
python -m pytest -q
```

Run the linter:

```bash
ruff check src tests scripts streamlit_app.py
```

## Optional: use an OpenAI generator

The default extractive generator works locally without a paid API. If you want RAGLab to use the OpenAI chat generator instead, install the generation extra and set the required environment variables **before starting the API**.

**Windows PowerShell**

```powershell
python -m pip install -e ".[generation]"
$env:RAGLAB_GENERATOR = "openai"
$env:OPENAI_API_KEY = "your-openai-api-key"
python -m uvicorn raglab.api:app --reload
```

**macOS / Linux**

```bash
python -m pip install -e ".[generation]"
export RAGLAB_GENERATOR=openai
export OPENAI_API_KEY="your-openai-api-key"
python -m uvicorn raglab.api:app --reload
```

Keep your API key private. Do not commit it to Git or paste it into source files. The OpenAI generator makes requests to the provider and may incur usage charges.

## Optional: run with Docker Compose

If you have Docker Desktop (or Docker Engine with the Compose plugin), you can start the API and dashboard together.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
docker compose up --build -d
```

**macOS / Linux**

```bash
cp .env.example .env
docker compose up --build -d
```

Then open:

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

Stop the services with:

```bash
docker compose down
```

Uploaded documents and experiment data are stored in Docker named volumes. They remain when you stop the containers; `docker compose down -v` removes the volumes too.

For deployment settings, backups, and security notes, read [docs/deployment.md](docs/deployment.md) and [SECURITY.md](SECURITY.md).

---

## Optional dependencies

Install only the extras you need:

| Extra | What it adds | Install command |
|---|---|---|
| `api` | FastAPI backend and Uvicorn server | `python -m pip install -e ".[api]"` |
| `dashboard` | Streamlit interface | `python -m pip install -e ".[dashboard]"` |
| `dev` | pytest, coverage, Ruff, and build tools | `python -m pip install -e ".[dev]"` |
| `embeddings` | Sentence Transformers for dense retrieval and cross-encoder reranking | `python -m pip install -e ".[embeddings]"` |
| `generation` | OpenAI chat generator adapter | `python -m pip install -e ".[generation]"` |

For the full local app, the recommended install is `python -m pip install -e ".[api,dashboard,dev]"`.

## Project layout

```text
RAGLab/
├── src/raglab/          # Retrieval, chunking, RAG, evaluation, API, and support modules
├── tests/               # Automated tests
├── data/
│   └── benchmark/       # Small checked-in retrieval benchmark
├── docs/                # Architecture, API, dashboard, evaluation, and deployment notes
├── scripts/             # Benchmark and utility scripts
├── streamlit_app.py     # Streamlit dashboard
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## A few implementation details and limits

- Chunk sizes are measured in characters, not tokens.
- BM25 is a keyword-matching baseline; it does not understand synonyms by itself.
- Dense search uses embedding vectors and exact cosine similarity in memory.
- Hybrid retrieval combines rankings with reciprocal rank fusion; it does not add BM25 and cosine scores directly.
- Uploaded documents and the active retrieval index are rebuilt by the API at startup from the configured upload directory. The index itself is in memory.
- The current API and local JSON experiment stores are intended for a single instance, not a horizontally scaled multi-user service.
- Only UTF-8 plain text and Markdown files are accepted for upload (up to 5 MB per file).

These boundaries are useful to keep in mind when interpreting experiment results or running the project outside a local development environment.

## Documentation

- [Architecture](docs/architecture.md)
- [Document ingestion](docs/ingestion.md)
- [API reference](docs/api.md)
- [Dashboard guide](docs/dashboard.md)
- [Retrieval experiments](docs/experiments.md)
- [Generation](docs/generation.md)
- [Answer evaluation](docs/answer-evaluation.md)
- [Deployment](docs/deployment.md)
- [Security policy](SECURITY.md)

## Contributing

If you find a bug or have an idea for an experiment, feel free to open an issue. For changes, a pull request with a short explanation and tests is welcome.


## License

RAGLab is released under the [MIT License](LICENSE).
