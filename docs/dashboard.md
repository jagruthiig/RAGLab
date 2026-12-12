# Streamlit engineering dashboard

The Streamlit app is a client for FastAPI. It provides four tabs:

- Upload UTF-8 `.txt` and `.md` documents.
- Ask questions and inspect source chunks.
- List documents uploaded during the current API session.
- Configure retrieval and run the fixed benchmark.
- Inspect an individual run's configuration, aggregate metrics, query-level ranking, latency, and missed relevant chunks.
- Compare two runs side by side, including aggregate metric deltas and per-query differences.

## Install

```powershell
pip install -e ".[dev,api,generation,dashboard]"
```

Dense/hybrid retrieval and cross-encoder reranking additionally need:

```powershell
pip install -e ".[embeddings]"
```

## Start the backend

Create `serve.py` using [api.md](api.md), then run:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
uvicorn serve:app --reload
```

## Start the dashboard

In a second terminal:

```powershell
streamlit run streamlit_app.py
```

The default backend address is `http://127.0.0.1:8000`; change it in the sidebar if needed.

## Retrieval lab

Choose BM25, dense, or hybrid retrieval, set top-K, and optionally enable cross-encoder reranking. Applying a configuration rebuilds the index from documents uploaded in the current API process.

The experiment panel compares selected methods on the fixed benchmark. It reports Recall@K, nDCG@K, MRR, and latency, and stores the complete per-query records on the backend. Refresh history to load saved runs, inspect any run's ranked chunks and misses, or compare two runs. Metric deltas are descriptive; the small benchmark does not support claims of statistical significance.

## Current boundaries

This is a local engineering prototype. Uploaded documents and retrieval indexes are in memory and disappear when the API restarts. Experiment JSON records persist on the local filesystem. Dense retrieval and reranking download models on first use. The API has no authentication or rate limiting and should not be exposed publicly.
