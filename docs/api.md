# FastAPI backend

The API exposes the existing RAG pipeline over HTTP. It does not construct an embedding model or language-model client at import time; the caller supplies a configured `RAGPipeline`.

## Install

```powershell
pip install -e ".[dev,api,generation]"
```

For dense or hybrid retrieval, also install the embedding extra:

```powershell
pip install -e ".[dev,api,generation,embeddings]"
```

## Create and run the app

This first API version uses BM25 so it can be run without downloading an embedding model:

```python
from raglab.api import create_app
from raglab.bm25 import BM25Retriever
from raglab.rag import OpenAIChatGenerator, RAGPipeline

pipeline = RAGPipeline(
    BM25Retriever(),
    OpenAIChatGenerator(model="gpt-4o-mini"),
    top_k=5,
)
app = create_app(pipeline)
```

Save that snippet in a local file named `serve.py`, then run:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
uvicorn serve:app --reload
```

Do not commit `serve.py` if it contains secrets. The API reads the key from the environment through the OpenAI client.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Check whether a pipeline is configured |
| GET | `/documents` | List documents uploaded in this process |
| POST | `/documents/upload` | Upload and index a UTF-8 .txt or .md file |
| POST | `/query` | Ask a question and receive an answer with citations |

Open `http://127.0.0.1:8000/docs` to try the endpoints through FastAPI's interactive API documentation.

## Request example

```json
{
  "question": "What does the document say about retrieval?"
}
```

The response contains the generated answer, an abstention flag, and structured citations with source names, chunk IDs and text.

## Current limits

Uploads are limited to 5 MB and support UTF-8 text and Markdown only. Uploaded files and indexes are local and in memory for this API process. Restarting the server clears the index and the in-memory document list; the upload files remain on disk. This version is intended for local development, not public deployment: it has no authentication, rate limiting, background ingestion, persistent vector index or experiment-management endpoints.
