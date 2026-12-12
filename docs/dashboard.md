# Streamlit interface

The Streamlit page is a thin client for the FastAPI backend. It does not load embedding models, build indexes, or call the language model directly. Those responsibilities stay in the backend process.

## Install

```powershell
pip install -e ".[dev,api,generation,dashboard]"
```

## Start the backend

Create `serve.py` in the repository root using the setup in [api.md](api.md), then run:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
uvicorn serve:app --reload
```

Keep that terminal open.

## Start the dashboard

Open a second terminal in the repository root:

```powershell
streamlit run streamlit_app.py
```

Streamlit opens the page in your browser. The backend URL can be changed in the sidebar if the API is running somewhere other than `http://127.0.0.1:8000`.

## What this version supports

- Upload UTF-8 `.txt` and `.md` files through the API.
- Ask questions against the documents indexed by the current API process.
- Expand citations to inspect the exact retrieved chunk text.
- View the documents uploaded during the current API session.
- See whether the backend is reachable and how many documents it has indexed.

## Current boundaries

This is the first UI, not the full experiment dashboard yet. The API currently uses the retrieval strategy and `top_k` configured when its pipeline is created. It does not expose endpoints for switching dense/BM25/hybrid retrieval, running benchmark experiments, or viewing historical experiment comparisons. Those controls should be added to the backend before presenting them as working dashboard features.

The dashboard and API run as separate processes. Uploaded documents and indexes are held by the backend process, so restarting it clears the in-memory index. Do not expose this development setup publicly; it has no authentication.
