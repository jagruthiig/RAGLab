"""Streamlit interface for the RAGLab HTTP API."""

from __future__ import annotations

import httpx
import streamlit as st


st.set_page_config(page_title="RAGLab", page_icon="🔎", layout="wide")
st.title("RAGLab")
st.caption("A small interface for testing document retrieval and grounded answers.")

with st.sidebar:
    st.header("Backend")
    api_url = st.text_input("FastAPI URL", value="http://127.0.0.1:8000").rstrip("/")
    st.caption("Start the API separately with uvicorn before using this page.")

client = httpx.Client(base_url=api_url, timeout=30.0)


def api_error_message(error: Exception) -> str:
    """Turn HTTP and connection failures into a short message for the UI."""
    if isinstance(error, httpx.HTTPStatusError):
        try:
            detail = error.response.json().get("detail", error.response.text)
        except ValueError:
            detail = error.response.text
        return f"API returned {error.response.status_code}: {detail}"
    if isinstance(error, httpx.RequestError):
        return f"Could not reach the API at {api_url}. Is the FastAPI server running?"
    return str(error)


try:
    health_response = client.get("/health")
    health_response.raise_for_status()
    health = health_response.json()
    st.sidebar.success(
        f"API online · {health['indexed_documents']} document(s) indexed"
    )
except (httpx.HTTPError, KeyError, ValueError) as exc:
    st.sidebar.error(api_error_message(exc))
    st.info("Start the backend, then refresh this page.")
    st.stop()

upload_tab, ask_tab, library_tab, retrieval_tab = st.tabs(
    ["Upload documents", "Ask a question", "Document library", "Retrieval & experiments"]
)

with upload_tab:
    st.subheader("Add a document")
    uploaded_file = st.file_uploader(
        "Choose a UTF-8 text or Markdown file",
        type=["txt", "md"],
        help="The API currently accepts files up to 5 MB.",
    )
    if st.button("Upload and index", disabled=uploaded_file is None):
        try:
            response = client.post(
                "/documents/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                },
            )
            response.raise_for_status()
            result = response.json()
            st.success(
                f"Indexed {result['filename']} into {result['chunks_added']} chunk(s)."
            )
            st.json(result)
        except httpx.HTTPError as exc:
            st.error(api_error_message(exc))

with ask_tab:
    st.subheader("Ask your documents")
    question = st.text_area(
        "Question",
        placeholder="What do the documents say about hybrid retrieval?",
        max_chars=4000,
    )
    if st.button("Get answer", type="primary", disabled=not question.strip()):
        try:
            response = client.post("/query", json={"question": question})
            response.raise_for_status()
            result = response.json()
            if result["abstained"]:
                st.warning(result["answer"])
            else:
                st.markdown("#### Answer")
                st.write(result["answer"])

            st.markdown("#### Retrieved sources")
            if not result["citations"]:
                st.caption("No source chunks were returned.")
            for citation in result["citations"]:
                with st.expander(
                    f"{citation['label']} · {citation['source']} · {citation['chunk_id']}"
                ):
                    st.write(citation["text"])
        except httpx.HTTPError as exc:
            st.error(api_error_message(exc))

with library_tab:
    st.subheader("Uploaded documents")
    try:
        response = client.get("/documents")
        response.raise_for_status()
        documents = response.json()
        if not documents:
            st.info("No documents have been uploaded in this API session.")
        else:
            st.dataframe(documents, use_container_width=True, hide_index=True)
    except httpx.HTTPError as exc:
        st.error(api_error_message(exc))

client.close()


with st.tabs([""])[0]:
    pass

with st.container():
    st.divider()
    st.subheader("Retrieval configuration")
    left, right = st.columns(2)
    with left:
        strategy = st.selectbox("Retrieval method", ["bm25", "dense", "hybrid"])
        top_k = st.number_input("Top-K results", min_value=1, max_value=100, value=5)
    with right:
        rerank = st.checkbox("Rerank hybrid candidates (cross-encoder)")
        candidate_k = st.number_input(
            "Reranking candidate pool", min_value=1, max_value=200, value=20,
            disabled=not rerank,
        )
    if st.button("Apply retrieval configuration"):
        try:
            response = client.put(
                "/retrieval/config",
                json={"strategy": strategy, "top_k": int(top_k),
                      "rerank": rerank, "candidate_k": int(candidate_k)},
            )
            response.raise_for_status()
            st.success("Retrieval configuration updated. Existing uploaded chunks were re-indexed.")
            st.json(response.json())
        except httpx.HTTPError as exc:
            st.error(api_error_message(exc))

    st.divider()
    st.subheader("Run retrieval benchmark")
    experiment_strategies = st.multiselect(
        "Methods to compare", ["bm25", "dense", "hybrid"], default=["bm25", "dense", "hybrid"]
    )
    experiment_top_k = st.number_input(
        "Benchmark cutoff", min_value=1, max_value=20, value=5, key="benchmark_top_k"
    )
    rerank_hybrid = st.checkbox("Also evaluate hybrid with cross-encoder reranking")
    if st.button("Run benchmark", disabled=not experiment_strategies):
        try:
            response = client.post(
                "/experiments/run",
                json={"strategies": experiment_strategies,
                      "top_k": int(experiment_top_k), "rerank_hybrid": rerank_hybrid},
                timeout=600.0,
            )
            response.raise_for_status()
            st.session_state["latest_experiment"] = response.json()
            st.success("Benchmark completed and experiment records saved.")
        except httpx.HTTPError as exc:
            st.error(api_error_message(exc))

    latest = st.session_state.get("latest_experiment")
    if latest:
        st.markdown("#### Latest comparison")
        rows = [
            {"Method": name, **details["metrics"]}
            for name, details in latest["results"].items()
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Experiment history")
    if st.button("Refresh experiment history"):
        try:
            response = client.get("/experiments/history")
            response.raise_for_status()
            st.session_state["experiment_history"] = response.json()
        except httpx.HTTPError as exc:
            st.error(api_error_message(exc))
    history = st.session_state.get("experiment_history", [])
    if history:
        st.dataframe(
            [{"Run": item["run_id"], "Name": item["name"], "Created": item["created_at"],
              **item["metrics"]} for item in history],
            use_container_width=True, hide_index=True,
        )
    else:
        st.caption("No experiment history loaded. Refresh to check saved runs.")
\nclient.close()\n