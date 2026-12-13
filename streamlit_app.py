"""Streamlit interface for the RAGLab HTTP API."""

from __future__ import annotations

import os

import httpx
import streamlit as st


st.set_page_config(page_title="RAGLab", page_icon="🔎", layout="wide")

st.markdown(
    """
    <style>
    /* Give the app more breathing room and improve the reading width. */
    .block-container {
        max-width: 1500px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
    }

    /* Larger, more consistent typography across the dashboard. */
    html, body, [class*="css"], .stApp {
        font-size: 17px;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li,
    [data-testid="stCaptionContainer"] {
        line-height: 1.6;
    }
    .stMarkdown p, .stMarkdown li {
        font-size: 1.02rem;
    }
    h1 {
        font-size: 2.35rem !important;
        font-weight: 750 !important;
        letter-spacing: -0.035em;
        margin-bottom: 0.35rem !important;
    }
    h2 {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    h3 {
        font-size: 1.28rem !important;
        font-weight: 650 !important;
    }
    label, [data-testid="stWidgetLabel"] p {
        font-size: 1rem !important;
        font-weight: 550 !important;
    }
    [data-testid="stCaptionContainer"] {
        font-size: 0.92rem !important;
    }

    /* Make form controls easier to read and use. */
    input, textarea, [data-baseweb="select"] input {
        font-size: 1rem !important;
    }
    div[data-baseweb="select"] > div {
        min-height: 2.8rem;
    }
    .stTextInput input, .stTextArea textarea, .stNumberInput input {
        padding-top: 0.65rem;
        padding-bottom: 0.65rem;
    }
    .stButton > button, .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {
        min-height: 2.75rem;
        padding: 0.45rem 1.15rem;
        border-radius: 0.65rem;
        font-size: 1rem;
        font-weight: 600;
    }

    /* Clearer navigation and more comfortable spacing. */
    [data-testid="stTabs"] button {
        font-size: 1rem !important;
        font-weight: 600 !important;
        padding: 0.75rem 1rem;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.85rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.95rem !important;
    }
    [data-testid="stSidebar"] {
        min-width: 255px;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.8rem;
        padding-left: 1.2rem;
        padding-right: 1.2rem;
    }
    [data-testid="stDataFrame"] {
        font-size: 0.95rem;
    }
    [data-testid="stAlert"] {
        border-radius: 0.7rem;
        font-size: 1rem;
    }

    @media (max-width: 800px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1.4rem;
        }
        h1 {
            font-size: 2rem !important;
        }
        h2 {
            font-size: 1.45rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("RAGLab")
st.caption("Explore retrieval methods, inspect evidence, and compare benchmark runs.")

with st.sidebar:
    st.header("Backend")
    api_url = st.text_input(
        "FastAPI URL", value=os.getenv("RAGLAB_API_URL", "http://127.0.0.1:8000")
    ).rstrip("/")
    api_key = os.getenv("RAGLAB_API_KEY", "")


def api_error_message(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        try:
            detail = error.response.json().get("detail", error.response.text)
        except ValueError:
            detail = error.response.text
        return f"API returned {error.response.status_code}: {detail}"
    if isinstance(error, httpx.RequestError):
        return f"Could not reach {api_url}. Is FastAPI running?"
    return str(error)


try:
    with httpx.Client(
        base_url=api_url,
        timeout=httpx.Timeout(600.0, connect=5.0),
        headers={"X-API-Key": api_key} if api_key else {},
    ) as client:
        health_response = client.get("/health")
        health_response.raise_for_status()
        health = health_response.json()
        st.sidebar.success(
            f"API online · {health['indexed_documents']} document(s) indexed"
        )
        upload_tab, ask_tab, library_tab, lab_tab = st.tabs(
            ["Upload", "Ask", "Documents", "Retrieval lab"]
        )

        with upload_tab:
            st.subheader("Add a document")
            uploaded_file = st.file_uploader(
                "Choose a UTF-8 text or Markdown file", type=["txt", "md"]
            )
            if st.button("Upload and index", disabled=uploaded_file is None):
                response = client.post(
                    "/documents/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(),
                                    uploaded_file.type or "text/plain")},
                )
                response.raise_for_status()
                st.success(f"Indexed {response.json()['filename']}.")

        with ask_tab:
            st.subheader("Ask your documents")
            available_documents = client.get("/documents").json()
            document_options = {
                f"{item['filename']} · {item['document_id'][:8]}": item["document_id"]
                for item in available_documents
            }
            selected_labels = st.multiselect(
                "Documents to use",
                list(document_options),
                default=list(document_options),
                help="Choose one or more uploaded documents. Leave all selected to search the full library.",
                key="ask_document_selection",
            )
            question = st.text_area("Question", max_chars=4000)
            if st.button("Get answer", type="primary", disabled=not question.strip() or not selected_labels):
                response = client.post(
                    "/query",
                    json={
                        "question": question,
                        "document_ids": [document_options[label] for label in selected_labels],
                    },
                )
                response.raise_for_status()
                answer = response.json()
                st.warning(answer["answer"]) if answer["abstained"] else st.write(answer["answer"])
                st.caption(f"End-to-end latency: {answer['latency_ms']:.1f} ms")
                usage = answer.get("generation_usage")
                if usage:
                    st.subheader("Generation usage")
                    usage_cols = st.columns(3)
                    usage_cols[0].metric(
                        "Input tokens",
                        usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else "Unavailable",
                    )
                    usage_cols[1].metric(
                        "Output tokens",
                        usage.get("completion_tokens") if usage.get("completion_tokens") is not None else "Unavailable",
                    )
                    usage_cols[2].metric(
                        "Total tokens",
                        usage.get("total_tokens") if usage.get("total_tokens") is not None else "Unavailable",
                    )
                    st.caption(
                        f"Provider: {usage.get('provider') or 'unknown'} · "
                        f"Model: {usage.get('model') or 'unknown'}"
                    )
                    cost = usage.get("estimated_cost_usd")
                    if cost is not None:
                        st.metric("Estimated generation cost", f"${cost:.8f} USD")
                    else:
                        st.caption(
                            "Cost estimate unavailable. Configure both input and output "
                            "per-million-token rates to calculate it."
                        )
                else:
                    st.caption("This generator did not report token usage.")
                if answer.get("trace_id"):
                    with st.expander(f"Pipeline trace · {answer['trace_id'][:8]}"):
                        st.dataframe(answer.get("stages", []), width="stretch", hide_index=True)
                        retrieval_stage = next(
                            (stage for stage in answer.get("stages", []) if stage.get("name") == "retrieval"),
                            None,
                        )
                        if retrieval_stage and retrieval_stage.get("details"):
                            st.caption("Retrieval execution details")
                            st.json(retrieval_stage["details"])
                        st.caption("Stage timings are measured inside the RAG pipeline; they exclude HTTP overhead.")
            st.divider()
            st.subheader("Trace history")
            history_response = client.get("/traces", params={"limit": 100})
            history_response.raise_for_status()
            history_payload = history_response.json()
            summary = history_payload.get("summary", {})
            st.caption(
                f"{summary.get('trace_count', 0)} traces · "
                f"{summary.get('failed_trace_count', 0)} failed"
            )
            usage_summary = summary.get("generation_usage", {})
            if usage_summary.get("traces_with_usage", 0):
                usage_cols = st.columns(3)
                usage_cols[0].metric("Prompt tokens", usage_summary.get("prompt_tokens", 0))
                usage_cols[1].metric("Completion tokens", usage_summary.get("completion_tokens", 0))
                usage_cols[2].metric(
                    "Estimated total cost",
                    f"${usage_summary.get('estimated_cost_usd', 0.0):.6f} USD",
                )
            stage_summary = summary.get("stages", {})
            if stage_summary:
                st.dataframe(
                    [{"stage": name, **values} for name, values in stage_summary.items()],
                    width="stretch",
                    hide_index=True,
                )
            st.subheader("Cost, latency and answer-signal trade-offs")
            st.caption(
                "Groups traces by retrieval settings and model. Citation and diagnostic "
                "signals are not semantic correctness scores."
            )
            tradeoff_response = client.get(
                "/traces/tradeoffs", params={"limit": 1000}
            )
            tradeoff_response.raise_for_status()
            tradeoff_payload = tradeoff_response.json()
            tradeoff_groups = tradeoff_payload.get("groups", [])
            if tradeoff_groups:
                st.dataframe(
                    [
                        {
                            "Retrieval": item["configuration"]["configuration"].get("strategy"),
                            "Model": item["configuration"].get("model") or "unknown",
                            "Traces": item["trace_count"],
                            "Mean latency (ms)": item["mean_latency_ms"],
                            "Mean estimated cost (USD)": item["mean_estimated_cost_usd"],
                            "Mean prompt tokens": item["mean_prompt_tokens"],
                            "Mean completion tokens": item["mean_completion_tokens"],
                            "Citation rate": item["citation_rate"],
                            "Abstention rate": item["abstention_rate"],
                            "Healthy diagnostic rate": item["diagnostic_healthy_rate"],
                            "Reviewed answer relevance F1": item["mean_answer_relevance_f1"],
                            "Reviewed claim faithfulness": item["mean_reviewed_faithfulness"],
                            "Cost per supported claim (USD)": item["mean_cost_per_supported_claim_usd"],
                        }
                        for item in tradeoff_groups
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No trace groups are available yet.")
            st.caption(tradeoff_payload.get("note", ""))

            trace_rows = history_payload.get("traces", [])
            status_filter = st.selectbox(
                "Filter traces", ["all", "success", "error"], key="trace_status_filter"
            )
            visible_traces = [
                item for item in trace_rows
                if status_filter == "all" or item.get("status") == status_filter
            ]
            if visible_traces:
                st.dataframe(
                    [{
                        "trace_id": item.get("trace_id", "")[:8],
                        "status": item.get("status"),
                        "latency_ms": item.get("latency_ms"),
                        "timestamp": item.get("timestamp"),
                    } for item in visible_traces],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No traces match this filter.")

            evaluable_traces = [
                item for item in visible_traces
                if item.get("status") == "success" and item.get("answer") is not None
            ]
            if evaluable_traces:
                st.subheader("Review an answer")
                selected_trace = st.selectbox(
                    "Trace to evaluate",
                    evaluable_traces,
                    format_func=lambda item: (
                        f"{item.get('trace_id', '')[:8]} · "
                        f"{item.get('question', '')[:70]}"
                    ),
                    key="answer_review_trace",
                )
                st.write(selected_trace.get("answer", ""))
                reference_answer = st.text_area(
                    "Reference answer (optional; lexical comparison)",
                    key="trace_reference_answer",
                )
                claim_text = st.text_input(
                    "Claim to review (optional)",
                    key="trace_claim_text",
                )
                claim_supported = st.checkbox(
                    "I reviewed this claim and it is supported by the cited evidence",
                    key="trace_claim_supported",
                )
                available_citations = selected_trace.get("citations", [])
                citation_options = {
                    item["chunk_id"]: (
                        f"{item['label']} · {item['source']} · {item['chunk_id']}"
                    )
                    for item in available_citations
                }
                evidence_ids = st.multiselect(
                    "Evidence chunks supporting this claim",
                    list(citation_options),
                    format_func=lambda item: citation_options[item],
                    key="trace_claim_evidence",
                )
                if st.button("Save answer evaluation"):
                    evaluation_payload = {
                        "claim_assessments": (
                            [{
                                "claim": claim_text,
                                "is_supported": claim_supported,
                                "evidence_chunk_ids": evidence_ids,
                            }]
                            if claim_text.strip() else []
                        )
                    }
                    if reference_answer.strip():
                        evaluation_payload["reference_answer"] = reference_answer.strip()
                    evaluation_response = client.post(
                        f"/traces/{selected_trace['trace_id']}/evaluate",
                        json=evaluation_payload,
                    )
                    evaluation_response.raise_for_status()
                    st.session_state["last_trace_evaluation"] = (
                        evaluation_response.json()["answer_evaluation"]
                    )
                    st.success("Evaluation saved to the trace.")
                saved_evaluation = selected_trace.get("answer_evaluation")
                latest_evaluation = st.session_state.get("last_trace_evaluation")
                if saved_evaluation or latest_evaluation:
                    st.json(latest_evaluation or saved_evaluation)


        with library_tab:
            st.subheader("Uploaded documents")
            st.caption("Review your library here. Use the Ask tab to choose which documents answer a question.")
            response = client.get("/documents")
            response.raise_for_status()
            documents = response.json()
            if documents:
                st.dataframe(documents, width="stretch", hide_index=True)
                delete_options = {
                    f"{item['filename']} · {item['document_id'][:8]}": item["document_id"]
                    for item in documents
                }
                document_to_delete = st.selectbox(
                    "Choose a document to delete",
                    list(delete_options),
                    key="document_to_delete",
                )
                confirm_delete = st.checkbox(
                    "I understand this permanently removes the uploaded file and its indexed chunks.",
                    key="confirm_document_delete",
                )
                if st.button("Delete document", disabled=not confirm_delete):
                    delete_response = client.delete(
                        f"/documents/{delete_options[document_to_delete]}"
                    )
                    delete_response.raise_for_status()
                    st.success(f"Deleted {document_to_delete.split(' · ')[0]}.")
                    st.rerun()
            else:
                st.info("No documents uploaded in this API session.")

        with lab_tab:
            st.subheader("Retrieval configuration")
            current_response = client.get("/retrieval/config")
            current_response.raise_for_status()
            current = current_response.json()
            strategy = st.selectbox(
                "Retrieval method", ["bm25", "dense", "hybrid"],
                index=["bm25", "dense", "hybrid"].index(
                    current["strategy"] if current["strategy"] in
                    {"bm25", "dense", "hybrid"} else "bm25"
                ),
            )
            top_k = st.number_input("Top-K", min_value=1, max_value=100,
                                    value=int(current["top_k"]))
            rerank = st.checkbox("Rerank candidates with a cross-encoder")
            candidate_k = st.number_input(
                "Candidate pool", min_value=1, max_value=200, value=20,
                disabled=not rerank,
            )
            if st.button("Apply configuration"):
                response = client.put(
                    "/retrieval/config",
                    json={"strategy": strategy, "top_k": int(top_k),
                          "rerank": rerank, "candidate_k": int(candidate_k)},
                )
                response.raise_for_status()
                st.success("Configuration applied; uploaded chunks were re-indexed.")

            st.divider()
            st.subheader("Run fixed retrieval benchmark")
            methods = st.multiselect(
                "Methods to compare", ["bm25", "dense", "hybrid"],
                default=["bm25", "dense", "hybrid"],
            )
            benchmark_k = st.number_input(
                "Evaluation cutoff", min_value=1, max_value=20, value=5,
                key="benchmark_k",
            )
            rerank_hybrid = st.checkbox("Include hybrid + cross-encoder")
            if st.button("Run experiment", disabled=not methods):
                response = client.post(
                    "/experiments/run",
                    json={"strategies": methods, "top_k": int(benchmark_k),
                          "rerank_hybrid": rerank_hybrid},
                )
                response.raise_for_status()
                st.session_state["experiment_result"] = response.json()
                st.success("Experiment completed and saved.")

            result = st.session_state.get("experiment_result")
            if result:
                rows = [
                    {"Method": name, **details["metrics"]}
                    for name, details in result["results"].items()
                ]
                st.dataframe(rows, width="stretch", hide_index=True)

            st.divider()
            st.subheader("End-to-end answer benchmark")
            st.caption(
                "Compare generated answers using the same fixed question set. "
                "The active generator is reused for every retrieval strategy."
            )
            answer_methods = st.multiselect(
                "Answer benchmark methods", ["bm25", "dense", "hybrid"],
                default=["bm25", "hybrid"], key="answer_benchmark_methods",
            )
            answer_dataset = st.selectbox(
                "Answer benchmark dataset",
                ["reference", "answerability"],
                format_func=lambda value: (
                    "Reference answers (answer relevance)" if value == "reference"
                    else "Answerability (abstention)"
                ),
                key="answer_benchmark_dataset",
            )
            answer_top_k = st.number_input(
                "Answer benchmark retrieval top-k", min_value=1, max_value=20,
                value=5, key="answer_benchmark_top_k",
            )
            answer_rerank = st.checkbox(
                "Rerank hybrid candidates for answer benchmark",
                key="answer_benchmark_rerank",
            )
            if st.button(
                "Run end-to-end answer benchmark",
                disabled=not answer_methods,
            ):
                response = client.post(
                    "/experiments/generation-run",
                    json={
                        "strategies": answer_methods,
                        "top_k": int(answer_top_k),
                        "rerank_hybrid": answer_rerank,
                        "dataset": answer_dataset,
                    },
                )
                response.raise_for_status()
                st.session_state["generation_benchmark_result"] = response.json()
                st.success("Answer benchmark completed and saved.")

            answer_result = st.session_state.get("generation_benchmark_result")
            if answer_result:
                answer_rows = [
                    {"Method": name, **details["metrics"]}
                    for name, details in answer_result["results"].items()
                ]
                st.dataframe(answer_rows, width="stretch", hide_index=True)
                st.caption(
                    f"{answer_result['question_count']} questions · "
                    f"dataset: {answer_result['dataset']}"
                )
                st.info(answer_result["interpretation_note"])

            st.divider()
            st.subheader("Unified experiment report")
            st.caption(
                "Bring retrieval runs, generated-answer benchmarks, and manually "
                "reviewed query traces together by retrieval configuration."
            )
            if st.button("Refresh unified report"):
                response = client.get("/experiments/report")
                response.raise_for_status()
                st.session_state["unified_experiment_report"] = response.json()

            unified_report = st.session_state.get("unified_experiment_report")
            if unified_report:
                st.caption(
                    f"{unified_report['retrieval_run_count']} retrieval run(s) · "
                    f"{unified_report['generation_run_count']} answer run(s) · "
                    f"{unified_report['evaluated_trace_count']} evaluated trace(s)"
                )
                for row in unified_report["configurations"]:
                    config = row["configuration"]
                    heading = (
                        f"{config.get('strategy', 'custom')} · "
                        f"top-k {config.get('top_k', '—')} · "
                        f"rerank {config.get('rerank', '—')}"
                    )
                    with st.expander(heading):
                        st.write("Retrieval benchmark runs")
                        if row["retrieval_runs"]:
                            st.dataframe(
                                [{"Run": run["name"], **run["metrics"]}
                                 for run in row["retrieval_runs"]],
                                width="stretch", hide_index=True,
                            )
                        else:
                            st.caption("No retrieval benchmark runs for this configuration.")
                        st.write("Generated-answer benchmark runs")
                        if row["generation_runs"]:
                            st.dataframe(
                                [{"Run": run["name"], **run["metrics"]}
                                 for run in row["generation_runs"]],
                                width="stretch", hide_index=True,
                            )
                        else:
                            st.caption("No answer benchmark runs for this configuration.")
                        st.write("Evaluated query traces")
                        st.json({
                            "evaluated_trace_count": row["evaluated_trace_count"],
                            "mean_reviewed_answer_relevance_f1":
                                row["mean_reviewed_answer_relevance_f1"],
                            "mean_reviewed_faithfulness": row["mean_reviewed_faithfulness"],
                            "mean_reviewed_cost_per_supported_claim_usd":
                                row["mean_reviewed_cost_per_supported_claim_usd"],
                        })
                for note in unified_report["interpretation_notes"]:
                    st.info(note)

            st.divider()
            st.subheader("Recommend an end-to-end configuration")
            st.caption(
                "Apply hard quality, latency, and cost constraints to the unified report. "
                "Missing measurements do not count as passing a constraint."
            )
            rec_quality = st.selectbox(
                "Primary answer-quality metric",
                ["answer_relevance_f1_mean"],
                key="complete_rec_quality",
            )
            rec_min_retrieval = st.number_input(
                "Minimum retrieval quality (0 disables)", min_value=0.0,
                max_value=1.0, value=0.0, step=0.05, key="complete_rec_retrieval",
            )
            rec_min_answer = st.number_input(
                "Minimum answer quality (0 disables)", min_value=0.0,
                max_value=1.0, value=0.0, step=0.05, key="complete_rec_answer",
            )
            rec_min_faithfulness = st.number_input(
                "Minimum reviewed faithfulness (0 disables)", min_value=0.0,
                max_value=1.0, value=0.0, step=0.05, key="complete_rec_faithfulness",
            )
            rec_max_latency = st.number_input(
                "Maximum mean generation latency in ms (0 disables)", min_value=0.0,
                value=0.0, step=10.0, key="complete_rec_latency",
            )
            rec_max_cost = st.number_input(
                "Maximum generation cost per question in USD (0 disables)", min_value=0.0,
                value=0.0, format="%.5f", key="complete_rec_cost",
            )
            if st.button("Build recommendation shortlist"):
                payload = {"quality_metric": rec_quality}
                if rec_min_retrieval > 0:
                    payload["min_retrieval_quality"] = rec_min_retrieval
                if rec_min_answer > 0:
                    payload["min_answer_quality"] = rec_min_answer
                if rec_min_faithfulness > 0:
                    payload["min_reviewed_faithfulness"] = rec_min_faithfulness
                if rec_max_latency > 0:
                    payload["max_mean_latency_ms"] = rec_max_latency
                if rec_max_cost > 0:
                    payload["max_cost_per_question_usd"] = rec_max_cost
                response = client.post("/experiments/recommend-complete", json=payload)
                response.raise_for_status()
                st.session_state["complete_recommendations"] = response.json()
            complete_recs = st.session_state.get("complete_recommendations")
            if complete_recs:
                st.caption(
                    f"{complete_recs['eligible_configurations']} eligible configuration(s) · "
                    f"optimized on {complete_recs['quality_metric']}"
                )
                if complete_recs["configurations"]:
                    st.dataframe(complete_recs["configurations"], width="stretch", hide_index=True)
                    st.write("Pareto-efficient shortlist")
                    st.dataframe(complete_recs["pareto_frontier"], width="stretch", hide_index=True)
                else:
                    st.info("No configuration met the selected evidence and constraints.")
                st.write("Excluded configurations")
                st.json(complete_recs["exclusions"])
                st.info(complete_recs["note"])

            st.divider()
            st.subheader("Controlled ablation study")
            st.caption(
                "Change chunking and ranking parameters while keeping the benchmark fixed. "
                "The matrix is limited to 40 configurations per request."
            )
            ablation_strategy = st.selectbox(
                "Ablation retrieval method", ["bm25", "dense", "hybrid"],
                key="ablation_strategy",
            )
            chunk_sizes = st.multiselect(
                "Chunk sizes (characters)", [100, 250, 500, 750, 1000],
                default=[250, 500, 1000],
            )
            chunk_overlaps = st.multiselect(
                "Chunk overlaps (characters)", [0, 25, 50],
                default=[0, 50],
            )
            ablation_k = st.number_input(
                "Ablation evaluation cutoff", min_value=1, max_value=20,
                value=5, key="ablation_k",
            )
            rrf_constants = st.multiselect(
                "RRF constants (used by hybrid)", [10, 20, 60, 100],
                default=[20, 60, 100],
            )
            ablation_rerank = st.checkbox(
                "Include cross-encoder reranking in each configuration",
                key="ablation_rerank",
            )
            candidate_ks = st.multiselect(
                "Reranker candidate pool sizes", [5, 10, 20, 40],
                default=[10, 20], disabled=not ablation_rerank,
            )
            if st.button(
                "Run ablation matrix",
                disabled=not chunk_sizes or not chunk_overlaps
                or (ablation_rerank and not candidate_ks)
                or (ablation_strategy == "hybrid" and not rrf_constants),
            ):
                response = client.post(
                    "/experiments/ablation",
                    json={
                        "strategy": ablation_strategy,
                        "chunk_sizes": chunk_sizes,
                        "chunk_overlaps": chunk_overlaps,
                        "top_k": int(ablation_k),
                        "rrf_constants": rrf_constants or [60],
                        "rerank": ablation_rerank,
                        "candidate_ks": candidate_ks or [20],
                    },
                )
                response.raise_for_status()
                st.session_state["ablation_result"] = response.json()
                st.success(
                    f"Completed {response.json()['configurations_run']} configurations."
                )

            ablation_result = st.session_state.get("ablation_result")
            if ablation_result:
                st.dataframe(
                    [{"Configuration": item["name"], **item["metrics"]}
                     for item in ablation_result["results"]],
                    width="stretch", hide_index=True,
                )
                st.info(ablation_result["ground_truth_note"])

            st.divider()
            st.subheader("Find a promising configuration")
            st.caption(
                "Rank saved runs by a chosen retrieval-quality metric and latency. "
                "This does not invent a combined score."
            )
            recommendation_metric = st.selectbox(
                "Quality metric",
                ["passage_coverage@3", "passage_complete_recall@3",
                 "source_recall@3", "recall@3", "ndcg@3"],
                key="recommendation_metric",
            )
            use_latency_limit = st.checkbox(
                "Set a maximum mean latency", key="recommendation_use_latency"
            )
            latency_limit = st.number_input(
                "Maximum mean latency (ms)", min_value=0.1, value=100.0,
                disabled=not use_latency_limit, key="recommendation_latency",
            )
            if st.button("Recommend configurations"):
                payload = {"quality_metric": recommendation_metric}
                if use_latency_limit:
                    payload["max_latency_ms"] = float(latency_limit)
                response = client.post("/experiments/recommend", json=payload)
                response.raise_for_status()
                st.session_state["optimization_recommendations"] = response.json()

            recommendations = st.session_state.get("optimization_recommendations")
            if recommendations:
                st.caption(
                    f"{recommendations['eligible_runs']} saved run(s) eligible "
                    f"for {recommendations['quality_metric']}."
                )
                if recommendations["best_quality"]:
                    best = recommendations["best_quality"]
                    fastest = recommendations["fastest"]
                    left, right = st.columns(2)
                    left.metric(
                        "Best quality",
                        f"{best['quality']:.3f}",
                        f"{best['name']} · {best['mean_latency_ms']:.1f} ms",
                    )
                    right.metric(
                        "Fastest",
                        f"{fastest['mean_latency_ms']:.1f} ms",
                        f"{fastest['name']} · quality {fastest['quality']:.3f}",
                    )
                    st.write("Pareto-efficient configurations")
                    st.dataframe(
                        [{"Run": item["name"], "Quality": item["quality"],
                          "Mean latency (ms)": item["mean_latency_ms"],
                          "Configuration": item["config"]}
                         for item in recommendations["pareto_frontier"]],
                        width="stretch", hide_index=True,
                    )
                    st.info(recommendations["note"])
                else:
                    st.info(recommendations["note"])


            st.divider()
            st.subheader("Repeat one configuration")
            st.caption(
                "Warm up the selected method, then repeat the same benchmark run. "
                "The summary reports variation across repetitions."
            )
            repeat_strategy = st.selectbox(
                "Repeated-run method", ["bm25", "dense", "hybrid"],
                key="repeat_strategy",
            )
            repeat_k = st.number_input(
                "Repeated-run evaluation cutoff", min_value=1, max_value=20,
                value=5, key="repeat_k",
            )
            repeat_count = st.number_input(
                "Measured repetitions", min_value=1, max_value=10,
                value=3, key="repeat_count",
            )
            warmup_count = st.number_input(
                "Warm-up passes", min_value=0, max_value=3,
                value=1, key="warmup_count",
            )
            repeat_rerank = st.checkbox(
                "Rerank repeated-run candidates", key="repeat_rerank",
            )
            repeat_candidate_k = st.number_input(
                "Repeated-run candidate pool", min_value=1, max_value=200,
                value=20, disabled=not repeat_rerank, key="repeat_candidate_k",
            )
            repeat_seed = st.number_input(
                "Recorded seed (optional; not globally applied)",
                min_value=0, value=42, key="repeat_seed",
            )
            if st.button("Run repeated experiment"):
                response = client.post(
                    "/experiments/repeat",
                    json={
                        "strategy": repeat_strategy,
                        "top_k": int(repeat_k),
                        "repetitions": int(repeat_count),
                        "warmup_runs": int(warmup_count),
                        "rerank": repeat_rerank,
                        "candidate_k": int(repeat_candidate_k),
                        "seed": int(repeat_seed),
                    },
                )
                response.raise_for_status()
                st.session_state["repeated_experiment_result"] = response.json()
                st.success("Repeated experiment completed; each run was saved.")

            repeated = st.session_state.get("repeated_experiment_result")
            if repeated:
                st.caption(
                    f"Run group {repeated['run_group_id']} · "
                    f"{repeated['repetitions']} measured repetitions · "
                    f"{repeated['warmup_runs']} warm-up pass(es)"
                )
                summary_rows = [
                    {"Metric": metric, **stats}
                    for metric, stats in repeated["summary"].items()
                ]
                st.dataframe(summary_rows, width="stretch", hide_index=True)
                st.write("Query latency distribution (ms)")
                st.json(repeated["query_latency_ms"])
                st.caption("Run IDs: " + ", ".join(repeated["run_ids"]))
                st.info(repeated["interpretation_note"])

            st.divider()
            if st.button("Refresh experiment history"):
                response = client.get("/experiments/history")
                response.raise_for_status()
                st.session_state["experiment_history"] = response.json()
            history = st.session_state.get("experiment_history", [])
            if history:
                st.dataframe(
                    [{"Run": item["run_id"], "Name": item["name"],
                      "Created": item["created_at"], **item["metrics"]}
                     for item in history],
                    width="stretch", hide_index=True,
                )


                st.divider()
                st.subheader("Statistically compare repeated runs")
                grouped_runs = {}
                for item in history:
                    metadata = item.get("metadata", {})
                    group_id = metadata.get("run_group_id") if isinstance(metadata, dict) else None
                    if group_id:
                        grouped_runs.setdefault(group_id, []).append(item)
                eligible_groups = {
                    group_id: items for group_id, items in grouped_runs.items()
                    if len(items) >= 2
                }
                if len(eligible_groups) >= 2:
                    group_labels = {
                        f"{items[0]['name']} · {len(items)} run(s) · {group_id[:8]}": group_id
                        for group_id, items in eligible_groups.items()
                    }
                    labels = list(group_labels)
                    first_group_label = st.selectbox(
                        "Baseline repeated-run group", labels, index=0,
                        key="statistics_first_group",
                    )
                    second_group_label = st.selectbox(
                        "Candidate repeated-run group", labels, index=1,
                        key="statistics_second_group",
                    )
                    statistical_metric = st.selectbox(
                        "Metric to test",
                        ["recall@1", "recall@3", "ndcg@1", "ndcg@3", "mrr"],
                        key="statistics_metric",
                    )
                    bootstrap_samples = st.number_input(
                        "Bootstrap samples", min_value=100, max_value=50000,
                        value=5000, step=500, key="bootstrap_samples",
                    )
                    if st.button(
                        "Run paired statistical comparison",
                        disabled=group_labels[first_group_label] == group_labels[second_group_label],
                    ):
                        response = client.post(
                            "/experiments/statistical-compare",
                            json={
                                "first_group_id": group_labels[first_group_label],
                                "second_group_id": group_labels[second_group_label],
                                "metric": statistical_metric,
                                "bootstrap_samples": int(bootstrap_samples),
                                "seed": 42,
                            },
                        )
                        response.raise_for_status()
                        st.session_state["statistical_comparison"] = response.json()

                    statistical_result = st.session_state.get("statistical_comparison")
                    if statistical_result:
                        st.write(
                            f"Mean paired difference (candidate − baseline): "
                            f"{statistical_result['mean_paired_difference']:.4f}"
                        )
                        interval = statistical_result["confidence_interval_95"]
                        st.write(
                            f"95% bootstrap confidence interval: "
                            f"[{interval['lower']:.4f}, {interval['upper']:.4f}]"
                        )
                        st.write(
                            f"Two-sided bootstrap p-value: "
                            f"{statistical_result['bootstrap_p_value']:.4f}"
                        )
                        st.caption(
                            f"{statistical_result['paired_query_count']} paired questions · "
                            f"{statistical_result['bootstrap_samples']} bootstrap samples"
                        )
                        st.info(statistical_result["interpretation"])
                else:
                    st.caption(
                        "Save at least two repeated-run groups, then refresh history "
                        "to compare them statistically."
                    )

                st.divider()
                st.subheader("Inspect an experiment")
                run_options = {
                    f"{item['name']} · {item['created_at']} · {item['run_id'][:8]}":
                    item["run_id"]
                    for item in history
                }
                selected_label = st.selectbox(
                    "Experiment run", list(run_options), key="detail_run"
                )
                if st.button("Load experiment details"):
                    response = client.get(f"/experiments/{run_options[selected_label]}")
                    response.raise_for_status()
                    st.session_state["experiment_detail"] = response.json()

                detail = st.session_state.get("experiment_detail")
                if detail:
                    st.write("Configuration")
                    st.json(detail.get("config", {}))
                    st.write("Aggregate metrics")
                    st.json(detail.get("metrics", {}))
                    query_rows = detail.get("query_results", [])
                    if query_rows:
                        query_labels = {
                            f"{index + 1}. {item['query']}": index
                            for index, item in enumerate(query_rows)
                        }
                        selected_query = st.selectbox(
                            "Inspect benchmark question", list(query_labels),
                            key="detail_query",
                        )
                        query = query_rows[query_labels[selected_query]]
                        left, right = st.columns(2)
                        left.metric("Query latency", f"{query['latency_ms']:.2f} ms")
                        right.metric(
                            "Relevant chunks found",
                            f"{len(query['found_relevant_chunk_ids'])}/"
                            f"{len(query['relevant_chunk_ids'])}",
                        )
                        st.write("Per-query metrics")
                        st.json(query.get("metrics", {}))
                        st.write("Retrieval diagnosis")
                        categories = query.get("failure_categories", [])
                        if categories:
                            for category in categories:
                                st.warning(category.replace("_", " ").title())
                        else:
                            st.caption("No diagnostic categories recorded for this run.")
                        for note in query.get("diagnostic_notes", []):
                            st.write(f"- {note}")
                        st.write("Missed relevant chunk IDs")
                        st.write(query.get("missed_relevant_chunk_ids") or "None")
                        st.write("Retrieved ranking")
                        for item in query.get("retrieved", []):
                            with st.expander(
                                f"#{item['rank']} · {item['source']} · "
                                f"score {item['score']:.4f}"
                            ):
                                st.write(item["text"])

                st.divider()
                st.subheader("Compare two experiment runs")
                if len(run_options) >= 2:
                    compare_labels = list(run_options)
                    first_label = st.selectbox(
                        "Baseline run", compare_labels, index=0, key="compare_first"
                    )
                    second_label = st.selectbox(
                        "Run to compare", compare_labels, index=1, key="compare_second"
                    )
                    if st.button(
                        "Compare runs",
                        disabled=run_options[first_label] == run_options[second_label],
                    ):
                        response = client.post(
                            "/experiments/compare",
                            json={"run_ids": [
                                run_options[first_label], run_options[second_label]
                            ]},
                        )
                        response.raise_for_status()
                        st.session_state["experiment_comparison"] = response.json()

                    comparison = st.session_state.get("experiment_comparison")
                    if comparison:
                        st.caption(
                            f"{comparison['first']['name']} → "
                            f"{comparison['second']['name']}; "
                            f"{comparison['common_query_count']} common question(s)"
                        )
                        metric_rows = [
                            {"Metric": key, **value}
                            for key, value in comparison["metrics"].items()
                        ]
                        if metric_rows:
                            st.dataframe(
                                metric_rows, width="stretch", hide_index=True
                            )
                            metric_names = [row["Metric"] for row in metric_rows]
                            chart_metric = st.selectbox(
                                "Metric to plot", metric_names, key="comparison_metric"
                            )
                            chart_values = comparison["metrics"][chart_metric]
                            st.bar_chart(
                                [
                                    {"Run": f"{comparison['first']['name']} · {comparison['first']['run_id'][:8]}",
                                     "Value": chart_values["first"]},
                                    {"Run": f"{comparison['second']['name']} · {comparison['second']['run_id'][:8]}",
                                     "Value": chart_values["second"]},
                                ],
                                x="Run", y="Value",
                            )
                        st.write("Per-question differences")
                        st.dataframe(
                            [{"Question": row["query"],
                              "Recall@K / metric changes": row["metric_deltas"],
                              "Baseline misses": row["first_missed"],
                              "Compared misses": row["second_missed"],
                              "Baseline latency (ms)": row["first_latency_ms"],
                              "Compared latency (ms)": row["second_latency_ms"]}
                             for row in comparison["query_comparison"]],
                            width="stretch", hide_index=True,
                        )

                        st.write("Observed configuration attribution")
                        attribution = comparison.get("attribution", {})
                        config_changes = attribution.get("configuration_changes", [])
                        if config_changes:
                            st.dataframe(config_changes, width="stretch", hide_index=True)
                        else:
                            st.caption("The recorded configurations are identical.")
                        st.write("Per-question outcome changes")
                        outcome_rows = attribution.get("query_outcomes", [])
                        if outcome_rows:
                            st.dataframe(
                                [{"Question": row["query"],
                                  "Metric deltas": row["metric_deltas"],
                                  "Diagnostics cleared": row["diagnostics_cleared"],
                                  "Diagnostics added": row["diagnostics_added"],
                                  "Missed relevant chunks (before → after)":
                                      f"{row['first_missed_count']} → {row['second_missed_count']}"}
                                 for row in outcome_rows],
                                width="stretch", hide_index=True,
                            )
                        st.info(attribution.get("interpretation_note", ""))
                else:
                    st.caption("Save at least two experiment runs to compare them.")
            else:
                st.caption("No saved runs loaded. Refresh experiment history.")

except (httpx.HTTPError, KeyError, ValueError) as exc:
    st.error(api_error_message(exc))
    st.info("Check that the FastAPI backend is running and configured.")