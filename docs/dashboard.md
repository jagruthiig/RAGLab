# Streamlit engineering dashboard

The Streamlit app is a client for FastAPI. Its four tabs provide:

- Upload UTF-8 `.txt` and `.md` documents.
- Ask questions and inspect source chunks.
- List and delete uploaded documents. Source files are stored locally and reloaded when the API starts with a configured pipeline.
- Configure retrieval and run the fixed benchmark.
- Inspect an individual run's configuration, aggregate metrics, query-level ranking, latency, missed relevant chunks, and deterministic failure diagnoses.
- Compare two runs side by side, including aggregate metric deltas and per-query differences.
- Run a controlled ablation matrix over chunk size, overlap, hybrid RRF constants, and reranker candidate-pool sizes.

## Install

```powershell
pip install -e ".[dev,api,generation,dashboard]"
```

Dense/hybrid retrieval and cross-encoder reranking additionally need:

```powershell
pip install -e ".[embeddings]"
```

## Start the app locally

For the default local setup, follow the complete two-terminal instructions in the [README](../README.md#run-raglab-locally). In short, install `.[api,dashboard,dev]`, enable the built-in pipeline, and start the API:

```powershell
$env:RAGLAB_ENABLE_DEFAULT_PIPELINE = "true"
python -m uvicorn raglab.api:app --reload
```

In a second terminal, activate the same virtual environment and run:

```powershell
python -m streamlit run streamlit_app.py
```

The default backend address is `http://127.0.0.1:8000`; change it in the dashboard sidebar if needed. This default uses BM25 and the extractive baseline, so an OpenAI key is not required. For a custom pipeline or OpenAI generation setup, see [api.md](api.md) and [generation.md](generation.md).

## Retrieval lab

Choose BM25, dense, or hybrid retrieval, set top-K, and optionally enable cross-encoder reranking. Applying a configuration rebuilds the in-memory index from the document library stored in the configured upload directory.

The experiment panel compares selected methods on the fixed benchmark. It reports Recall@K, nDCG@K, MRR, and latency, and stores the complete per-query records on the backend. Refresh history to load saved runs, inspect any run's ranked chunks and misses, or compare two runs. Metric deltas are descriptive; the small benchmark does not support claims of statistical significance.

## Current boundaries

This is a local engineering prototype. Uploaded source files are stored under `data/uploads/` by default and are reloaded when the API starts with a configured pipeline. The retrieval index is rebuilt in memory; it is not a persistent vector database. Experiment and trace records are stored as local JSON files. Dense retrieval and reranking may download models on first use. A shared API key can be enabled with `RAGLAB_API_KEY` and `RAGLAB_REQUIRE_API_KEY=true`, but there is no rate limiting or user-level authorization. Do not expose the API or dashboard directly to the public internet; read [SECURITY.md](../SECURITY.md) before deployment.


## Ablation studies

In the Retrieval Lab, select a retrieval method, chunk sizes, overlaps, and
evaluation cutoff. For hybrid retrieval, choose RRF constants. If reranking is
enabled, choose candidate-pool sizes. Run the matrix to create a saved
experiment for each configuration. The API limits one matrix to 40 runs.

The benchmark includes source-level and passage-level relevance judgments, including partial and complete evidence-span coverage at each K.
The experiment inspector displays per-query diagnoses such as a relevant
source with the wrong passage, evidence ranked below first place, a missing
relevant source, or repeated chunks from the same source. These are
rule-based signals to guide inspection, not proof of the retriever's internal
failure cause.


The experiment comparison view also summarizes observed attribution across
runs: changed configuration fields, aggregate metric deltas, and per-question
changes in missed evidence and diagnostic categories. Treat this as debugging
evidence rather than a causal conclusion; isolate one setting and repeat the
experiment before attributing an improvement to it.


The Retrieval Lab can also rank saved configurations by a selected quality
metric and mean latency. It shows the best-quality run, the fastest run, and
the Pareto-efficient trade-offs, with an optional latency ceiling. It does not
create a weighted score or automatically change the active retriever; use the
shortlist to plan a controlled follow-up experiment.


## Repeated experiment runs

The Retrieval lab can repeat one selected strategy against the fixed benchmark.
Choose the number of measured repetitions and warm-up passes, with optional
cross-encoder reranking. The result panel shows metric distributions, query
latency statistics, the shared run-group ID, and the saved run IDs. Each
repetition remains available in experiment history and can be inspected or
compared with the existing tools.

The seed field is recorded as metadata; it is not globally applied and does
not guarantee deterministic model execution.


## Statistical comparison

After saving at least two repeated-run groups and refreshing experiment
history, the Retrieval lab can compare them with a paired bootstrap. Select
the baseline and candidate groups and a metric such as Recall@K, nDCG@K, or
MRR. The result shows the candidate-minus-baseline mean difference, a 95%
bootstrap confidence interval, and a two-sided bootstrap p-value.

Each group's repetitions must use the same configuration and benchmark
questions. The method averages repetitions per question, then resamples
paired questions. This keeps repeated calls for one question from being
mistaken for independent questions. The current benchmark is small, so use
the statistics as exploratory evidence rather than a final significance
claim.


## Response-level diagnostics

The Ask tab displays deterministic diagnostics returned with each query. Checks include empty retrieval, abstention despite retrieved evidence, answers without citations, invalid or unused citation labels, and pipeline latency above the library threshold. Findings are observable symptoms, not proof of root cause. Semantic claim verdicts can be passed to `diagnose_response` separately; the online query endpoint does not call an LLM judge automatically.

The status is `healthy` when no checks fire, `needs_review` for warning-only findings, and `failed` when an error-level finding is present. Healthy means only that these checks found no issue.


## Pipeline traces

Each successful query includes a trace ID and stage timings for retrieval,
score filtering, prompt construction, and generation. Stages that do not run
because retrieval returns no evidence are marked `skipped`. The Ask tab
displays these timings.

The API exposes `GET /traces/{trace_id}` for inspecting a recorded trace. Trace history is also written to local JSON files under `reports/experiments/traces/` by default, so records survive an API restart when the same trace directory is retained. Traces are not yet linked to retrieval experiment-run IDs. Timings are measured inside the pipeline and exclude HTTP request overhead.


## Persistent trace history

The API writes each query trace to an individual JSON file. By default the
directory is `reports/experiments/traces/`; pass `trace_dir` to
`create_app` to choose another location. The `GET /traces?limit=100`
endpoint returns recent records and stage summaries (count, mean, median,
maximum duration, and failure count). The Ask tab shows the history, stage
summary, and a status filter.

A failed retrieval or generation call is recorded with status `error`, its
elapsed pipeline time, and a bounded exception message. Its trace ID is
returned in the `X-Trace-ID` response header. Since the pipeline currently
raises before returning a response, failed calls are represented as one
pipeline-level error stage rather than a partial breakdown of internal stages.

Trace records are local JSON runtime data. They survive API restarts when the
same trace directory is reused, but are not a distributed telemetry system.
They are not yet linked to retrieval experiment IDs, and the current history
endpoint summarizes only the records it loads (up to the requested limit).


## Retrieval-stage instrumentation

The query trace keeps its top-level pipeline stages and adds structured
retrieval details. Dense retrieval reports query-embedding and vector-search
time, index size, and embedding dimension. BM25 reports tokenization and
scoring time, query-term count, matched candidates, and its parameters.
Hybrid retrieval includes component timings/counts and RRF settings.
Reranked retrieval includes first-stage candidate counts and cross-encoder
reranking time. The Ask tab exposes the retrieval details as expandable JSON.

These timings are measurements from one execution, not statistically stable
benchmarks. Use repeated experiments for comparisons. The instrumentation
does not log query text embeddings or document contents.


## Generation usage and cost

The Ask tab displays provider-reported prompt, completion, and total tokens
when the configured generator exposes usage metadata. If both input and
output rates are configured on `OpenAIChatGenerator`, it also displays an
estimated USD cost. The trace history summary aggregates token counts and
available cost estimates across the loaded records.

RAGLab does not hard-code model prices. Configure current input and output
rates in USD per million tokens for the selected model. If rates are absent,
token counts remain visible and cost is marked unavailable. This is a
transparent estimate, not provider billing data. Custom generators that only
implement `generate(prompt)` continue to work, but cannot report usage
unless they also implement `generate_with_usage(prompt)` and return a
`GenerationResult`.


## Cost, latency, and answer-signal comparison

The Trace history section groups persisted query traces by the active retrieval
configuration and generation model. It reports mean latency, mean estimated
generation cost, token usage, citation presence, abstention rate, and the
share of traces whose deterministic diagnostics were healthy. After answer
reviews are saved, it also reports mean reference-answer F1, reviewed claim
faithfulness, and estimated cost per supported claim.

These are operational signals, not a semantic answer-quality score. A cited
answer can still be wrong, and a healthy diagnostic status does not prove
faithfulness. For a meaningful comparison, send the same questions against
the same document set under each configuration, and configure current model
pricing if you want cost estimates. The API endpoint is
`GET /traces/tradeoffs`.


## Answer review

Trace history now lets a reviewer select a successful query, optionally enter
a reference answer for lexical overlap scoring, and record a claim-level
support assessment against selected evidence chunks. The API saves the result
to the trace record, including citation structure, reference overlap, reviewed
grounding, and cost per supported claim when cost data is available.

The reviewer, not the software, supplies claim-support labels. These results
should not be presented as automatic semantic faithfulness judgments.


## End-to-end answer benchmark

The Retrieval lab tab includes an answer-generation benchmark. Select BM25, dense, or
hybrid retrieval and choose either the reference-answer dataset (lexical answer
relevance) or the answerability dataset (abstention behavior). The active pipeline's
generator is reused across configurations, while each method gets a separately
built retriever over the fixed benchmark corpus.

The results table includes answer relevance, citation structure, latency, and
provider token/cost metrics when available. These checks are not semantic
faithfulness evaluations. Generated answers and cited passage text are saved in
the local generation benchmark report directory; treat those reports as sensitive.


## Unified experiment report

The Retrieval lab tab can refresh a unified report across retrieval runs,
end-to-end answer benchmarks, and reviewed query traces. Records are grouped by
retrieval strategy, top-k, and reranking setting. Retrieval and generation
metrics are intentionally displayed separately: they may use different
benchmark question sets and relevance labels. Reviewed faithfulness appears
only when a trace has a manually submitted claim assessment.


## End-to-end configuration recommendations

The unified report panel can build a recommendation shortlist from saved benchmark and trace evidence. Set an answer-quality objective and optional reviewed-faithfulness, latency, and per-question cost ceilings. The dashboard displays eligible configurations, the Pareto-efficient subset, and exclusion counts. Missing measurements fail a requested constraint rather than being treated as a pass. Reviewed faithfulness depends on human claim labels; it is not generated automatically.
