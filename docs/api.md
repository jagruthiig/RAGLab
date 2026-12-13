# FastAPI backend

The API exposes document Q&A, retrieval configuration, and fixed-dataset retrieval experiments. It receives a configured `RAGPipeline`; model clients are not created during module import.

## Install and run

For the default local API and dashboard, install the project from the repository root:

```powershell
python -m pip install -e ".[api,dashboard,dev]"
```

Enable the built-in BM25 pipeline before starting FastAPI:

```powershell
$env:RAGLAB_ENABLE_DEFAULT_PIPELINE = "true"
python -m uvicorn raglab.api:app --reload
```

The default generator is an extractive baseline and does not require an API key. In a second terminal, activate the same virtual environment and start the dashboard with `python -m streamlit run streamlit_app.py`.

For dense/hybrid retrieval or reranking, install the embeddings extra:

```powershell
python -m pip install -e ".[embeddings]"
```

For a custom pipeline or the optional OpenAI generator, see [generation.md](generation.md). The custom `create_app(pipeline)` interface remains available for applications that supply their own retriever and generator.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API and document-count status |
| GET | `/documents` | List uploaded documents |
| DELETE | `/documents/{document_id}` | Delete an uploaded document and rebuild the active index |
| POST | `/documents/upload` | Upload and index UTF-8 .txt/.md |
| POST | `/query` | Ask a question over all documents or selected `document_ids`; return citations plus pipeline latency |
| GET | `/retrieval/config` | Read active retrieval settings |
| PUT | `/retrieval/config` | Rebuild uploaded corpus with BM25, dense, or hybrid |
| POST | `/experiments/run` | Run selected methods on the fixed benchmark |
| GET | `/experiments/history` | Read saved experiment JSON records |
| GET | `/experiments/{run_id}` | Inspect aggregate and per-query results for one run |
| POST | `/experiments/compare` | Compare two saved runs, including metric deltas and missed chunks |
| POST | `/experiments/ablation` | Run a bounded chunking, RRF, and reranking parameter sweep |
| POST | `/experiments/recommend` | Rank saved retrieval runs by quality and latency |
| POST | `/experiments/recommend-complete` | Shortlist end-to-end configurations with quality, faithfulness, latency, and cost constraints |
| POST | `/experiments/repeat` | Repeat one configuration with warm-ups and latency/metric distributions |

The `/query` response includes `latency_ms`, measuring retrieval, evidence preparation, and generation inside the RAG pipeline. It does not include the complete HTTP round trip. Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Retrieval configuration example

```json
{
  "strategy": "hybrid",
  "top_k": 5,
  "rerank": false,
  "candidate_k": 20
}
```

Changing the strategy rebuilds the in-memory retrieval index from the document library in the configured upload directory. Dense and hybrid methods require the embeddings extra. Enabling reranking also requires Sentence Transformers and downloads the cross-encoder model on first use.

## Experiment request example

```json
{
  "strategies": ["bm25", "dense", "hybrid"],
  "top_k": 5,
  "rerank_hybrid": false
}
```

Experiments use the checked-in eight-document, thirteen-question development benchmark and save per-query diagnostics under `reports/experiments/`. This is a small smoke-test dataset, not evidence that one retrieval method is generally superior.

## Limits

Uploads are limited to 5 MB and support UTF-8 text and Markdown. Uploaded source files are stored on disk (by default in `data/uploads/`) and are reloaded when the API starts with a configured pipeline; the retrieval index itself is rebuilt in memory and is not a persistent vector database. Experiment records and query traces are stored as local JSON files. A shared API key can be enabled with `RAGLAB_API_KEY` and `RAGLAB_REQUIRE_API_KEY=true`, but there is no rate limiting or user-level authorization. This is a single-instance engineering prototype, not a production-hardened multi-user service.


## Inspect and compare experiments

Use the run ID returned by `POST /experiments/run` or listed by
`GET /experiments/history` to inspect one saved record:

```text
GET /experiments/{run_id}
```

Compare two different saved run IDs:

```json
{
  "run_ids": [
    "11111111111111111111111111111111",
    "22222222222222222222222222222222"
  ]
}
```

The comparison reports the second run's metric change relative to the first,
plus per-question metric changes, latency, and missed relevant chunk IDs.
Positive metric deltas generally mean improvement for Recall, nDCG, and MRR;
latency deltas are better when negative. These are descriptive comparisons,
not statistical significance tests. Run IDs are validated before reading files.


## Run an ablation matrix

`POST /experiments/ablation` accepts a controlled parameter matrix. For example:

```json
{
  "strategy": "bm25",
  "chunk_sizes": [250, 500, 1000],
  "chunk_overlaps": [0, 50],
  "top_k": 5,
  "rrf_constants": [20, 60, 100],
  "rerank": false,
  "candidate_ks": [20]
}
```

The runner saves each configuration as a normal experiment record, so it can
be inspected and compared through the existing history and detail endpoints.
The matrix is limited to 40 configurations per request. RRF values matter only
for hybrid retrieval; candidate-pool values matter only when reranking is on.

**Ground-truth limitation:** the current benchmark labels relevant source files,
not individual passages. When a source is split into multiple chunks, every
chunk from that source is currently treated as relevant. The API returns this
warning with each sweep. Chunk-size and overlap results are therefore
preliminary, not a reliable passage-level ranking of chunking strategies.


## Recommend saved configurations

`POST /experiments/recommend` ranks saved runs using a requested quality
metric and mean latency. For example:

```json
{
  "quality_metric": "passage_coverage@3",
  "max_latency_ms": 100
}
```

The latency ceiling is optional. The response identifies the best-quality run,
the fastest eligible run, and the Pareto frontier. It does not collapse quality
and speed into a weighted score. Runs should use the same benchmark and
compatible evaluation settings; mixed strategies or models need controlled
follow-up comparisons.


## Repeat a configuration

`POST /experiments/repeat` runs one retrieval strategy repeatedly against the
fixed benchmark. For example:

```json
{
  "strategy": "bm25",
  "top_k": 5,
  "repetitions": 5,
  "warmup_runs": 1,
  "seed": 42
}
```

The response includes the IDs of individually saved runs, a shared run-group
ID, runtime metadata, and mean, population standard deviation, median, and
nearest-rank p95 for each shared metric. Query latency is summarized across
all measured queries. Repetitions are limited to 10 and warm-up passes to 3.
The seed is recorded, not globally applied; it does not guarantee deterministic
execution across models or hardware.


## Statistically compare repeated-run groups

`POST /experiments/statistical-compare` compares the same benchmark questions
across two repeated-run groups:

```json
{
  "first_group_id": "baseline-group-id",
  "second_group_id": "candidate-group-id",
  "metric": "recall@3",
  "bootstrap_samples": 5000,
  "seed": 42
}
```

Each group needs at least two saved repetitions. The endpoint averages each
question's metric within each group, then bootstraps paired question-level
differences. It returns the mean difference, a 95% percentile confidence
interval, and a two-sided centered-bootstrap p-value. Positive differences
favor the second group for higher-is-better metrics. The p-value is an
approximation, not an exact randomization test; small benchmarks require
cautious interpretation.


## Generation usage and cost

When the provider response includes token usage, `/query` returns
`generation_usage` with prompt, completion, and total token counts plus the
provider and model. These counts come from the provider response; RAGLab does
not approximate them with a generic tokenizer.

Cost is optional and is calculated only when both
`input_cost_per_million_tokens` and `output_cost_per_million_tokens` are
configured on `OpenAIChatGenerator`. Supply the current rates for the chosen
model in USD per million tokens. RAGLab deliberately does not hard-code
provider prices, which can change and may differ by model or account. The
result is an estimate based on those configured rates, not an invoice.

The same usage and estimate are persisted in the trace record. The
`GET /traces` summary aggregates reported tokens and any available cost
estimates. Generators that implement only `generate(prompt)` remain
compatible, but report no usage metadata.


### Trace trade-off analysis

`GET /traces/tradeoffs?limit=1000` groups recent traces by the retrieval
configuration and generation model recorded when each query ran. It reports
latency, available token/cost data, citation presence, abstention, and
diagnostic status rates.

The quality-related fields are operational signals only. Citation presence
does not establish that a citation supports a claim, and a healthy diagnostic
status is not a semantic faithfulness judgment. For controlled comparisons,
use the same question set and document corpus for each configuration.


### Evaluate a saved answer trace

`POST /traces/{trace_id}/evaluate` accepts an optional `reference_answer`
and optional `claim_assessments`. It calculates structural citation metrics,
lexical reference-answer relevance, and (when supplied) claim-support metrics.
Reviewed claim assessments must include evidence chunk IDs from that trace.
The evaluation is saved back into the trace JSON record.

New successful traces persist the generated answer and citation text so that
they can be reviewed later. Treat the trace directory as sensitive local data.
Older traces without these fields return a conflict response.


## End-to-end generation benchmark

Use `POST /experiments/generation-run` to compare full answer-generation pipelines.
The request accepts retrieval strategies, top-k, an optional hybrid reranker, and
a dataset selector (`reference` or `answerability`). Each configuration reuses
the active pipeline's generator and the fixed benchmark corpus, while building
its own retriever. Results are written under
`reports/experiments/generation/`; each record contains generated answers and
cited passage text, so treat these files as potentially sensitive.


## Unified experiment report

`GET /experiments/report` combines saved retrieval benchmark runs,
end-to-end generation benchmark runs, and query traces with answer evaluations.
It groups records by retrieval strategy, top-k, and reranking setting. Retrieval
and answer metrics remain in separate sections because their benchmark datasets
and labels may differ. Reviewed trace metrics are aggregated only from traces
with saved human-supplied evaluations.


## End-to-end configuration recommendations

`POST /experiments/recommend-complete` builds a fresh unified report and filters configurations using optional minimum retrieval quality, minimum answer quality, minimum human-reviewed faithfulness, maximum mean generation latency, and maximum generation cost per question. The selected quality metric is maximized; latency and cost are minimized where consistently available. Constraints are hard gates, not weights. A requested threshold excludes a row when the corresponding measurement is missing. The Pareto shortlist is not a production guarantee: compare runs using the same dataset, corpus, generator, prompt, and runtime conditions.
