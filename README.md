# Company-document RAG

A small, reproducible reference system for structure-aware ingestion, hybrid retrieval, permission-safe answers, and quality evaluation.

## What is included

- `rag_pipeline.py`: PDF, DOCX, Markdown, and text ingestion; heading/table-aware chunks; Hugging Face sentence embeddings in Chroma; BM25 plus reciprocal-rank fusion.
- `qa_engine.py`: role-filtered retrieval, extractive citations by default, optional OpenAI-compatible answer generation, abstention, and JSONL traces.
- `data/documents/` and `data/manifest.json`: 30 synthetic documents across HR, Finance, Engineering, Legal, Sales, Marketing, Operations, and Executive departments. Every document has explicit allowed roles.
- `evals/`: 35 expected-source and permission/refusal cases, metric thresholds, and the CI entry point.
- `notebooks/rag_experiments.ipynb`: chunking and retrieval experiment recipe and analysis.
- `.github/workflows/rag-evals.yml`: runs unit tests and the evaluation suite on every pull request.

## Setup and ingest

Python 3.11 is recommended. In an isolated virtual environment, install the dependencies and build the sample files (DOCX and PDF assets are generated reproducibly from the script):

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/generate_sample_corpus.py
.venv/bin/python rag_pipeline.py
```

The Hugging Face `sentence-transformers/all-MiniLM-L6-v2` model is downloaded on first ingest. Chroma's persistent index is stored under `.rag/chroma/`.

Access is deny-by-default: a file absent from the manifest, or a record without a non-empty `access_roles` list, is restricted to `executive`. Chroma stores role-specific rows and applies an exact role filter in the vector query; BM25 candidates are independently restricted before scoring. The output is additionally guarded against citations not present in the filtered retrieval result.

## Ask a question

```bash
.venv/bin/python qa_engine.py "What is the daily meal limit when travelling?" --role employee
```

The CLI returns the required JSON answer object. Each citation identifies the source document and chunk. With no `OPENAI_API_KEY`, answers are verbatim extractive sentences with citations (offline mode). To enable the optional OpenAI-compatible chat-completions provider:

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"  # optional
.venv/bin/python qa_engine.py "What was quarter three revenue?" --role finance_manager
```

The key is read from the environment, never stored in the repository. Each answer's trace is appended to `traces.jsonl` by default. A trace contains role filters, retrieved chunk IDs and both ranking scores, prompt, cited output, and per-stage latency. Restricted chunks are filtered before they can be included in the answer prompt.

## Evaluate

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m evals.run_evals
```

The eval command rebuilds a separate index in `.rag/eval-chroma/`, writes `evals/latest_metrics.json`, and exits non-zero on a permission leak, if recall@5, MRR, answer correctness, citation accuracy, or faithfulness falls below its threshold, or if p50 exceeds 5 seconds or p95 exceeds 10 seconds. The workflow runs both tests and evals for each pull request.

## Measured metrics

Latest local run (35 questions; quality scores are measured on the synthetic corpus; latency is a warm local run and varies by hardware):

| Metric | Result | CI threshold |
|---|---:|---:|
| Retrieval recall@5 | 1.0000 | >= 0.80 |
| MRR | 1.0000 | >= 0.80 |
| Answer correctness | 1.0000 | >= 0.80 |
| Citation accuracy | 1.0000 | >= 0.95 |
| Faithfulness | 1.0000 | 1.00 |
| Permission leak rate | 0.0000 | 0.00 |
| Latency p50 | 11.647 ms | <= 5000 ms |
| Latency p95 | 19.045 ms | <= 10000 ms |

See [`evals/latest_metrics.json`](evals/latest_metrics.json) for machine-readable results. Recall@5/MRR are measured over answerable cases; answer correctness and citation accuracy include refusals; faithfulness checks cited sentences against their source excerpts; permission leak rate checks all retrieved chunks and citations. A clean checkout regenerates corpus files and metrics using the setup/evaluation commands above.

## Demo recording outline (3-4 minutes)

1. Ask the quarter-three revenue question as `intern`, then as `finance_manager`; show that the intern receives the generic refusal and the finance manager receives a cited answer.
2. Show the answer's `trace_id`, then open the corresponding JSONL trace to inspect its access filter, chunk scores, prompt, citations, and latency.
3. Change an expected source or answer in `evals/questions.json`, run `.venv/bin/python -m evals.run_evals`, and show the failing threshold; restore the fixture afterward.
4. Open the metrics JSON and describe recall, MRR, correctness, citations, faithfulness, leakage, and latency.

The outline is provided for recording; this repository does not include a captured video.
