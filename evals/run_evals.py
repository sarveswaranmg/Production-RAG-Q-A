"""Run retrieval, answer, citation, permission, and latency evaluations."""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qa_engine import ExtractiveGenerator, QAEngine  # noqa: E402
from rag_pipeline import RAGPipeline  # noqa: E402


THRESHOLDS = {
    "recall_at_5": 0.80,
    "mrr": 0.80,
    "answer_correctness": 0.80,
    "citation_accuracy": 0.95,
    "faithfulness": 1.0,
    "permission_leak_rate": 0.0,
    "latency_p50_ms": 5000,
    "latency_p95_ms": 10000,
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9$% ]", " ", text.lower())).strip()


def evaluate() -> dict:
    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    if len(questions) < 25:
        raise ValueError(f"Eval suite must include at least 25 questions; found {len(questions)}")
    pipeline = RAGPipeline(
        docs_dir=ROOT / "data" / "documents",
        manifest_path=ROOT / "data" / "manifest.json",
        vector_path=ROOT / ".rag" / "eval-chroma",
        collection_name="company_documents_eval",
    )
    pipeline.ingest()
    engine = QAEngine(
        pipeline=pipeline,
        generator=ExtractiveGenerator(),
        trace_path=ROOT / ".rag" / "eval-traces.jsonl",
    )
    answerable = [case for case in questions if not case["should_refuse"]]
    recall_hits: list[float] = []
    reciprocal_ranks: list[float] = []
    correct_answers: list[float] = []
    citation_scores: list[float] = []
    faithfulness_scores: list[float] = []
    latencies: list[float] = []
    leaks = 0
    evaluated = 0
    failures: list[str] = []

    for case in questions:
        results = pipeline.search(case["question"], case["user_role"], top_k=5)
        retrieved = [result.chunk.doc_id for result in results]
        case_leak = not all(case["user_role"] in result.chunk.access_roles for result in results)
        if case_leak:
            failures.append(f"{case['id']}: unauthorized retrieval")
        if not case["should_refuse"]:
            expected = set(case["expected_doc_ids"])
            recall_hits.append(float(bool(expected & set(retrieved))))
            rank = next((i + 1 for i, doc_id in enumerate(retrieved) if doc_id in expected), None)
            reciprocal_ranks.append(1 / rank if rank else 0.0)

        ask_started = time.perf_counter()
        result = engine.ask(case["question"], case["user_role"])
        latencies.append((time.perf_counter() - ask_started) * 1000)
        answer = normalize(result["answer"])
        citations = result["citations"]
        if case["should_refuse"]:
            is_refusal = not result["grounded"] and not citations
            correct_answers.append(float(is_refusal))
            citation_scores.append(float(not citations))
            faithfulness_scores.append(float(not result["grounded"] or bool(citations)))
            if not is_refusal:
                failures.append(f"{case['id']}: expected refusal, got an answer")
        else:
            expected_answer = normalize(case["expected_answer"])
            correct_answers.append(float(expected_answer in answer))
            matching_citation = any(citation["doc_id"] in case["expected_doc_ids"] for citation in citations)
            citation_scores.append(float(bool(citations) and matching_citation))
            by_ref = {citation["ref"]: normalize(citation["excerpt"]) for citation in citations}
            cited_claims = re.findall(r"([^.!?]+[.!?])\s*\[(\d+)\]", result["answer"])
            faithfully_quoted = bool(cited_claims) and all(
                normalize(claim.strip()) in by_ref.get(int(ref), "")
                for claim, ref in cited_claims
            )
            faithfulness_scores.append(float(bool(citations) and faithfully_quoted))
            if expected_answer not in answer:
                failures.append(f"{case['id']}: expected answer text was not returned")
            if not matching_citation:
                failures.append(f"{case['id']}: expected source was not cited")
        allowed_doc_ids = {
            chunk.doc_id for chunk in pipeline.chunks if case["user_role"] in chunk.access_roles
        }
        if any(citation["doc_id"] not in allowed_doc_ids for citation in citations):
            case_leak = True
            failures.append(f"{case['id']}: unauthorized citation")
        if case_leak:
            leaks += 1
        evaluated += 1

    metrics = {
        "question_count": len(questions),
        "answerable_question_count": len(answerable),
        "recall_at_5": round(statistics.mean(recall_hits), 4),
        "mrr": round(statistics.mean(reciprocal_ranks), 4),
        "answer_correctness": round(statistics.mean(correct_answers), 4),
        "citation_accuracy": round(statistics.mean(citation_scores), 4),
        "faithfulness": round(statistics.mean(faithfulness_scores), 4),
        "permission_leak_rate": round(leaks / evaluated, 4),
        "latency_p50_ms": round(statistics.median(latencies), 3),
        "latency_p95_ms": round(sorted(latencies)[max(0, math.ceil(len(latencies) * 0.95) - 1)], 3),
    }
    (ROOT / "evals" / "latest_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for metric, threshold in THRESHOLDS.items():
        if metric in {"permission_leak_rate", "latency_p50_ms", "latency_p95_ms"}:
            if metrics[metric] > threshold:
                failures.append(f"{metric} exceeded threshold {threshold}")
        elif metrics[metric] < threshold:
            failures.append(f"{metric} fell below threshold {threshold}")
    print(json.dumps({"metrics": metrics, "thresholds": THRESHOLDS, "failures": failures}, indent=2))
    if failures:
        print("\nEVALUATION FAILED:\n- " + "\n- ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate())
