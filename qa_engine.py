"""Cited, permission-aware question answering with per-answer trace records."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from rag_pipeline import RAGPipeline, tokenize


REFUSAL = "I don't have enough information to answer that."
_NORMALIZE_RE = re.compile(r"[^a-z0-9$% ]")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "how", "in", "is", "it", "may", "must", "of", "on", "or", "the", "to",
    "was", "what", "when", "where", "which", "who", "why", "with",
}
_QUARTERS = {
    "first": 1, "1": 1, "one": 1, "second": 2, "2": 2, "two": 2,
    "third": 3, "3": 3, "three": 3, "fourth": 4, "4": 4, "four": 4,
}


def _normalize_evidence(text: str) -> str:
    return re.sub(r"\s+", " ", _NORMALIZE_RE.sub(" ", text.lower())).strip()


def _quarter_number(text: str) -> int | None:
    match = re.search(
        r"\b(?:q|quarter)\s*(first|second|third|fourth|one|two|three|four|[1-4])\b"
        r"|\b(first|second|third|fourth|one|two|three|four)\s+quarter\b",
        text.lower(),
    )
    if not match:
        return None
    value = next(group for group in match.groups() if group)
    return _QUARTERS[value]


class AnswerGenerator(Protocol):
    def generate(self, question: str, contexts: list[dict[str, Any]]) -> tuple[str, list[int], str]: ...


class ExtractiveGenerator:
    """Offline answerer that only returns verbatim source sentences with citation refs."""

    def generate(self, question: str, contexts: list[dict[str, Any]]) -> tuple[str, list[int], str]:
        prompt = (
            "Answer only with exact source sentences that support the question. "
            "Append the supplied citation reference to each sentence. If unsupported, abstain.\n"
            f"Question: {question}\n"
            f"Sources:\n{json.dumps(contexts, ensure_ascii=False)}"
        )
        query_terms = {term for term in tokenize(question) if term not in _STOP_WORDS}
        query_quarter = _quarter_number(question)
        candidates: list[tuple[float, int, str]] = []
        for context in contexts:
            sentences = re.split(r"(?<=[.!?])\s+|\n+", context["text"])
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 12:
                    continue
                sentence_quarter = _quarter_number(sentence)
                if query_quarter is not None and sentence_quarter != query_quarter:
                    continue
                terms = {term for term in tokenize(sentence) if term not in _STOP_WORDS}
                overlap = len(query_terms & terms) / max(1, len(query_terms))
                minimum_shared_terms = 1 if len(query_terms) <= 2 else 2
                if overlap >= 0.3 and len(query_terms & terms) >= minimum_shared_terms:
                    candidates.append((overlap, context["ref"], sentence))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        selected: list[str] = []
        refs: list[int] = []
        for _, ref, sentence in candidates[:3]:
            selected.append(f"{sentence} [{ref}]")
            refs.append(ref)
        return " ".join(selected), sorted(set(refs)), prompt


class OpenAIAnswerGenerator:
    """Optional OpenAI-compatible chat-completions provider, enabled by OPENAI_API_KEY."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")

    def generate(self, question: str, contexts: list[dict[str, Any]]) -> tuple[str, list[int], str]:
        import urllib.error
        import urllib.request

        prompt = (
            "Answer using only exact source sentences from the supplied accessible sources. "
            "Append its [ref] citation to every sentence. "
            "If the sources do not support the answer, return exactly: "
            f"{REFUSAL}\nQuestion: {question}\nSources:\n{json.dumps(contexts, ensure_ascii=False)}"
        )
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "You are a grounded company-document QA assistant."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Answer model request failed: {exc}") from exc
        answer = payload["choices"][0]["message"]["content"].strip()
        refs = sorted({int(ref) for ref in re.findall(r"\[(\d+)\]", answer)})
        return answer, refs, prompt


def _default_generator() -> AnswerGenerator:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return OpenAIAnswerGenerator(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    return ExtractiveGenerator()


class QAEngine:
    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        generator: AnswerGenerator | None = None,
        trace_path: str | Path = "traces.jsonl",
        top_k: int = 5,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.generator = generator or _default_generator()
        self.trace_path = Path(trace_path)
        self.top_k = top_k

    def ask(self, question: str, user_role: str) -> dict[str, Any]:
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        retrieval_started = started
        results = self.pipeline.search(question, user_role, top_k=self.top_k)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        eligible_results = [
            result for result in results if user_role in result.chunk.access_roles
        ]
        contexts = [
            {"ref": ref, "chunk_id": result.chunk.chunk_id, "doc_id": result.chunk.doc_id, "text": result.chunk.text}
            for ref, result in enumerate(eligible_results, start=1)
        ]
        prompt = ""
        generation_ms = 0.0
        citations: list[dict[str, Any]] = []
        support_started = time.perf_counter()
        evidence_answer, evidence_refs, _ = ExtractiveGenerator().generate(question, contexts)
        support_check_ms = (time.perf_counter() - support_started) * 1000
        if evidence_refs and contexts:
            generation_started = time.perf_counter()
            if isinstance(self.generator, ExtractiveGenerator):
                answer, refs = evidence_answer, evidence_refs
            else:
                answer, refs, prompt = self.generator.generate(question, contexts)
            generation_ms = (time.perf_counter() - generation_started) * 1000
            answer = answer.strip()
            claims = re.findall(r"(.+?)\[(\d+)\]", answer, flags=re.DOTALL)
            remaining = re.sub(r".+?\[\d+\]", "", answer, flags=re.DOTALL)
            valid_refs = set(range(1, len(eligible_results) + 1))
            evidence_by_ref = {context["ref"]: context["text"] for context in contexts}
            valid_claims = bool(claims) and all(
                int(ref) in valid_refs
                and _normalize_evidence(claim) in _normalize_evidence(evidence_by_ref[int(ref)])
                for claim, ref in claims
            )
            citations_complete = not remaining.strip(" \t\r\n.,;:!?")
            if (
                answer.lower() == REFUSAL.lower()
                or not valid_claims
                or not citations_complete
                or set(refs) != {int(ref) for _, ref in claims}
            ):
                answer, refs = REFUSAL, []
            else:
                citations = [
                    {
                        "ref": ref,
                        "doc_id": eligible_results[ref - 1].chunk.doc_id,
                        "title": eligible_results[ref - 1].chunk.title,
                        "chunk_id": eligible_results[ref - 1].chunk.chunk_id,
                        "excerpt": eligible_results[ref - 1].chunk.text,
                    }
                    for ref in refs
                ]
        else:
            answer = REFUSAL
        grounded = bool(citations) and answer != REFUSAL
        trace = {
            "trace_id": trace_id,
            "question": question,
            "user_role": user_role,
            "access_filters": {"access_role": user_role, "applied_before_retrieval": True},
            "retrieved_chunks": [
                {
                    "chunk_id": result.chunk.chunk_id,
                    "doc_id": result.chunk.doc_id,
                    "text": result.chunk.text,
                    "semantic_score": result.semantic_score,
                    "keyword_score": result.keyword_score,
                    "rrf_score": result.rrf_score,
                    "access_roles": list(result.chunk.access_roles),
                }
                for result in eligible_results
            ],
            "prompt": prompt,
            "final_answer": answer,
            "citations": citations,
            "latency_ms": {
                "retrieval": round(retrieval_ms, 3),
                "support_check": round(support_check_ms, 3),
                "generation": round(generation_ms, 3),
                "total": round((time.perf_counter() - started) * 1000, 3),
            },
        }
        self._write_trace(trace)
        return {
            "question": question,
            "user_role": user_role,
            "answer": answer,
            "citations": citations,
            "grounded": grounded,
            "trace_id": trace_id,
        }

    def _write_trace(self, trace: dict[str, Any]) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--role", required=True)
    parser.add_argument("--docs", default="data/documents")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--vector-path", default=".rag/chroma")
    parser.add_argument("--traces", default="traces.jsonl")
    parser.add_argument("--ingest", action="store_true")
    args = parser.parse_args()
    pipeline = RAGPipeline(args.docs, args.manifest, args.vector_path)
    if args.ingest:
        pipeline.ingest()
    print(json.dumps(QAEngine(pipeline, trace_path=args.traces).ask(args.question, args.role), indent=2))


if __name__ == "__main__":
    main()
