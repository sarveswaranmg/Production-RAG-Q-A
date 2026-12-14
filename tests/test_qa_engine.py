import json
import tempfile
import unittest
from pathlib import Path

from qa_engine import ExtractiveGenerator, QAEngine, REFUSAL
from rag_pipeline import Chunk, SearchResult


class StubPipeline:
    def __init__(self, results):
        self.results = results
        self.role = None

    def search(self, question, user_role, top_k=5):
        self.role = user_role
        return self.results


class SpyGenerator:
    def __init__(self):
        self.called = False

    def generate(self, question, contexts):
        self.called = True
        return "Unsupported claim [1]", [1], "prompt"


class QAEngineTests(unittest.TestCase):
    def test_unsupported_question_refuses_and_writes_trace(self):
        with tempfile.TemporaryDirectory() as temporary:
            trace_path = Path(temporary) / "trace.jsonl"
            pipeline = StubPipeline([])
            result = QAEngine(pipeline, trace_path=trace_path).ask("Unknown question?", "intern")
            trace = json.loads(trace_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["citations"], [])
        self.assertFalse(result["grounded"])
        self.assertEqual(trace["access_filters"]["access_role"], "intern")
        self.assertTrue(trace["access_filters"]["applied_before_retrieval"])
        self.assertIn("latency_ms", trace)

    def test_answer_cites_only_retrieved_chunk(self):
        chunk = Chunk(
            "travel:1", "travel", "Travel Policy", "hr", ("employee",),
            ("Travel", "Meals"), "Employees can claim up to $75 per day for meals.", "travel.md",
        )
        result = SearchResult(chunk, 0.9, 2.0, 0.03)
        with tempfile.TemporaryDirectory() as temporary:
            trace_path = Path(temporary) / "trace.jsonl"
            pipeline = StubPipeline([result])
            response = QAEngine(
                pipeline, generator=ExtractiveGenerator(), trace_path=trace_path,
            ).ask("What is the meal limit?", "employee")
        self.assertTrue(response["grounded"])
        self.assertEqual(response["citations"][0]["doc_id"], "travel")
        self.assertIn("[1]", response["answer"])
        self.assertEqual(pipeline.role, "employee")

    def test_quarter_mismatch_does_not_reuse_nearby_revenue_fact(self):
        contexts = [
            {
                "ref": 1,
                "chunk_id": "q3:1",
                "doc_id": "q3",
                "text": "Quarter three revenue was $12.4 million.",
            },
            {
                "ref": 2,
                "chunk_id": "budget:1",
                "doc_id": "budget",
                "text": "The annual plan assumes 12 percent revenue growth.",
            },
        ]
        answer, refs, _ = ExtractiveGenerator().generate(
            "What was the exact fourth quarter revenue?", contexts,
        )
        self.assertEqual(answer, "")
        self.assertEqual(refs, [])

    def test_single_generic_overlap_is_not_enough_evidence(self):
        examples = [
            (
                "Which new regions are in the confidential board strategy?",
                "New employees complete security training during the first week.",
            ),
            (
                "How quickly are privacy requests acknowledged?",
                "The hiring manager submits a laptop request five business days before the start date.",
            ),
            (
                "What discount may sales representatives offer?",
                "The company offers dental and vision plans.",
            ),
        ]
        for question, text in examples:
            with self.subTest(question=question):
                answer, refs, _ = ExtractiveGenerator().generate(
                    question,
                    [{"ref": 1, "chunk_id": "unrelated:1", "doc_id": "unrelated", "text": text}],
                )
                self.assertEqual(answer, "")
                self.assertEqual(refs, [])

    def test_unsupported_context_is_not_sent_to_configured_model(self):
        chunk = Chunk(
            "benefits:1", "benefits", "Benefits", "hr", ("intern",),
            ("Benefits",), "The company offers dental and vision plans.", "benefits.txt",
        )
        pipeline = StubPipeline([SearchResult(chunk, 0.9, 2.0, 0.03)])
        generator = SpyGenerator()
        with tempfile.TemporaryDirectory() as temporary:
            response = QAEngine(
                pipeline, generator=generator, trace_path=Path(temporary) / "trace.jsonl",
            ).ask("How quickly are privacy requests acknowledged?", "intern")
        self.assertEqual(response["answer"], REFUSAL)
        self.assertFalse(generator.called)
        self.assertEqual(response["citations"], [])


if __name__ == "__main__":
    unittest.main()
