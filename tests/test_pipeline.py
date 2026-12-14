import json
import tempfile
import unittest
from pathlib import Path

from rag_pipeline import (
    BM25Index,
    Chunk,
    Document,
    RAGPipeline,
    SearchResult,
    chunk_document,
    load_documents,
)


class FakeEmbedder:
    def encode(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeCollection:
    def __init__(self, chunks):
        self.chunks = chunks
        self.where = None

    def query(self, query_embeddings, n_results, where, include):
        self.where = where
        matching = [chunk for chunk in self.chunks if where["access_role"] in chunk.access_roles]
        matching = matching[:n_results]
        return {
            "ids": [[f"{chunk.chunk_id}@@{where['access_role']}" for chunk in matching]],
            "distances": [[0.1 for _ in matching]],
        }


class ChunkingTests(unittest.TestCase):
    def test_heading_path_and_table_are_preserved(self):
        document = Document(
            doc_id="policy",
            title="Policy",
            department="hr",
            access_roles=("employee",),
            path="policy.md",
            text="# Travel\n## Meals\nMeal limit is $75.\n\n| Item | Limit |\n| --- | --- |\n| Meals | $75 |",
        )
        chunks = chunk_document(document, max_chars=20)
        self.assertEqual(chunks[0].heading_path, ("Travel", "Meals"))
        table_chunks = [chunk for chunk in chunks if "| Item | Limit |" in chunk.text]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("| Meals | $75 |", table_chunks[0].text)

    def test_missing_manifest_access_defaults_to_executive_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "memo.txt").write_text("Confidential memo.", encoding="utf-8")
            documents = load_documents(root, root / "missing.json")
        self.assertEqual(documents[0].access_roles, ("executive",))

    def test_vector_query_is_filtered_by_role_and_search_returns_only_allowed_chunks(self):
        chunks = [
            Chunk("finance:1", "finance", "Results", "finance", ("finance_manager",), ("Results",), "Q3 revenue was $12 million.", "finance.txt"),
            Chunk("public:1", "public", "Travel", "hr", ("employee", "intern", "finance_manager"), ("Travel",), "Meal limit is $75.", "travel.md"),
        ]
        pipeline = RAGPipeline(embedder=FakeEmbedder())
        pipeline.chunks = chunks
        pipeline.chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        pipeline.bm25 = BM25Index(chunks)
        pipeline.collection = FakeCollection(chunks)
        results = pipeline.search("What is the revenue?", "intern")
        self.assertEqual(pipeline.collection.where, {"access_role": "intern"})
        self.assertTrue(all("intern" in result.chunk.access_roles for result in results))
        self.assertNotIn("finance", {result.chunk.doc_id for result in results})


if __name__ == "__main__":
    unittest.main()
