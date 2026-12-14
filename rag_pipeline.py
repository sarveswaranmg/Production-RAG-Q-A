"""Document ingestion, structure-aware chunking, and permission-aware hybrid search."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".markdown"}
DEFAULT_RESTRICTED_ROLE = "executive"
DEFAULT_ROLES = (
    "intern",
    "employee",
    "finance_manager",
    "engineering_manager",
    "legal_counsel",
    "executive",
)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    department: str
    access_roles: tuple[str, ...]
    path: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    access_roles: tuple[str, ...]
    heading_path: tuple[str, ...]
    text: str
    source_path: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    semantic_score: float
    keyword_score: float
    rrf_score: float


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> Any: ...


class HuggingFaceEmbedder:
    """Local sentence-transformers embeddings; the model is downloaded on first use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install requirements.txt to use Hugging Face embeddings."
            ) from exc
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> Any:
        return self.model.encode(texts, normalize_embeddings=True)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    normalized = []
    for token in tokens:
        if len(token) > 4 and token.endswith("ies"):
            normalized.append(token[:-3] + "y")
        elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            normalized.append(token[:-1])
        else:
            normalized.append(token)
    return normalized


class BM25Index:
    """Small dependency-free BM25 index over exactly the same chunks as vector search."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(f"{' '.join(c.heading_path)} {c.text}") for c in chunks]
        self.avg_length = sum(map(len, self.tokens)) / max(1, len(self.tokens))
        self.term_frequencies: list[dict[str, int]] = []
        document_frequency: dict[str, int] = {}
        for doc_tokens in self.tokens:
            frequencies: dict[str, int] = {}
            for token in doc_tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            self.term_frequencies.append(frequencies)
            for token in frequencies:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        self.document_frequency = document_frequency

    def score(self, query: str, eligible_indices: Iterable[int] | None = None) -> dict[int, float]:
        terms = tokenize(query)
        eligible = set(eligible_indices) if eligible_indices is not None else set(range(len(self.chunks)))
        scores: dict[int, float] = {}
        count = len(eligible)
        if not count:
            return scores
        average_length = sum(len(self.tokens[index]) for index in eligible) / count
        eligible_frequency = {
            term: sum(term in self.term_frequencies[index] for index in eligible)
            for term in set(terms)
        }
        for index in eligible:
            frequencies = self.term_frequencies[index]
            length = len(self.tokens[index])
            score = 0.0
            for term in terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                df = eligible_frequency.get(term, 0)
                inverse_frequency = max(0.0, math.log(1 + (count - df + 0.5) / (df + 0.5)))
                denominator = tf + self.k1 * (1 - self.b + self.b * length / max(1, average_length))
                score += inverse_frequency * tf * (self.k1 + 1) / denominator
            scores[index] = score
        return scores


def parse_structured_text(text: str, title: str = "") -> list[tuple[tuple[str, ...], str]]:
    """Extract heading-aware blocks; contiguous Markdown table rows stay atomic."""
    headings: list[tuple[int, str]] = []
    blocks: list[tuple[tuple[str, ...], str]] = []
    paragraph: list[str] = []
    table: list[str] = []

    def current_path() -> tuple[str, ...]:
        return tuple(name for _, name in headings) or ((title,) if title else ())

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append((current_path(), " ".join(line.strip() for line in paragraph).strip()))
            paragraph.clear()

    def flush_table() -> None:
        if table:
            blocks.append((current_path(), "\n".join(table).strip()))
            table.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            flush_paragraph()
            flush_table()
            level = len(match.group(1))
            heading = match.group(2).strip()
            headings[:] = [(depth, name) for depth, name in headings if depth < level]
            headings.append((level, heading))
        elif line.startswith("|") and line.endswith("|"):
            flush_paragraph()
            table.append(line)
        elif not line:
            flush_paragraph()
            flush_table()
        else:
            flush_table()
            paragraph.append(line)
    flush_paragraph()
    flush_table()
    return blocks or [(current_path(), text.strip())]


def chunk_document(document: Document, max_chars: int = 1200) -> list[Chunk]:
    if max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    blocks = parse_structured_text(document.text, document.title)
    groups: list[tuple[tuple[str, ...], str]] = []
    current_path: tuple[str, ...] | None = None
    current_blocks: list[str] = []
    current_size = 0
    for path, block in blocks:
        if current_blocks and (path != current_path or current_size + len(block) + 1 > max_chars):
            groups.append((current_path or (), "\n\n".join(current_blocks)))
            current_blocks, current_size = [], 0
        current_path = path
        current_blocks.append(block)
        current_size += len(block) + 1
    if current_blocks:
        groups.append((current_path or (), "\n\n".join(current_blocks)))
    return [
        Chunk(
            chunk_id=f"{document.doc_id}:{index}",
            doc_id=document.doc_id,
            title=document.title,
            department=document.department,
            access_roles=document.access_roles,
            heading_path=path,
            text=text,
            source_path=document.path,
        )
        for index, (path, text) in enumerate(groups, start=1)
        if text.strip()
    ]


def _read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt to read PDF documents.") from exc
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if suffix == ".docx":
        try:
            from docx import Document as DocxDocument
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt to read DOCX documents.") from exc
        document = DocxDocument(str(path))
        parts: list[str] = []
        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, document)
                if paragraph.text.strip():
                    style = paragraph.style.name if paragraph.style else ""
                    level = int(style[-1]) if style.startswith("Heading") and style[-1:].isdigit() else 0
                    parts.append(f"{'#' * level} {paragraph.text}" if level else paragraph.text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, document)
                rows = ["| " + " | ".join(cell.text.strip() for cell in row.cells) + " |" for row in table.rows]
                if rows:
                    parts.extend(rows)
                    parts.append("")
        return "\n".join(parts)
    return path.read_text(encoding="utf-8")


def load_documents(docs_dir: Path, manifest_path: Path) -> list[Document]:
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents: list[Document] = []
    for path in sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES):
        relative = path.relative_to(docs_dir).as_posix()
        metadata = manifest.get(relative, {})
        doc_id = str(metadata.get("doc_id") or path.stem)
        roles = metadata.get("access_roles") or [DEFAULT_RESTRICTED_ROLE]
        if not isinstance(roles, list) or not roles or not all(isinstance(role, str) for role in roles):
            raise ValueError(f"{relative}: access_roles must be a non-empty list of role names")
        documents.append(
            Document(
                doc_id=doc_id,
                title=str(metadata.get("title") or path.stem.replace("_", " ").title()),
                department=str(metadata.get("department") or "unclassified"),
                access_roles=tuple(sorted(set(roles))),
                path=relative,
                text=_read_document(path),
            )
        )
    return documents


class RAGPipeline:
    def __init__(
        self,
        docs_dir: str | Path = "data/documents",
        manifest_path: str | Path = "data/manifest.json",
        vector_path: str | Path = ".rag/chroma",
        collection_name: str = "company_documents",
        embedder: Embedder | None = None,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.manifest_path = Path(manifest_path)
        self.vector_path = str(vector_path)
        self.collection_name = collection_name
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.chunk_by_id: dict[str, Chunk] = {}
        self.bm25: BM25Index | None = None
        self.client: Any = None
        self.collection: Any = None

    def _initialize_vector_store(self, reset: bool = False) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt to use the Chroma vector store.") from exc
        self.client = chromadb.PersistentClient(path=self.vector_path)
        if reset:
            existing = {
                item.name if hasattr(item, "name") else str(item)
                for item in self.client.list_collections()
            }
            if self.collection_name in existing:
                self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest(self, max_chars: int = 1200) -> int:
        documents = load_documents(self.docs_dir, self.manifest_path)
        self.chunks = [chunk for document in documents for chunk in chunk_document(document, max_chars)]
        if not self.chunks:
            raise ValueError(f"No supported documents found in {self.docs_dir}")
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        if self.embedder is None:
            self.embedder = HuggingFaceEmbedder()
        self._initialize_vector_store(reset=True)
        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for chunk in self.chunks:
            for role in chunk.access_roles:
                ids.append(f"{chunk.chunk_id}@@{role}")
                texts.append(f"{' > '.join(chunk.heading_path)}\n{chunk.text}")
                metadatas.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "title": chunk.title,
                        "department": chunk.department,
                        "source_path": chunk.source_path,
                        "heading_path": " > ".join(chunk.heading_path),
                        "access_role": role,
                    }
                )
        embeddings = self.embedder.encode(texts)
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
        )
        return len(self.chunks)

    def _load_existing(self) -> None:
        if self.bm25 is None:
            documents = load_documents(self.docs_dir, self.manifest_path)
            self.chunks = [chunk for document in documents for chunk in chunk_document(document)]
            self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
            self.bm25 = BM25Index(self.chunks)
        if self.collection is None:
            self._initialize_vector_store()
        if self.embedder is None:
            self.embedder = HuggingFaceEmbedder()

    def search(self, question: str, user_role: str, top_k: int = 5) -> list[SearchResult]:
        if not question.strip():
            raise ValueError("question must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self._load_existing()
        assert self.bm25 is not None and self.collection is not None and self.embedder is not None

        # Restrict both rankers before scoring, and Chroma's role-specific rows before vector search.
        eligible = [i for i, chunk in enumerate(self.chunks) if user_role in chunk.access_roles]
        if not eligible:
            return []
        keyword_scores = self.bm25.score(question, eligible)
        keyword_ranked = sorted(eligible, key=lambda i: keyword_scores[i], reverse=True)
        query_embedding = self.embedder.encode([question])
        candidate_count = min(len(eligible), max(50, top_k * 10))
        semantic = self.collection.query(
            query_embeddings=query_embedding.tolist() if hasattr(query_embedding, "tolist") else query_embedding,
            n_results=candidate_count,
            where={"access_role": user_role},
            include=["metadatas", "distances"],
        )
        distances = semantic.get("distances", [[]])[0]
        ids = semantic.get("ids", [[]])[0]
        semantic_ranked: list[tuple[int, float]] = []
        eligible_by_id = {self.chunks[i].chunk_id: i for i in eligible}
        for row_id, distance in zip(ids, distances):
            chunk_id = str(row_id).rsplit("@@", 1)[0]
            index = eligible_by_id.get(chunk_id)
            if index is not None:
                semantic_ranked.append((index, max(0.0, 1.0 - float(distance) / 2.0)))
        semantic_rank = {index: rank for rank, (index, _) in enumerate(semantic_ranked, start=1)}
        semantic_scores = {index: score for index, score in semantic_ranked}
        keyword_rank = {index: rank for rank, index in enumerate(keyword_ranked, start=1)}
        candidates = set(semantic_rank) | set(keyword_rank)
        fused: list[SearchResult] = []
        for index in candidates:
            rrf = (1 / (60 + semantic_rank[index]) if index in semantic_rank else 0) + (
                1 / (60 + keyword_rank[index]) if index in keyword_rank else 0
            )
            fused.append(
                SearchResult(
                    chunk=self.chunks[index],
                    semantic_score=semantic_scores.get(index, 0.0),
                    keyword_score=keyword_scores.get(index, 0.0),
                    rrf_score=rrf,
                )
            )
        return sorted(fused, key=lambda result: result.rrf_score, reverse=True)[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default="data/documents")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--vector-path", default=".rag/chroma")
    parser.add_argument("--max-chars", type=int, default=1200)
    args = parser.parse_args()
    pipeline = RAGPipeline(args.docs, args.manifest, args.vector_path)
    count = pipeline.ingest(max_chars=args.max_chars)
    print(json.dumps({"indexed_chunks": count, "vector_path": args.vector_path}, indent=2))


if __name__ == "__main__":
    main()
