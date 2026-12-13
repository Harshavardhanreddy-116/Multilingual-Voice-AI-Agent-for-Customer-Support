"""Retrieval-Augmented Generation: FAQ knowledge base in ChromaDB.

Indexing (once):  FAQ markdown -> one chunk per "## [id] question" section
                  -> multilingual embeddings -> ChromaDB (cosine distance)
Query (per turn): question -> embedding -> top-k most similar FAQ chunks

The embedding model (multilingual-e5-small) maps Telugu, Hindi and English
text into the same vector space, so a Telugu question finds the English FAQ
answer without a separate translation step. E5 models expect the prefixes
"query: " and "passage: ".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SECTION = re.compile(r"^## \[(?P<id>[a-z0-9-]+)\]\s*(?P<question>.+)$", re.MULTILINE)
COLLECTION = "shopease_faq"


@dataclass
class FAQChunk:
    id: str
    question: str
    answer: str

    @property
    def text(self) -> str:
        return f"{self.question}\n{self.answer}"


def load_faq_chunks(faq_dir: Path) -> list[FAQChunk]:
    """Split every markdown file into one chunk per FAQ entry."""
    chunks: list[FAQChunk] = []
    for path in sorted(Path(faq_dir).glob("*.md")):
        content = path.read_text(encoding="utf-8")
        matches = list(SECTION.finditer(content))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            answer = content[m.end():end].strip()
            chunks.append(FAQChunk(m.group("id"), m.group("question").strip(), answer))
    if not chunks:
        raise ValueError(f"No FAQ sections found in {faq_dir}")
    return chunks


class FAQKnowledgeBase:
    def __init__(self, persist_dir: Path, embedding_model: str):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(embedding_model)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        vectors = self.encoder.encode([f"{kind}: {t}" for t in texts], normalize_embeddings=True)
        return vectors.tolist()

    def build(self, faq_dir: Path) -> int:
        """(Re)index all FAQ chunks. Returns the number of chunks stored."""
        chunks = load_faq_chunks(faq_dir)
        existing = self.collection.get()["ids"]
        if existing:
            self.collection.delete(ids=existing)
        self.collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self._embed([c.text for c in chunks], "passage"),
            metadatas=[{"question": c.question} for c in chunks],
        )
        return len(chunks)

    def is_empty(self) -> bool:
        return self.collection.count() == 0

    def search(self, query: str, k: int = 3) -> list[dict]:
        result = self.collection.query(query_embeddings=self._embed([query], "query"), n_results=k)
        return [
            {"id": i, "question": meta["question"], "text": doc, "score": round(1 - dist, 3)}
            for i, doc, meta, dist in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]
