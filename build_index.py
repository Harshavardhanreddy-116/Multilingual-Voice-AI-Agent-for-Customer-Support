"""Build (or rebuild) the FAQ vector index in ChromaDB.

Run after editing anything in data/faqs/:  python scripts/build_index.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.rag import FAQKnowledgeBase  # noqa: E402


def main() -> None:
    settings = Settings()
    kb = FAQKnowledgeBase(settings.chroma_dir, settings.embedding_model)
    count = kb.build(settings.faq_dir)
    print(f"Indexed {count} FAQ entries into {settings.chroma_dir}")
    for hit in kb.search("When will I get my refund?", k=3):
        print(f"  {hit['score']:.3f}  {hit['id']}")


if __name__ == "__main__":
    main()
