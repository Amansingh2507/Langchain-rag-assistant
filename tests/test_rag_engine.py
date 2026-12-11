"""Unit tests for the lightweight RAG engine."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_engine import (
    SimpleVectorStore,
    build_extractive_answer,
    chunk_text,
    extract_text_from_bytes,
)


class TestRagEngine(unittest.TestCase):
    def test_chunk_text_with_overlap(self) -> None:
        text = " ".join(f"word{i}" for i in range(120))
        chunks = chunk_text(text, source="notes.txt", chunk_size=120, overlap=20)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0].source, "notes.txt")
        self.assertEqual(chunks[0].chunk_id, 0)

    def test_vector_store_retrieves_relevant_chunk(self) -> None:
        rag_chunks = chunk_text(
            "Retrieval-Augmented Generation combines vector search with language models.",
            source="rag.md",
        )
        deploy_chunks = chunk_text(
            "Push your code to GitHub and connect share.streamlit.io to deploy Streamlit.",
            source="deploy.md",
        )
        store = SimpleVectorStore()
        total = store.build_index(rag_chunks + deploy_chunks)
        self.assertEqual(total, 2)

        results = store.search("How do I deploy Streamlit using GitHub?", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "deploy.md")
        self.assertGreater(results[0].score, 0.0)

    def test_extractive_answer_formats_sources(self) -> None:
        chunks = chunk_text(
            "Streamlit Cloud reads requirements.txt to install packages.",
            source="guide.md",
        )
        store = SimpleVectorStore()
        store.build_index(chunks)
        results = store.search("requirements.txt", top_k=1)
        answer = build_extractive_answer("requirements.txt", results)
        self.assertIn("guide.md", answer)
        self.assertIn("requirements.txt", answer)

    def test_extract_text_from_plain_bytes(self) -> None:
        content = extract_text_from_bytes("hello.md", b"# Title\nHello RAG")
        self.assertEqual(content, "# Title\nHello RAG")


if __name__ == "__main__":
    unittest.main()
