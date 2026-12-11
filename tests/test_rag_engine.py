"""Unit tests for the lightweight RAG engine."""

import sys
import unittest
from pathlib import Path

from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_engine import (
    SimpleVectorStore,
    build_extractive_answer,
    chunk_text,
    extract_text_from_bytes,
    generate_llm_answer,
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

    def test_extractive_answer_returns_single_cohesive_paragraph(self) -> None:
        doc = (
            "RAG (Retrieval-Augmented Generation) is a technique that lets a Large Language Model\n"
            "(LLM) look up relevant information from an external knowledge source before it answers.\n"
            "Instead of relying only on what it memorised during training, the model answers using\n"
            "fresh, specific facts handed to it at question time.\n\n"
            "Chunking splits documents into smaller pieces for indexing."
        )
        chunks = chunk_text(doc, source="user_notes.pdf", chunk_size=600, overlap=80)
        store = SimpleVectorStore()
        store.build_index(chunks)
        results = store.search("What is RAG?", top_k=3)
        answer = build_extractive_answer("What is RAG?", results)
        self.assertIn("RAG (Retrieval-Augmented Generation) is a technique", answer)
        self.assertIn("fresh, specific facts handed to it at question time.", answer)
        self.assertIn("user_notes.pdf", answer)
        self.assertNotIn("Chunking splits", answer)

    def test_definition_query_prefers_definition_over_why_heading(self) -> None:
        # Test both separated paragraphs and single-newline PDF extraction
        for sep in ("\n\n", "\n"):
            doc = (
                "Why RAG? Benefits over a Traditional LLM A plain LLM is powerful but has four built-in "
                "limitations. RAG addresses each one without retraining the model."
                f"{sep}"
                "RAG (Retrieval-Augmented Generation) is a technique that lets a Large Language Model "
                "(LLM) look up relevant information from an external knowledge source before it answers. "
                "Instead of relying only on what it memorised during training, the model answers using "
                "fresh, specific facts handed to it at question time."
            )
            chunks = chunk_text(doc, source="rag_guide.pdf", chunk_size=600, overlap=80)
            store = SimpleVectorStore()
            store.build_index(chunks)
            results = store.search("What is RAG?", top_k=3)
            answer = build_extractive_answer("What is RAG?", results)
            self.assertIn("RAG (Retrieval-Augmented Generation) is a technique", answer)
            self.assertIn("fresh, specific facts handed to it at question time.", answer)
            self.assertNotIn("Why RAG?", answer)

    def test_definition_query_prefers_prose_over_unpunctuated_table(self) -> None:
        table_chunk = (
            "Architecture Core idea Fixes Trade-off Advanced RAG Adds pre-retrieval steps "
            "Poor recall More latency Hybrid RAG Combines keyword and vector search Exact terms "
            "Needs two indexes Modular RAG Swappable modules Different paths More complexity "
            "Agentic RAG AI agent decides when to retrieve Multi-step tasks More cost"
        )
        prose_chunk = (
            "RAG (Retrieval-Augmented Generation) is a technique that lets a Large Language Model "
            "(LLM) look up relevant information from an external knowledge source before it answers."
        )
        chunks = chunk_text(f"{table_chunk}\n\n{prose_chunk}", source="rag.pdf", chunk_size=800)
        store = SimpleVectorStore()
        store.build_index(chunks)
        results = store.search("What is RAG?", top_k=3)
        answer = build_extractive_answer("What is RAG?", results)
        self.assertIn("RAG (Retrieval-Augmented Generation) is a technique", answer)
        self.assertNotIn("Architecture Core idea", answer)

    @patch("requests.post")
    def test_groq_provider_calls_groq_endpoint(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Groq synthesized answer."}}]
        }
        mock_post.return_value = mock_resp

        chunks = chunk_text("RAG stands for Retrieval-Augmented Generation.", source="rag.md")
        store = SimpleVectorStore()
        store.build_index(chunks)
        retrieved = store.search("RAG", top_k=1)

        answer = generate_llm_answer(
            query="What is RAG?",
            retrieved=retrieved,
            provider="Groq",
            api_key="gsk_test_key",
        )
        self.assertEqual(answer, "Groq synthesized answer.")
        self.assertEqual(
            mock_post.call_args[0][0],
            "https://api.groq.com/openai/v1/chat/completions",
        )

    def test_extract_text_from_plain_bytes(self) -> None:
        content = extract_text_from_bytes("hello.md", b"# Title\nHello RAG")
        self.assertEqual(content, "# Title\nHello RAG")

    @patch("requests.post")
    def test_gemini_express_key_routes_to_aiplatform_with_header(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "RAG grounds answers."}]}}]
        }
        mock_post.return_value = mock_resp

        chunks = chunk_text("RAG stands for Retrieval-Augmented Generation.", source="rag.md")
        store = SimpleVectorStore()
        store.build_index(chunks)
        retrieved = store.search("RAG", top_k=1)

        answer = generate_llm_answer(
            query="What is RAG?",
            retrieved=retrieved,
            provider="Google Gemini",
            api_key="AQ.test-express-key",
            model="gemini-2.5-flash",
        )
        self.assertEqual(answer, "RAG grounds answers.")
        called_url = mock_post.call_args[0][0]
        called_headers = mock_post.call_args[1]["headers"]
        self.assertEqual(
            called_url,
            "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent",
        )
        self.assertEqual(called_headers["x-goog-api-key"], "AQ.test-express-key")
        self.assertNotIn("?key=", called_url)

    @patch("requests.post")
    def test_gemini_standard_key_routes_to_generativelanguage_with_header(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Standard key response."}]}}]
        }
        mock_post.return_value = mock_resp

        chunks = chunk_text("RAG stands for Retrieval-Augmented Generation.", source="rag.md")
        store = SimpleVectorStore()
        store.build_index(chunks)
        retrieved = store.search("RAG", top_k=1)

        answer = generate_llm_answer(
            query="What is RAG?",
            retrieved=retrieved,
            provider="Google Gemini",
            api_key="AIzaTestStandardKey",
            model="gemini-2.5-flash",
        )
        self.assertEqual(answer, "Standard key response.")
        called_url = mock_post.call_args[0][0]
        called_headers = mock_post.call_args[1]["headers"]
        self.assertEqual(
            called_url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        )
        self.assertEqual(called_headers["x-goog-api-key"], "AIzaTestStandardKey")
        self.assertNotIn("?key=", called_url)


if __name__ == "__main__":
    unittest.main()
