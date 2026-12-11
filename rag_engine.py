"""Lightweight, modular RAG (Retrieval-Augmented Generation) engine.

Designed to work out-of-the-box on Streamlit Community Cloud using TF-IDF
cosine-similarity retrieval, with optional OpenAI or Google Gemini generation
when an API key is provided.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocumentChunk:
    """Represents a single text chunk extracted from a source document."""

    source: str
    chunk_id: int
    text: str


@dataclass
class RetrievedChunk:
    """Represents a retrieved chunk along with its similarity score."""

    chunk: DocumentChunk
    score: float


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from .txt, .md, or .pdf bytes."""
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF support requires 'pypdf'. Install it with: pip install pypdf"
            ) from exc

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    # Fallback to UTF-8 text decoding for .txt, .md, .csv, etc.
    return raw_bytes.decode("utf-8", errors="ignore").strip()


def chunk_text(
    text: str,
    source: str = "document",
    chunk_size: int = 600,
    overlap: int = 80,
) -> List[DocumentChunk]:
    """Split text into overlapping chunks, preserving paragraph boundaries when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    raw_paragraphs = re.split(r"\r?\n\s*\r?\n", text.strip())
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in raw_paragraphs]
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        return []

    chunks: List[DocumentChunk] = []
    chunk_idx = 0
    current = ""

    def _emit_long_text(block: str) -> None:
        nonlocal chunk_idx
        start = 0
        block_len = len(block)
        while start < block_len:
            end = min(start + chunk_size, block_len)
            if end < block_len:
                last_space = block.rfind(" ", start, end)
                if last_space > start + chunk_size // 2:
                    end = last_space
            snippet = block[start:end].strip()
            if snippet:
                chunks.append(
                    DocumentChunk(source=source, chunk_id=chunk_idx, text=snippet)
                )
                chunk_idx += 1
            if end >= block_len:
                break
            start = max(end - overlap, start + 1)

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(
                    DocumentChunk(source=source, chunk_id=chunk_idx, text=current)
                )
                chunk_idx += 1
                current = ""
            _emit_long_text(para)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(
                DocumentChunk(source=source, chunk_id=chunk_idx, text=current)
            )
            chunk_idx += 1
            current = para

    if current:
        chunks.append(
            DocumentChunk(source=source, chunk_id=chunk_idx, text=current)
        )

    return chunks


class SimpleVectorStore:
    """In-memory TF-IDF vector index for fast, zero-API-key retrieval."""

    def __init__(self) -> None:
        self.chunks: List[DocumentChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None

    def build_index(self, chunks: Iterable[DocumentChunk]) -> int:
        """Index all provided chunks and return the total chunk count."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            return 0

        texts = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        try:
            self.matrix = self.vectorizer.fit_transform(texts)
        except ValueError:
            # Fallback if documents only contain stop words
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform(texts)

        return len(self.chunks)

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """Return the top_k most relevant chunks for the given query."""
        if not query.strip() or not self.chunks or self.vectorizer is None or self.matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        if scores.size == 0:
            return []

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[RetrievedChunk] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0.0:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=score))
        return results


def _score_best_index(texts: List[str], query: str) -> int:
    """Return index of the text most similar to query via TF-IDF cosine similarity."""
    if len(texts) <= 1:
        return 0
    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(texts + [query])
        scores = cosine_similarity(matrix[-1:], matrix[:-1]).flatten()
        if np.max(scores) > 0.0:
            return int(np.argmax(scores))
    except ValueError:
        pass
    return 0


def _extract_best_passage(
    query: str,
    chunk_text_value: str,
    max_sentences: int = 3,
) -> str:
    """Return a single contiguous passage from the best-matching paragraph."""
    paragraphs = [
        p.strip()
        for p in re.split(r"\r?\n\s*\r?\n", chunk_text_value.strip())
        if p.strip()
    ]
    target_block = (
        paragraphs[_score_best_index(paragraphs, query)]
        if paragraphs
        else chunk_text_value.strip()
    )

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", target_block)
        if s.strip()
    ]
    if len(sentences) <= max_sentences:
        return " ".join(sentences) if sentences else target_block

    best_idx = _score_best_index(sentences, query)
    end_idx = min(best_idx + max_sentences, len(sentences))
    start_idx = max(0, end_idx - max_sentences)
    return " ".join(sentences[start_idx:end_idx])


def build_extractive_answer(query: str, retrieved: List[RetrievedChunk]) -> str:
    """Create a single grounded answer from the top retrieved passage (no LLM API needed)."""
    if not retrieved:
        return (
            "I couldn't find matching information in the uploaded documents for that question. "
            "Try rephrasing your question or uploading a document covering that topic."
        )

    best = retrieved[0]
    passage = _extract_best_passage(query, best.chunk.text, max_sentences=3)
    return f"{passage}\n\n*Source: `{best.chunk.source}`*"


def _format_context(retrieved: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a prompt context block."""
    parts = []
    for i, item in enumerate(retrieved, start=1):
        parts.append(
            f"[Source {i}: {item.chunk.source} | chunk #{item.chunk.chunk_id}]\n{item.chunk.text}"
        )
    return "\n\n".join(parts)


def generate_llm_answer(
    query: str,
    retrieved: List[RetrievedChunk],
    provider: str,
    api_key: str,
    model: Optional[str] = None,
) -> str:
    """Generate a grounded answer using OpenAI or Gemini REST APIs."""
    import requests

    if not retrieved:
        return (
            "No relevant document chunks were retrieved for your query, so I cannot "
            "answer from the current knowledge base."
        )

    context = _format_context(retrieved)
    system_prompt = (
        "You are a helpful RAG assistant. Answer the user's question using ONLY the "
        "provided context. Cite the source names when relevant. If the answer is not "
        "in the context, clearly say so."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    if provider == "OpenAI":
        chosen_model = model or "gpt-4o-mini"
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    if provider == "Google Gemini":
        chosen_model = model or "gemini-2.5-flash"
        cleaned_key = api_key.strip()
        if cleaned_key.startswith("AQ."):
            url = (
                f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
                f"{chosen_model}:generateContent"
            )
        else:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{chosen_model}:generateContent"
            )
        resp = requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": cleaned_key,
            },
            json={
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": f"{system_prompt}\n\n{user_prompt}"}
                        ],
                    }
                ]
            },
            timeout=30,
        )
        if not resp.ok:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.reason or "Unknown error"
            raise RuntimeError(f"HTTP {resp.status_code}: {err_msg}")
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return "Gemini returned no response candidates."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts).strip()

    raise ValueError(f"Unsupported LLM provider: {provider}")
