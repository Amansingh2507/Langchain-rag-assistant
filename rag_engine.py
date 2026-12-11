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
    chunk_size: int = 500,
    overlap: int = 80,
) -> List[DocumentChunk]:
    """Split text into overlapping character chunks aligned to word boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: List[DocumentChunk] = []
    start = 0
    chunk_idx = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on a space near the end of the window
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append(
                DocumentChunk(source=source, chunk_id=chunk_idx, text=snippet)
            )
            chunk_idx += 1

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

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
        )
        try:
            self.matrix = self.vectorizer.fit_transform(texts)
        except ValueError:
            # Fallback if documents only contain stop words
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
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


def _extract_top_sentences(
    query: str,
    retrieved: List[RetrievedChunk],
    max_sentences: int = 3,
) -> List[tuple[str, str]]:
    """Select the highest-scoring unique sentences across retrieved chunks."""
    candidates: List[tuple[str, str]] = []
    seen: set[str] = set()
    for item in retrieved:
        for raw_sent in re.split(r"(?<=[.!?])\s+", item.chunk.text.strip()):
            sent = raw_sent.strip()
            if len(sent) < 20:
                continue
            key = sent.lower()
            if key not in seen:
                seen.add(key)
                candidates.append((sent, item.chunk.source))

    if not candidates:
        return [(retrieved[0].chunk.text.strip(), retrieved[0].chunk.source)]

    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform([c[0] for c in candidates] + [query])
        scores = cosine_similarity(matrix[-1:], matrix[:-1]).flatten()
        ranked_indices = np.argsort(scores)[::-1]
        selected = [
            candidates[i] for i in ranked_indices[:max_sentences] if scores[i] > 0.0
        ]
        if selected:
            return selected
    except ValueError:
        pass

    return candidates[:max_sentences]


def build_extractive_answer(query: str, retrieved: List[RetrievedChunk]) -> str:
    """Create a grounded answer directly from retrieved chunks (no LLM API needed)."""
    if not retrieved:
        return (
            "I couldn't find matching information in the indexed documents for that question. "
            "Try rephrasing your question or uploading a document covering that topic."
        )

    top_sentences = _extract_top_sentences(query, retrieved, max_sentences=3)
    answer_bullets = [
        f"- {sentence} *(`{source}`)*" for sentence, source in top_sentences
    ]
    sources_list = ", ".join(
        dict.fromkeys(f"`{item.chunk.source}`" for item in retrieved)
    )
    return (
        f"Based on your documents ({sources_list}):\n\n"
        + "\n".join(answer_bullets)
    )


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
