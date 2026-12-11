# Retrieval-Augmented Generation (RAG) Overview

Retrieval-Augmented Generation (RAG) combines information retrieval with text generation so answers stay grounded in your own documents rather than relying solely on a model's pre-trained memory.

## Core Stages of a RAG Pipeline
1. **Document Ingestion**: Load raw documents such as PDF, Markdown, or plain text files and extract clean text.
2. **Text Chunking**: Split long documents into smaller overlapping chunks (for example, 400 to 600 characters with 80 characters of overlap) so relevant sections can be retrieved accurately without losing context across boundaries.
3. **Indexing & Vector Representation**: Convert each chunk into a numerical representation. Lightweight prototypes can use TF-IDF vectors with cosine similarity, while larger semantic systems use dense neural embeddings stored in FAISS, Chroma, or Pinecone.
4. **Retrieval**: Convert the user's question into the same vector space and fetch the Top-K most similar chunks.
5. **Generation**: Pass the retrieved chunks as context to a language model (or return extractive snippets) so the response is factual, verifiable, and cites source documents.

## Why RAG Matters
- Reduces hallucinations by grounding responses in verifiable sources.
- Updates knowledge instantly when new documents are uploaded without retraining any model.
- Keeps private or domain-specific knowledge separate from model weights.
