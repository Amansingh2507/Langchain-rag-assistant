"""Streamlit UI for a simple, deployment-ready RAG application."""

from pathlib import Path
from typing import List, Tuple

import streamlit as st

from rag_engine import (
    DocumentChunk,
    SimpleVectorStore,
    build_extractive_answer,
    chunk_text,
    extract_text_from_bytes,
    generate_llm_answer,
)

SAMPLE_DIR = Path(__file__).parent / "sample_docs"

st.set_page_config(
    page_title="Simple RAG Assistant",
    page_icon="📚",
    layout="wide",
)


def load_sample_documents() -> List[Tuple[str, str]]:
    """Load built-in markdown documents from sample_docs/."""
    docs: List[Tuple[str, str]] = []
    if SAMPLE_DIR.exists():
        for file_path in sorted(SAMPLE_DIR.glob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".md", ".txt"}:
                docs.append((file_path.name, file_path.read_text(encoding="utf-8")))
    return docs


def get_secret(key_name: str) -> str:
    """Safely read an optional secret from Streamlit secrets."""
    try:
        return str(st.secrets.get(key_name, "")).strip()
    except Exception:
        return ""


def build_knowledge_base(
    uploaded_files,
    use_sample_docs: bool,
    custom_text: str,
    chunk_size: int,
    overlap: int,
) -> Tuple[SimpleVectorStore, List[str]]:
    """Extract, chunk, and index all selected sources."""
    raw_docs: List[Tuple[str, str]] = []

    if use_sample_docs:
        raw_docs.extend(load_sample_documents())

    if uploaded_files:
        for file in uploaded_files:
            text = extract_text_from_bytes(file.name, file.getvalue())
            if text:
                raw_docs.append((file.name, text))

    if custom_text.strip():
        raw_docs.append(("pasted_notes.txt", custom_text.strip()))

    all_chunks: List[DocumentChunk] = []
    doc_names: List[str] = []
    for name, text in raw_docs:
        doc_names.append(name)
        all_chunks.extend(
            chunk_text(text, source=name, chunk_size=chunk_size, overlap=overlap)
        )

    store = SimpleVectorStore()
    store.build_index(all_chunks)
    return store, doc_names


def main() -> None:
    st.title("📚 Simple RAG Assistant")
    st.caption(
        "Upload documents (TXT, MD, PDF) or use the built-in sample knowledge base, "
        "retrieve relevant chunks with TF-IDF cosine similarity, and ask questions."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("1. Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        custom_text = st.text_area(
            "Or paste custom notes",
            height=110,
            placeholder="Paste any notes or documentation here...",
        )
        has_user_docs = bool(uploaded_files) or bool(custom_text.strip())
        if has_user_docs:
            use_sample_docs = st.checkbox(
                "Also include built-in sample docs",
                value=False,
                help="Unchecked by default so answers come only from your uploaded or pasted documents.",
            )
        else:
            use_sample_docs = st.checkbox(
                "Use built-in demo sample docs",
                value=True,
            )

        st.divider()
        st.header("2. Retrieval Settings")
        chunk_size = st.slider("Chunk size (chars)", 200, 1500, 800, step=50)
        overlap = st.slider("Chunk overlap (chars)", 0, 250, 80, step=20)
        overlap = min(overlap, max(0, chunk_size - 50))
        top_k = st.slider("Top-K retrieved chunks", 1, 8, 3)

        st.divider()
        st.header("3. Answer Mode")
        answer_mode = st.selectbox(
            "Generation backend",
            [
                "Local Extractive (No API Key)",
                "Google Gemini",
                "Groq",
                "OpenAI",
            ],
        )

        api_key = ""
        model_name = ""
        if answer_mode == "Google Gemini":
            api_key = st.text_input(
                "Gemini API Key",
                value=get_secret("GEMINI_API_KEY"),
                type="password",
                help="Reads GEMINI_API_KEY from Streamlit Secrets if configured.",
            )
            model_name = st.text_input("Gemini model", value="gemini-2.5-flash")
        elif answer_mode == "Groq":
            api_key = st.text_input(
                "Groq API Key",
                value=get_secret("GROQ_API_KEY"),
                type="password",
                help="Free tier key from console.groq.com (or GROQ_API_KEY in Secrets).",
            )
            model_name = st.text_input("Groq model", value="llama-3.3-70b-versatile")
        elif answer_mode == "OpenAI":
            api_key = st.text_input(
                "OpenAI API Key",
                value=get_secret("OPENAI_API_KEY"),
                type="password",
                help="Reads OPENAI_API_KEY from Streamlit Secrets if configured.",
            )
            model_name = st.text_input("OpenAI model", value="gpt-4o-mini")

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    try:
        store, doc_names = build_knowledge_base(
            uploaded_files=uploaded_files,
            use_sample_docs=use_sample_docs,
            custom_text=custom_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except Exception as exc:
        st.error(f"Error loading documents: {exc}")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Documents Indexed", len(doc_names))
    col2.metric("Total Chunks", len(store.chunks))
    col3.metric("Retrieval Mode", "TF-IDF Cosine")

    if not store.chunks:
        st.info("Select sample docs, upload a file, or paste text in the sidebar to begin.")
        return

    with st.expander("Indexed Sources", expanded=False):
        st.write(", ".join(f"`{name}`" for name in doc_names))

    # Render previous chat messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Context Sources"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['source']}** (chunk #{src['chunk_id']}, "
                            f"score: `{src['score']:.3f}`)"
                        )
                        st.caption(src["text"])

    prompt = st.chat_input("Ask a question about your documents...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        retrieved = store.search(prompt, top_k=top_k)

        with st.chat_message("assistant"):
            if answer_mode == "Local Extractive (No API Key)":
                answer = build_extractive_answer(prompt, retrieved)
            elif not api_key:
                st.warning(
                    f"No API key provided for {answer_mode}. "
                    "Showing local extractive answer instead."
                )
                answer = build_extractive_answer(prompt, retrieved)
            else:
                try:
                    with st.spinner(f"Generating answer with {answer_mode}..."):
                        answer = generate_llm_answer(
                            query=prompt,
                            retrieved=retrieved,
                            provider=answer_mode,
                            api_key=api_key,
                            model=model_name or None,
                        )
                except Exception as exc:
                    st.error(f"LLM request failed ({exc}). Falling back to local snippets.")
                    answer = build_extractive_answer(prompt, retrieved)

            st.markdown(answer)
            serialized_sources = [
                {
                    "source": r.chunk.source,
                    "chunk_id": r.chunk.chunk_id,
                    "score": r.score,
                    "text": r.chunk.text,
                }
                for r in retrieved
            ]
            if serialized_sources:
                with st.expander("Retrieved Context Sources"):
                    for src in serialized_sources:
                        st.markdown(
                            f"**{src['source']}** (chunk #{src['chunk_id']}, "
                            f"score: `{src['score']:.3f}`)"
                        )
                        st.caption(src["text"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": serialized_sources,
            }
        )


if __name__ == "__main__":
    main()
