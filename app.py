"""
AI Document Intelligence — Streamlit app.

A retrieval-augmented (RAG) assistant that answers natural-language questions
over business documents. Retrieval runs offline (TF-IDF); answers are produced in
demo mode (extractive, no API key) or live mode (OpenAI, grounded in retrieved
passages). Built on synthetic documents.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.assistant import answer_question, get_suggested_questions  # noqa: E402
from src.document_loader import chunk_text, load_and_chunk  # noqa: E402
from src.retriever import build_index  # noqa: E402

DOCS_DIR = os.path.join(PROJECT_ROOT, "documents")

DISCLAIMER = (
    "This demo uses only synthetic documents and is built for portfolio and "
    "demonstration purposes. It contains no real company, customer, contract, "
    "or personal data."
)


@st.cache_data
def load_bundled_chunks() -> List[Dict[str, Any]]:
    """Load and chunk the bundled sample documents (cached)."""
    return load_and_chunk(DOCS_DIR)


def build_corpus(uploaded_files) -> List[Dict[str, Any]]:
    """Combine bundled chunks with any uploaded .txt/.md files (in-memory)."""
    chunks = list(load_bundled_chunks())
    for up in uploaded_files or []:
        try:
            text = up.read().decode("utf-8", errors="ignore")
        except Exception:
            continue
        chunks.extend(chunk_text(text, up.name))
    return chunks


def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render retrieved passages as expandable, cited sources."""
    if not sources:
        return
    st.markdown("**Sources**")
    for i, s in enumerate(sources, start=1):
        with st.expander(f"[{i}] {s['source']}  ·  relevance {s['score']}"):
            st.write(s["text"])


def main() -> None:
    st.set_page_config(
        page_title="AI Document Intelligence", page_icon="📄", layout="wide"
    )

    st.title("📄 AI Document Intelligence")
    st.subheader("Ask questions across your business documents (RAG)")
    st.caption(
        "Retrieval runs offline; answers in demo mode need no API key. "
        "Built with synthetic documents for portfolio demonstration."
    )

    # --- Documents / corpus ---
    with st.sidebar:
        st.markdown("### Documents")
        st.caption("Bundled synthetic samples are always loaded. You can add your own.")
        uploaded = st.file_uploader(
            "Add .txt / .md files (optional)",
            type=["txt", "md"],
            accept_multiple_files=True,
        )

    chunks = build_corpus(uploaded)
    index = build_index(chunks)
    sources_loaded = sorted({c["source"] for c in chunks})
    st.info(
        f"Indexed **{len(chunks)} chunks** from **{len(sources_loaded)} documents**: "
        + ", ".join(f"`{s}`" for s in sources_loaded)
    )

    st.divider()

    # --- Ask ---
    st.markdown("### Ask a question")
    use_demo_mode = st.checkbox("Use demo mode", value=True)
    if not use_demo_mode:
        st.caption(
            "Live mode requires `OPENAI_API_KEY` and `OPENAI_MODEL` in your `.env`. "
            "Only the retrieved passages are sent to the model. Falls back to demo "
            "mode if unavailable."
        )

    # Selecting a suggestion fills the question box (on_change runs before the
    # text_input is recreated, so writing its session_state key is allowed).
    def _apply_suggestion() -> None:
        selected = st.session_state.get("doc_suggestion", "—")
        if selected and selected != "—":
            st.session_state["doc_question"] = selected

    st.selectbox(
        "Suggested questions (optional)",
        ["—"] + get_suggested_questions(),
        index=0,
        key="doc_suggestion",
        on_change=_apply_suggestion,
    )
    question = st.text_input("Your question", key="doc_question")

    if st.button("Ask"):
        with st.spinner("Searching documents..."):
            result = answer_question(question, index, force_demo=use_demo_mode)
        mode = result.get("mode", "demo")
        if mode == "live":
            st.success("Answered with live AI (grounded in retrieved passages).")
        elif mode == "fallback":
            st.warning("Live AI unavailable — showing retrieval-only answer.")
        else:
            st.info("Answered in demo mode (retrieval only, no AI model).")

        if result.get("question"):
            st.markdown(f"**Question:** {result['question']}")
        st.markdown(result.get("answer", ""))
        render_sources(result.get("sources", []))
        st.caption(result.get("confidence_note", ""))

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
