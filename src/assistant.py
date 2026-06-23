"""
Document Q&A assistant (retrieval-augmented generation).

Given a question and a TF-IDF index of document chunks, it retrieves the most
relevant passages and produces an answer in one of two modes:

- **Demo mode**  — deterministic, offline. Returns an extractive answer built
  from the retrieved passages with source citations. No API key needed.
- **Live mode**  — sends ONLY the retrieved passages (not the whole corpus) plus
  the question to the OpenAI API for a grounded, synthesized answer. Falls back
  to demo mode on any error.

Privacy/safety: only the top retrieved snippets are sent to the API, never the
full document set. API keys are read from the environment and never printed or
returned. No external call happens at import time.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from src.retriever import search

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - optional
    pass

ANSWER_KEYS = ["mode", "question", "answer", "sources", "confidence_note"]


def get_suggested_questions() -> List[str]:
    """Suggested questions for the demo UI (match the bundled sample documents)."""
    return [
        "What is the home-office allowance for remote employees?",
        "What are the core working hours for remote work?",
        "What is the on-time delivery SLA in the vendor agreement?",
        "What are the payment terms with the vendor?",
        "How many SLA breaches were there in Q2?",
        "How much value is held in pending critical approvals?",
    ]


def _format_sources(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Shape retrieval results into a serializable sources list."""
    sources = []
    for r in results:
        chunk = r["chunk"]
        sources.append(
            {
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "score": r["score"],
                "text": str(chunk["text"]),
            }
        )
    return sources


def generate_demo_answer(
    question: str, results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Build a deterministic, extractive answer from retrieved passages."""
    if not results:
        return {
            "mode": "demo",
            "question": question,
            "answer": (
                "I couldn't find anything relevant to that question in the loaded "
                "documents. Try rephrasing, or ask about remote-work policy, the "
                "vendor agreement, or the Q2 operations report."
            ),
            "sources": [],
            "confidence_note": (
                "Demo mode: answer is built by retrieval only (no AI model). No "
                "matching passages were found."
            ),
        }

    top = results[0]["chunk"]
    lines = [
        "Based on the documents, the most relevant passage is:",
        "",
        f"> {str(top['text']).strip()}",
        "",
        f"— Source: **{top['source']}**",
    ]
    if len(results) > 1:
        others = ", ".join(f"`{r['chunk']['source']}`" for r in results[1:])
        lines.append("")
        lines.append(f"Additional related passages were found in: {others}.")

    return {
        "mode": "demo",
        "question": question,
        "answer": "\n".join(lines),
        "sources": _format_sources(results),
        "confidence_note": (
            "Demo mode: this answer is extracted directly from the retrieved "
            "passages (no AI model was called). Documents are synthetic."
        ),
    }


def _fallback_answer(
    question: str, results: List[Dict[str, Any]], reason: str
) -> Dict[str, Any]:
    summary = generate_demo_answer(question, results)
    summary["mode"] = "fallback"
    summary["confidence_note"] = (
        f"Live AI was unavailable ({reason}); showing a retrieval-only answer "
        "instead. Documents are synthetic."
    )
    return summary


def generate_live_answer(
    question: str, results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Generate a grounded answer via OpenAI using only the retrieved passages."""
    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL")
    if not api_key or not model:
        return _fallback_answer(question, results, "missing OPENAI_API_KEY or OPENAI_MODEL")
    if not results:
        return generate_demo_answer(question, results)

    try:
        from openai import OpenAI
    except Exception:
        return _fallback_answer(question, results, "openai SDK not installed")

    context = "\n\n".join(
        f"[{i+1}] (source: {r['chunk']['source']})\n{str(r['chunk']['text'])}"
        for i, r in enumerate(results)
    )
    system = (
        "You are a document assistant. Answer the user's question using ONLY the "
        "provided passages. Cite sources by their filename in parentheses. If the "
        "passages do not contain the answer, say so clearly. Be concise."
    )
    user = f"Passages:\n{context}\n\nQuestion: {question}"

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        answer_text = (response.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001 - never leak details/secrets
        return _fallback_answer(question, results, f"API call failed ({type(exc).__name__})")

    if not answer_text:
        return _fallback_answer(question, results, "empty AI response")

    return {
        "mode": "live",
        "question": question,
        "answer": answer_text,
        "sources": _format_sources(results),
        "confidence_note": (
            "Live AI answer grounded in the retrieved passages only (the full "
            "document set was not sent). Documents are synthetic."
        ),
    }


def answer_question(
    question: str,
    index: Dict[str, Any],
    force_demo: bool = False,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Answer a question over the indexed documents (demo or live mode).

    Always returns a dict with keys: mode, question, answer, sources,
    confidence_note.
    """
    if not question or not question.strip():
        return {
            "mode": "demo",
            "question": "",
            "answer": "Please enter a question about the loaded documents.",
            "sources": [],
            "confidence_note": "No question was provided.",
        }

    results = search(index, question, top_k=top_k)

    if force_demo:
        return generate_demo_answer(question, results)

    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL")
    if not api_key or not model:
        out = generate_demo_answer(question, results)
        out["confidence_note"] = (
            "Demo mode (no OpenAI credentials found): retrieval-only answer. "
            "Documents are synthetic."
        )
        return out

    return generate_live_answer(question, results)
