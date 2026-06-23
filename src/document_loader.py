"""
Document loader.

Loads text documents (.md / .txt) and splits them into retrieval-friendly
chunks. Markdown structure is preserved loosely by chunking on blank-line
paragraph boundaries and merging small blocks up to a target size.

Pure standard library — no external dependencies.
"""

from __future__ import annotations

import os
from typing import Dict, List

SUPPORTED_EXTENSIONS = (".md", ".txt")


def load_documents(docs_dir: str) -> List[Dict[str, str]]:
    """Load all supported documents from a directory.

    Returns a list of ``{"source": filename, "text": content}`` dicts.
    """
    documents: List[Dict[str, str]] = []
    if not os.path.isdir(docs_dir):
        return documents
    for name in sorted(os.listdir(docs_dir)):
        if name.lower().endswith(SUPPORTED_EXTENSIONS) and name.lower() != "readme.md":
            path = os.path.join(docs_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    documents.append({"source": name, "text": handle.read()})
            except Exception:  # pragma: no cover - skip unreadable files
                continue
    return documents


def chunk_text(
    text: str, source: str, max_chars: int = 700
) -> List[Dict[str, object]]:
    """Split a document's text into chunks of up to ``max_chars`` characters.

    Splits on blank-line paragraph boundaries, then merges consecutive blocks so
    each chunk stays under the size limit while keeping related lines together.
    """
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    chunks: List[Dict[str, object]] = []
    buffer = ""

    def _flush() -> None:
        nonlocal buffer
        if buffer.strip():
            chunks.append(
                {
                    "source": source,
                    "chunk_id": f"{source}#{len(chunks)}",
                    "text": buffer.strip(),
                }
            )
        buffer = ""

    for block in blocks:
        if not buffer:
            buffer = block
        elif len(buffer) + len(block) + 2 <= max_chars:
            buffer += "\n\n" + block
        else:
            _flush()
            buffer = block
    _flush()
    return chunks


def chunk_documents(
    documents: List[Dict[str, str]], max_chars: int = 700
) -> List[Dict[str, object]]:
    """Chunk a list of loaded documents into a flat list of chunks."""
    chunks: List[Dict[str, object]] = []
    for doc in documents:
        chunks.extend(chunk_text(doc["text"], doc["source"], max_chars=max_chars))
    return chunks


def load_and_chunk(docs_dir: str, max_chars: int = 700) -> List[Dict[str, object]]:
    """Convenience: load every document in a directory and return its chunks."""
    return chunk_documents(load_documents(docs_dir), max_chars=max_chars)
