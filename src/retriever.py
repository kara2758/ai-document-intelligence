"""
Lightweight TF-IDF retriever (pure Python, no external dependencies).

Builds a TF-IDF index over document chunks and ranks them against a query using
cosine similarity. This is the "retrieval" in retrieval-augmented generation and
runs entirely offline — no API key or heavy ML library required, which keeps the
demo fully self-contained.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Very small English stopword list to reduce noise in matching.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on",
    "with", "as", "at", "by", "be", "this", "that", "it", "from", "any", "all",
    "may", "must", "shall", "will", "not", "no", "if", "than", "into", "per",
}


def tokenize(text: str) -> List[str]:
    """Lowercase, extract alphanumeric tokens, drop stopwords and 1-char tokens."""
    return [
        t for t in _TOKEN_RE.findall(text.lower())
        if len(t) > 1 and t not in _STOPWORDS
    ]


def build_index(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a TF-IDF index from chunks.

    Returns an index dict holding the chunks, the IDF map, and per-chunk
    normalized TF-IDF vectors (term -> weight) with their norms.
    """
    n = len(chunks)
    doc_tokens = [tokenize(str(c["text"])) for c in chunks]

    # Document frequency for IDF.
    df: Counter = Counter()
    for tokens in doc_tokens:
        for term in set(tokens):
            df[term] += 1
    idf = {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    vectors: List[Dict[str, float]] = []
    norms: List[float] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        vec = {term: count * idf.get(term, 0.0) for term, count in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        vectors.append(vec)
        norms.append(norm)

    return {"chunks": chunks, "idf": idf, "vectors": vectors, "norms": norms}


def _query_vector(query: str, idf: Dict[str, float]) -> Dict[str, float]:
    tf = Counter(tokenize(query))
    return {term: count * idf.get(term, 0.0) for term, count in tf.items()}


def search(index: Dict[str, Any], query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Return the top_k chunks most relevant to the query, with scores.

    Each result is ``{"chunk": <chunk dict>, "score": <float 0..1>}``, sorted by
    descending score. Chunks with zero overlap are excluded.
    """
    qvec = _query_vector(query, index["idf"])
    qnorm = math.sqrt(sum(w * w for w in qvec.values()))
    if qnorm == 0:
        return []

    results: List[Dict[str, Any]] = []
    for i, vec in enumerate(index["vectors"]):
        # Cosine similarity over the overlapping terms.
        dot = sum(weight * vec.get(term, 0.0) for term, weight in qvec.items())
        if dot <= 0:
            continue
        score = dot / (qnorm * index["norms"][i])
        results.append({"chunk": index["chunks"][i], "score": round(score, 4)})

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
