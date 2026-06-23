"""
Smoke test for the RAG pipeline (demo mode, no API key required).

Loads the sample documents, builds the TF-IDF index, runs several questions, and
verifies that retrieval finds the expected source and that the answer contract
holds.

Usage:
    python scripts/test_rag.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.assistant import ANSWER_KEYS, answer_question  # noqa: E402
from src.document_loader import load_and_chunk  # noqa: E402
from src.retriever import build_index  # noqa: E402

DOCS_DIR = os.path.join(PROJECT_ROOT, "documents")

# (question, expected source filename in top result)
CASES = [
    ("What is the home-office allowance?", "hr_remote_work_policy.md"),
    ("What is the on-time delivery SLA?", "vendor_services_agreement.md"),
    ("How many SLA breaches were there in Q2?", "q2_operations_report.md"),
    ("What are the core working hours?", "hr_remote_work_policy.md"),
]


def main() -> int:
    print("=" * 70)
    print("AI Document Intelligence — RAG Pipeline Test (demo mode)")
    print("=" * 70)

    chunks = load_and_chunk(DOCS_DIR)
    print(f"\nLoaded {len(chunks)} chunks from documents in {DOCS_DIR}")
    if not chunks:
        print("[FAILED] No document chunks loaded.")
        return 1

    index = build_index(chunks)
    errors = []

    for question, expected_source in CASES:
        result = answer_question(question, index, force_demo=True)

        for key in ANSWER_KEYS:
            if key not in result:
                errors.append(f"[{question!r}] missing key: {key}")
        if result.get("mode") != "demo":
            errors.append(f"[{question!r}] expected demo mode, got {result.get('mode')}")
        if not result.get("answer", "").strip():
            errors.append(f"[{question!r}] empty answer")

        top_source = result["sources"][0]["source"] if result["sources"] else None
        ok = top_source == expected_source
        if not ok:
            errors.append(
                f"[{question!r}] top source {top_source!r} != expected {expected_source!r}"
            )
        status = "OK" if ok else "MISMATCH"
        print(f"\n--- Q: {question}")
        print(f"  [{status}] top source: {top_source} (expected {expected_source})")
        if result["sources"]:
            print(f"  score: {result['sources'][0]['score']}")

    print("\n" + "=" * 70)
    if errors:
        print("[FAILED] RAG pipeline verification failed:")
        for e in errors:
            print(f"  - {e}")
        print("=" * 70)
        return 1

    print("[SUCCESS] Retrieval + demo answers work and cite the right documents.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
