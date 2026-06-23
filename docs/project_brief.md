# Project Brief — AI Document Intelligence

## Summary
A retrieval-augmented (RAG) question-answering assistant over business documents.
Users ask plain-language questions; the system retrieves the most relevant
passages from the document set and returns an answer grounded in that text, with
source citations. Built as a portfolio prototype on synthetic documents.

## Problem
Organizations store critical information in unstructured documents — HR policies,
vendor contracts, operational reports. Finding a specific answer means reading or
keyword-searching across many files. Keyword search returns documents, not
answers; reading everything doesn't scale.

## Solution
Combine lightweight retrieval with (optional) AI generation:
1. Index documents into searchable chunks.
2. Retrieve the passages most relevant to a question.
3. Answer from those passages — extractively (demo) or via an LLM grounded in the
   snippets (live), always citing sources.

## Target users
- Operations, HR, finance, and legal teams that need fast answers from policy and
  contract documents.
- Anyone evaluating a practical, privacy-conscious RAG pattern.

## Scope
- **In scope:** document loading/chunking, offline TF-IDF retrieval, demo/live/
  fallback answering, citations, a Streamlit UI, document upload.
- **Out of scope (future):** semantic vector embeddings, a vector database,
  persistence/auth, multi-format parsing (PDF/DOCX), evaluation harness.

## Design principles
- Runs offline by default (no API key needed for retrieval + demo answers).
- Privacy-conscious: only retrieved snippets reach the model; uploads stay in
  memory; no secrets in code.
- Modular: the retriever is the single swap-point for upgrading to embeddings.

## Disclaimer
Synthetic documents only. A professional prototype, not a production system. No
real company, customer, contract, or personal data.
