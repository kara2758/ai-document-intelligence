# RAG Methodology — AI Document Intelligence

How the retrieval-augmented generation (RAG) pipeline works.

> ⚠️ All documents are synthetic samples for the fictional company ABC Global
> Services. For portfolio/demonstration purposes only.

---

## 1. Why RAG?

A large language model alone doesn't know your documents and can hallucinate. RAG
fixes this by **retrieving** the relevant passages first and asking the model to
answer **only** from them. This grounds answers in real source text and lets us
cite where each answer came from.

## 2. Pipeline stages

1. **Load** (`src/document_loader.py`) — read `.md` / `.txt` files.
2. **Chunk** — split each document on blank-line paragraph boundaries, merging
   small blocks up to ~700 characters so related lines stay together. Each chunk
   keeps its `source` filename and a `chunk_id`.
3. **Index** (`src/retriever.py`) — build a TF-IDF vector per chunk:
   - `tokenize` → lowercase alphanumeric tokens, drop a small stopword set.
   - `TF` = term counts per chunk; `IDF` = `log((N+1)/(df+1)) + 1`.
   - Each chunk becomes a normalized term→weight vector.
4. **Retrieve** — turn the question into the same vector space and rank chunks by
   **cosine similarity**; return the top *k* (default 4), dropping zero-overlap
   chunks.
5. **Answer** (`src/assistant.py`):
   - **Demo mode** — deterministic, offline. Returns the top passage(s) verbatim
     with source citations. No model call.
   - **Live mode** — sends only the retrieved passages + the question to OpenAI
     with an instruction to answer strictly from them and cite sources.
   - **Fallback** — any live-mode problem (no key, SDK missing, API error, empty
     response) falls back to the demo answer with a clear note.

## 3. Why TF-IDF for the demo

The demo retriever is pure Python (standard library only). This keeps the project
**self-contained and API-free**: anyone can clone and run it with no key and no
heavy ML dependency. A production version would swap TF-IDF for semantic vector
embeddings (e.g. OpenAI embeddings + a vector store) for better recall on
paraphrased questions — the retriever interface (`build_index` / `search`) is the
single place that would change.

## 4. Answer contract

Every answer is a dictionary with: `mode` (`demo`/`live`/`fallback`), `question`,
`answer`, `sources` (list of `{source, chunk_id, score, text}`), and
`confidence_note`.

## 5. Safety & privacy

- Only the **top retrieved passages** are sent to the model in live mode — never
  the entire corpus.
- API keys come from the environment; they are never hardcoded, printed, or
  returned.
- Uploaded documents are handled in memory only.
- No external call happens at import time; live calls occur only when a question
  is asked in live mode.
