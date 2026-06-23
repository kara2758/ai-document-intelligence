# 📄 AI Document Intelligence

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![RAG](https://img.shields.io/badge/RAG-retrieval--augmented-6b46c1)
![OpenAI](https://img.shields.io/badge/OpenAI-optional-412991)
![Data](https://img.shields.io/badge/documents-synthetic-success)

> A retrieval-augmented (RAG) assistant that answers natural-language questions
> across business documents — grounded in the source text, with citations.

---

## Short Description

**AI Document Intelligence** lets you ask plain-language questions over a set of
business documents (policies, contracts, reports) and get answers grounded in the
actual text, with the source passages cited. Retrieval runs fully offline; the
optional AI answer layer only ever sees the retrieved snippets.

## Business Problem

Teams sit on large volumes of documents — policies, contracts, reports — and the
answer to a question ("What's the home-office allowance?", "What's the delivery
SLA?") is buried somewhere inside them. Reading everything is slow; keyword search
returns documents, not answers. This prototype shows how RAG turns a document set
into a question-answering assistant.

## How It Works (RAG)

```
documents/*.md  →  document_loader (chunk)  →  retriever (TF-IDF index)
                                                      │
                                  question ───────────┤
                                                      ▼
                                          top relevant passages
                                                      │
                          ┌───────────────────────────┴───────────────────────────┐
                          ▼                                                         ▼
              Demo mode (offline)                                      Live mode (OpenAI)
          extractive answer + citations                       grounded answer over snippets only
```

1. **Load & chunk** documents into passages.
2. **Index** them with a lightweight TF-IDF retriever (pure Python — no API, no
   heavy ML library).
3. **Retrieve** the passages most relevant to the question.
4. **Answer** — demo mode returns the cited passages directly; live mode asks
   OpenAI to synthesize a grounded answer from *only* those passages.

## Key Features

- 🔎 **Offline retrieval** — TF-IDF over document chunks, no API key required.
- 🧠 **Demo / live / fallback** AI answers — works with or without OpenAI.
- 📌 **Source citations** — every answer shows the passages it came from.
- 📤 **Bring your own docs** — upload `.txt` / `.md` files (processed in memory).
- 🔐 **Privacy-conscious** — only retrieved snippets are sent to the model, never
  the whole corpus.

## Tech Stack

Python 3.10+ · Streamlit · OpenAI API (optional) · python-dotenv · pure-Python
TF-IDF retrieval (no external ML dependency).

## Folder Structure

```
ai-document-intelligence/
├── app.py                      # Streamlit UI
├── requirements.txt
├── .env.example
├── documents/                  # synthetic sample documents
├── src/
│   ├── document_loader.py      # load + chunk
│   ├── retriever.py            # TF-IDF index + search
│   └── assistant.py            # demo / live / fallback answers
├── scripts/
│   └── test_rag.py             # smoke test (no API key needed)
└── docs/
    ├── project_brief.md
    └── rag_methodology.md
```

## Getting Started

```bash
pip install -r requirements.txt
streamlit run app.py            # opens http://localhost:8501
```

Verify the pipeline (offline, no API key):

```bash
python scripts/test_rag.py
```

## Demo Mode vs Live AI Mode

| | Demo Mode | Live AI Mode |
|---|-----------|--------------|
| **Retrieval** | TF-IDF (offline) | TF-IDF (offline) |
| **Answer** | Extractive, cited passages | OpenAI, grounded in snippets |
| **API key** | Not required | Required |
| **Fallback** | — | Falls back to demo on error |

To enable live mode, copy `.env.example` to `.env` and set `OPENAI_API_KEY` and
`OPENAI_MODEL`. `.env` is git-ignored.

## Security & Privacy

- API keys are read from the environment only — never hardcoded, printed, or
  returned.
- Only the **retrieved passages** (not the full document set) are sent to the
  model in live mode.
- Uploaded files are processed **in memory** and not persisted.
- Bundled documents are 100% **synthetic**.

## Limitations

- Synthetic sample documents; TF-IDF retrieval (no semantic embeddings in demo
  mode — a production version would add vector embeddings).
- No persistence / multi-user state; single-session demo.
- A professional prototype, **not** a production system.

## Disclaimer

> This project uses only synthetic documents and is built for portfolio and
> demonstration purposes. It does not contain real company, customer, contract,
> or personal data.

> This is a professional prototype, not a production-ready deployment.
