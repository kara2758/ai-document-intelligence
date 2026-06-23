"""
AI Document Intelligence — core package.

A retrieval-augmented (RAG) question-answering assistant over business documents:

- document_loader : load and chunk documents
- retriever       : lightweight TF-IDF retrieval (pure Python, no API)
- assistant       : answer questions (demo / live OpenAI / fallback)

Built on synthetic documents for portfolio demonstration. The retrieval layer
needs no API key; only the optional live-mode answer generation calls OpenAI.
"""

__version__ = "0.1.0"
