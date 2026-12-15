"""Build the real retriever from the .env settings, once, at start-up.

The FastAPI backend calls create_document_search() once when it starts and
passes the function to AgentServices(document_search=...). Loading the chunks,
the indexes and the models takes several seconds, so it must not happen on
every question.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from serendib_assistant.retrieval.bm25 import BM25Index
from serendib_assistant.retrieval.chunks import load_chunks
from serendib_assistant.retrieval.config import (
    RetrievalConfig,
    load_config,
    open_chroma,
)
from serendib_assistant.retrieval.dense import DenseIndex, SentenceTransformerEmbedder
from serendib_assistant.retrieval.rerank import CrossEncoderReranker
from serendib_assistant.retrieval.search import HybridRetriever, RetrievalSettings
from serendib_assistant.retrieval.tool import make_document_search


def build_retriever(
    config: RetrievalConfig | None = None,
    settings: RetrievalSettings | None = None,
) -> HybridRetriever:
    """Load chunks, BM25, the saved Chroma index and the reranker.

    Raises ChunkFileError if the chunk file is bad, and IndexNotReadyError if
    the Chroma index is missing or out of date (run scripts/build_index.py).
    """
    config = config or load_config()
    chunks = load_chunks(config.chunks_path)
    dense = DenseIndex.open(
        open_chroma(config.chroma_dir),
        SentenceTransformerEmbedder(config.embedding_model),
        chunks,
    )
    return HybridRetriever(
        chunks,
        BM25Index(chunks, remove_stopwords=config.bm25_remove_stopwords),
        dense,
        CrossEncoderReranker(config.reranker_model),
        settings,
    )


def create_document_search(
    config: RetrievalConfig | None = None, warm_up: bool = True
) -> Callable[[str], dict[str, Any]]:
    """The document_search function for the agent, ready to use."""
    retriever = build_retriever(config)
    if warm_up:
        retriever.warm_up()
    return make_document_search(retriever)
