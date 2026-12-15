"""Retrieval settings, read from environment variables (the .env file).

Nothing is hard-coded in the search code, so the team can change a path or a
model without editing Python files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

DEFAULT_CHUNKS_PATH = "data/processed/chunks.jsonl"
DEFAULT_CHROMA_DIR = "chroma_db"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"  # as in Lab 8


@dataclass(frozen=True)
class RetrievalConfig:
    chunks_path: str = DEFAULT_CHUNKS_PATH
    chroma_dir: str = DEFAULT_CHROMA_DIR
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    bm25_remove_stopwords: bool = False


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def load_config() -> RetrievalConfig:
    return RetrievalConfig(
        chunks_path=_env("CHUNKS_PATH", DEFAULT_CHUNKS_PATH),
        chroma_dir=_env("CHROMA_DIR", DEFAULT_CHROMA_DIR),
        embedding_model=_env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        reranker_model=_env("RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        bm25_remove_stopwords=_env("BM25_REMOVE_STOPWORDS", "false").lower()
        in ("1", "true", "yes"),
    )


def open_chroma(path: str) -> Any:
    """Open (or create) the Chroma database folder. Telemetry is switched off."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=path, settings=Settings(anonymized_telemetry=False)
    )
