"""Dense (meaning-based) search with an embedding model and Chroma.

An embedding model turns a piece of text into a list of numbers (a vector).
Texts with similar meaning get vectors that point in a similar direction, so
"close my account" can find a chunk about "account termination" even though
they share no words. Chroma is the local vector database that stores the
chunk vectors and finds the closest ones to the question's vector.

The index is built once (scripts/build_index.py) and opened at start-up.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Sequence
from typing import Any, Protocol

from chromadb.errors import NotFoundError

from serendib_assistant.retrieval.chunks import Chunk

COLLECTION_NAME = "serendib-chunks"


class Embedder(Protocol):
    """Anything that turns texts into vectors. Tests use a small fake one."""

    model_name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """The real embedding model, from the sentence-transformers library.

    The model is downloaded the first time (about 90 MB for MiniLM) and then
    loaded from the local cache. It is loaded only when first used.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


class IndexNotReadyError(RuntimeError):
    """The dense index is missing, or was built from other chunks or models."""


def embedding_text(chunk: Chunk) -> str:
    """The text we embed: title plus body, same as what BM25 sees."""
    return f"{chunk.title}\n{chunk.text}"


def corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
    """A short hash of the chunks. If the chunks change, the hash changes.

    It is saved with the index, so we can tell when the index is out of date.
    """
    payload = [
        [c.chunk_id, c.text, c.title, c.institution, c.category, c.effective_date]
        for c in chunks
    ]
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def _metadata(chunk: Chunk) -> dict[str, str]:
    # Chroma metadata values cannot be None, so missing values become "".
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "institution": chunk.institution,
        "category": chunk.category,
        "effective_date": chunk.effective_date,
    }


class DenseIndex:
    """Search a Chroma collection of chunk vectors."""

    def __init__(self, collection: Any, embedder: Embedder) -> None:
        self.collection = collection
        self.embedder = embedder

    @classmethod
    def build(
        cls,
        client: Any,
        embedder: Embedder,
        chunks: Sequence[Chunk],
        collection_name: str = COLLECTION_NAME,
        batch_size: int = 64,
    ) -> DenseIndex:
        """Embed every chunk and store it. Replaces any old index."""
        if not chunks:
            raise ValueError("DenseIndex.build needs at least one chunk.")
        try:
            client.delete_collection(collection_name)
        except NotFoundError:
            pass

        collection = client.create_collection(
            collection_name,
            embedding_function=None,  # we always give Chroma our own vectors
            metadata={
                "corpus_fingerprint": corpus_fingerprint(chunks),
                "embedding_model": embedder.model_name,
            },
            configuration={"hnsw": {"space": "cosine"}},
        )
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = embedder.embed([embedding_text(c) for c in batch])
            if len(vectors) != len(batch):
                raise RuntimeError("The embedder returned the wrong number of vectors.")
            collection.add(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors,
                metadatas=[_metadata(c) for c in batch],
            )
        return cls(collection, embedder)

    @classmethod
    def open(
        cls,
        client: Any,
        embedder: Embedder,
        chunks: Sequence[Chunk],
        collection_name: str = COLLECTION_NAME,
    ) -> DenseIndex:
        """Open a saved index and check that it matches the chunks and model."""
        rebuild = "Run: python scripts/build_index.py"
        try:
            collection = client.get_collection(collection_name)
        except NotFoundError as exc:
            raise IndexNotReadyError(f"No dense index found. {rebuild}") from exc

        saved = collection.metadata or {}
        if saved.get("corpus_fingerprint") != corpus_fingerprint(chunks):
            raise IndexNotReadyError(
                f"The dense index was built from different chunks. {rebuild}"
            )
        if collection.count() != len(chunks):
            raise IndexNotReadyError(
                f"The dense index has {collection.count()} chunks, not {len(chunks)}; "
                f"the last build probably stopped early. {rebuild}"
            )
        if saved.get("embedding_model") != embedder.model_name:
            raise IndexNotReadyError(
                "The dense index was built with the model "
                f"'{saved.get('embedding_model')}', not '{embedder.model_name}'. "
                f"{rebuild}"
            )
        return cls(collection, embedder)

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_ids: Collection[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to top_k (chunk_id, similarity) pairs, best first.

        similarity = 1 - cosine distance, so 1.0 means the same direction.
        """
        if top_k < 1 or not query.strip():
            return []
        if allowed_ids is not None and not allowed_ids:
            return []

        vector = self.embedder.embed([query])[0]
        where = None
        if allowed_ids is not None:
            where = {"chunk_id": {"$in": sorted(allowed_ids)}}
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            where=where,
            include=["distances"],
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        return [(cid, 1.0 - float(dist)) for cid, dist in zip(ids, distances)]
