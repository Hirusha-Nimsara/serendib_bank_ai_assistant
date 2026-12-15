"""The hybrid retriever: BM25 + dense search -> RRF fusion -> reranking.

    question
      |-- (optional) metadata filter decides which chunks are allowed
      |-- BM25 top 20        (keyword match)
      |-- dense top 20       (meaning match)
      |-- RRF fusion         (merge the two lists by rank, keep 20)
      |-- cross-encoder      (re-score those 20 with the question)
      '-- best 5 chunks

Dense search and the reranker are optional. Leaving them out gives the
"BM25 only" baseline that the evaluation compares against.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from serendib_assistant.retrieval.bm25 import BM25Index
from serendib_assistant.retrieval.chunks import Chunk
from serendib_assistant.retrieval.dense import DenseIndex, embedding_text
from serendib_assistant.retrieval.filters import SearchFilter
from serendib_assistant.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from serendib_assistant.retrieval.rerank import Reranker


@dataclass(frozen=True)
class RetrievalSettings:
    """How many chunks each stage keeps."""

    bm25_top_k: int = 20
    dense_top_k: int = 20
    fused_top_k: int = 20
    final_top_k: int = 5
    rrf_k: int = DEFAULT_RRF_K
    bm25_weight: float = 1.0  # equal weights = plain RRF
    dense_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("bm25_top_k", "dense_top_k", "fused_top_k", "final_top_k",
                     "rrf_k"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be 1 or more.")
        if self.final_top_k > self.fused_top_k:
            raise ValueError("final_top_k cannot be larger than fused_top_k.")
        if self.bm25_weight < 0 or self.dense_weight < 0:
            raise ValueError("Weights cannot be negative.")
        if self.bm25_weight == 0 and self.dense_weight == 0:
            raise ValueError("At least one weight must be above 0.")


@dataclass(frozen=True)
class RetrievedChunk:
    """One search result, with the numbers that explain why it was chosen."""

    chunk: Chunk
    rank: int  # final position, 1 = best
    rrf_score: float
    rerank_score: float | None  # None when no reranker is used
    bm25_rank: int | None  # None = not in the BM25 list
    dense_rank: int | None  # None = not in the dense list


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        dense: DenseIndex | None = None,
        reranker: Reranker | None = None,
        settings: RetrievalSettings | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.chunks_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.settings = settings or RetrievalSettings()

    def retrieve(
        self, question: str, search_filter: SearchFilter | None = None
    ) -> list[RetrievedChunk]:
        """Find the best chunks for a question. Returns [] when nothing fits."""
        question = question.strip()
        if not question:
            return []
        settings = self.settings

        allowed = search_filter.allowed_ids(self.chunks) if search_filter else None
        if allowed is not None and not allowed:
            return []

        bm25_ids = [
            cid for cid, _ in self.bm25.search(question, settings.bm25_top_k, allowed)
        ]
        dense_ids: list[str] = []
        if self.dense is not None:
            dense_ids = [
                cid
                for cid, _ in self.dense.search(question, settings.dense_top_k, allowed)
            ]

        fused = reciprocal_rank_fusion(
            [bm25_ids, dense_ids],
            k=settings.rrf_k,
            top_n=settings.fused_top_k,
            weights=[settings.bm25_weight, settings.dense_weight],
        )
        if not fused:
            return []

        rerank_scores: list[float] | None = None
        order = list(range(len(fused)))
        if self.reranker is not None:
            texts = [embedding_text(self.chunks_by_id[cid]) for cid, _ in fused]
            rerank_scores = self.reranker.score(question, texts)
            if len(rerank_scores) != len(texts):
                raise RuntimeError("The reranker returned the wrong number of scores.")
            # Highest reranker score first; ties keep the fused order.
            order.sort(key=lambda i: -rerank_scores[i])

        bm25_rank = {cid: n for n, cid in enumerate(bm25_ids, start=1)}
        dense_rank = {cid: n for n, cid in enumerate(dense_ids, start=1)}
        results: list[RetrievedChunk] = []
        for position, index in enumerate(order[: settings.final_top_k], start=1):
            chunk_id, rrf_score = fused[index]
            rerank_score = None if rerank_scores is None else rerank_scores[index]
            results.append(
                RetrievedChunk(
                    chunk=self.chunks_by_id[chunk_id],
                    rank=position,
                    rrf_score=rrf_score,
                    rerank_score=rerank_score,
                    bm25_rank=bm25_rank.get(chunk_id),
                    dense_rank=dense_rank.get(chunk_id),
                )
            )
        return results

    def warm_up(self) -> None:
        """Run one search so the models load now, not on the first real question."""
        self.retrieve("savings account fees")
