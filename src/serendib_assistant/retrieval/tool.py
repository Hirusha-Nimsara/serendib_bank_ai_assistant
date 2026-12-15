"""The document_search tool that the LangGraph agent calls.

agent.py expects document_search(question) to return a dict with two lists:

- evidence:  {"id", "text", "source", "page", "section", ...}
- citations: {"id", "evidence_id", "source", "page", "section", ...}

validation.py checks that every citation points at an evidence id and that
source/page/section match, so both lists are built from the same chunk here.
"ranking" is extra information for the trace and the interface (tool calls).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from serendib_assistant.retrieval.filters import SearchFilter
from serendib_assistant.retrieval.search import HybridRetriever, RetrievedChunk


def to_tool_result(results: Sequence[RetrievedChunk]) -> dict[str, Any]:
    evidence: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    ranking: list[dict[str, Any]] = []

    for result in results:
        chunk = result.chunk
        source = f"{chunk.publisher}: {chunk.title}"
        location = {
            "source": source,
            "page": chunk.page,
            "section": chunk.section or None,
        }
        details = {
            "title": chunk.title,
            "publisher": chunk.publisher,
            "url": chunk.source_url,
        }
        evidence.append(
            {
                "id": chunk.chunk_id,
                "text": chunk.text,
                **location,
                **details,
                "document_id": chunk.document_id,
                "institution": chunk.institution or None,
                "effective_date": chunk.effective_date or None,
            }
        )
        citations.append(
            {
                "id": f"cite-{chunk.chunk_id}",
                "evidence_id": chunk.chunk_id,
                **location,
                **details,
            }
        )
        ranking.append(
            {
                "chunk_id": chunk.chunk_id,
                "rank": result.rank,
                "rrf_score": round(result.rrf_score, 6),
                "rerank_score": result.rerank_score,
                "bm25_rank": result.bm25_rank,
                "dense_rank": result.dense_rank,
            }
        )
    return {"evidence": evidence, "citations": citations, "ranking": ranking}


def make_document_search(
    retriever: HybridRetriever, search_filter: SearchFilter | None = None
) -> Callable[[str], dict[str, Any]]:
    """Wrap the retriever in the one-argument function the agent expects."""

    def document_search(question: str) -> dict[str, Any]:
        return to_tool_result(retriever.retrieve(question, search_filter))

    return document_search
