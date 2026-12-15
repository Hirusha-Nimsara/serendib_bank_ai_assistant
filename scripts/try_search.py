"""Try the hybrid search on one question and see what each stage did.

Run from the repository root, after scripts/build_index.py:

    python scripts/try_search.py "What is the late payment fee on a credit card?"
    python scripts/try_search.py "minimum balance" --institution "Sample Bank South"

It prints the top results of BM25, dense search, and the final reranked list,
so you can see why a chunk was chosen. Useful for the demo and for debugging.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv  # noqa: E402

from serendib_assistant.retrieval.filters import SearchFilter  # noqa: E402
from serendib_assistant.retrieval.search import HybridRetriever  # noqa: E402
from serendib_assistant.retrieval.service import build_retriever  # noqa: E402


def _short(text: str, width: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def show(retriever: HybridRetriever, question: str, search_filter: SearchFilter,
         show_top: int = 5) -> None:
    allowed = search_filter.allowed_ids(retriever.chunks)
    print(f"\nQuestion: {question}")
    if not search_filter.is_empty():
        print(f"Filter:   {search_filter}  ->  {len(allowed or [])} chunks allowed")

    print("\nBM25 (keyword match)")
    for cid, score in retriever.bm25.search(question, show_top, allowed):
        print(f"  {score:7.3f}  {cid}")
    if retriever.dense is not None:
        print("\nDense (meaning match)")
        for cid, score in retriever.dense.search(question, show_top, allowed):
            print(f"  {score:7.3f}  {cid}")

    print("\nFinal (after fusion and reranking)")
    results = retriever.retrieve(question, search_filter)
    if not results:
        print("  No matching chunks.")
    for result in results:
        chunk = result.chunk
        where = f"page {chunk.page}" if chunk.page else chunk.section or "-"
        rerank = "-" if result.rerank_score is None else f"{result.rerank_score:.3f}"
        print(f"  {result.rank}. {chunk.chunk_id}  rerank={rerank}  "
              f"bm25#{result.bm25_rank or '-'}  dense#{result.dense_rank or '-'}")
        print(f"     {chunk.publisher} | {chunk.title} | {where}")
        print(f"     {_short(chunk.text)}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Try the hybrid search.")
    parser.add_argument("question")
    parser.add_argument("--institution")
    parser.add_argument("--category")
    parser.add_argument("--effective-from")
    parser.add_argument("--effective-to")
    args = parser.parse_args(argv)

    search_filter = SearchFilter(
        institution=args.institution,
        category=args.category,
        effective_from=args.effective_from,
        effective_to=args.effective_to,
    )
    show(build_retriever(), args.question, search_filter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
