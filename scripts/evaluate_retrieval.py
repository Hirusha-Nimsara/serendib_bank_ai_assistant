"""Measure Recall@k and MRR for three versions of the search.

Input: a CSV file with two columns.

    question,relevant_chunk_ids
    What is the late payment fee on the gold card?,sbs-tariff-004
    How do I escalate a complaint?,sbn-complaint-002;reg-fcp-002

relevant_chunk_ids = the chunk(s) that hold the answer, separated by ";".
A person decides these by reading the chunks; that is the "gold" answer.

Run from the repository root, after scripts/build_index.py:

    python scripts/evaluate_retrieval.py --questions eval/retrieval_questions.csv

It compares:
    1. BM25 only                (the simple baseline)
    2. BM25 + dense with RRF
    3. BM25 + dense + reranker  (the final system)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv  # noqa: E402

from serendib_assistant.retrieval.metrics import RetrievalScores, evaluate  # noqa: E402
from serendib_assistant.retrieval.search import HybridRetriever  # noqa: E402
from serendib_assistant.retrieval.service import build_retriever  # noqa: E402

Case = tuple[str, list[str]]


def load_cases(path: str | Path, known_ids: set[str]) -> list[Case]:
    """Read the CSV. Unknown chunk ids are an error (usually a typo)."""
    cases: list[Case] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"question", "relevant_chunk_ids"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            question = (row["question"] or "").strip()
            ids = [i.strip() for i in (row["relevant_chunk_ids"] or "").split(";")]
            ids = [i for i in ids if i]
            if not question or not ids:
                raise ValueError(f"Row {row_number}: question and ids are required.")
            unknown = [i for i in ids if i not in known_ids]
            if unknown:
                raise ValueError(f"Row {row_number}: unknown chunk id(s): {unknown}")
            cases.append((question, ids))
    if not cases:
        raise ValueError("The CSV has no questions.")
    return cases


def variants(full: HybridRetriever) -> dict[str, HybridRetriever]:
    """The baseline and middle versions reuse the same loaded parts."""
    return {
        "BM25 only": HybridRetriever(full.chunks, full.bm25, None, None, full.settings),
        "BM25 + dense (RRF)": HybridRetriever(
            full.chunks, full.bm25, full.dense, None, full.settings
        ),
        "BM25 + dense + rerank": full,
    }


def compare(
    retrievers: Mapping[str, HybridRetriever], cases: Sequence[Case], k: int = 5
) -> dict[str, RetrievalScores]:
    scores: dict[str, RetrievalScores] = {}
    for name, retriever in retrievers.items():
        runs = []
        for question, relevant in cases:
            ranked = [r.chunk.chunk_id for r in retriever.retrieve(question)]
            runs.append((ranked, relevant))
        scores[name] = evaluate(runs, k)
    return scores


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate the hybrid search.")
    parser.add_argument("--questions", required=True, help="CSV file of test questions")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args(argv)

    full = build_retriever()
    cases = load_cases(args.questions, set(full.chunks_by_id))
    results = compare(variants(full), cases, args.k)

    print(f"\n{len(cases)} questions, k = {args.k}\n")
    print(f"{'Version':<24}{'Recall@' + str(args.k):>10}{'MRR':>8}")
    for name, score in results.items():
        print(f"{name:<24}{score.recall_at_k:>10.3f}{score.mrr:>8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
