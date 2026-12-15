"""Retrieval metrics required by R7: Recall@k and MRR.

For each test question a person marks which chunk ids hold the answer
(the "relevant" chunks). Then:

- Recall@5: the share of relevant chunks that appear in the top 5.
  One relevant chunk found in the top 5 -> 1.0, not found -> 0.0.
- Reciprocal rank: 1 / position of the first relevant chunk
  (1st -> 1.0, 2nd -> 0.5, 3rd -> 0.33, not found -> 0.0).
- MRR: the mean reciprocal rank over all questions.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass


def recall_at_k(
    ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int = 5
) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("A test question needs at least one relevant chunk id.")
    if k < 1:
        raise ValueError("k must be 1 or more.")
    found = relevant & set(ranked_ids[:k])
    return len(found) / len(relevant)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Collection[str]) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("A test question needs at least one relevant chunk id.")
    for position, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0


@dataclass(frozen=True)
class RetrievalScores:
    recall_at_k: float
    mrr: float
    questions: int
    k: int


def evaluate(
    runs: Sequence[tuple[Sequence[str], Collection[str]]], k: int = 5
) -> RetrievalScores:
    """runs = one (ranked ids returned, relevant ids) pair per test question."""
    if not runs:
        raise ValueError("No test questions to evaluate.")
    recalls = [recall_at_k(ranked, relevant, k) for ranked, relevant in runs]
    ranks = [reciprocal_rank(ranked, relevant) for ranked, relevant in runs]
    return RetrievalScores(
        recall_at_k=sum(recalls) / len(runs),
        mrr=sum(ranks) / len(runs),
        questions=len(runs),
        k=k,
    )
