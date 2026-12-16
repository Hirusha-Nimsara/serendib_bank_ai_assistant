"""Retrieval metrics required by R7: Recall@k and MRR.

For each test question a person marks which chunk ids hold the answer
(the "relevant" chunks). Then:

- Recall@5: the share of relevant chunks that appear in the top 5.
  One relevant chunk found in the top 5 -> 1.0, not found -> 0.0.
- Reciprocal rank: 1 / position of the first relevant chunk
  (1st -> 1.0, 2nd -> 0.5, 3rd -> 0.33, not found -> 0.0).
- MRR: the mean reciprocal rank over all questions.
- Context precision (Session 5, Lab 9): were the relevant chunks ranked high?
  At each position that holds a relevant chunk, take precision@position,
  then average them. Relevant chunks at 1 and 2 -> 1.0; one at 3 -> 0.33.

Speed is reported as the median and the 95th percentile time per question.
"""

from __future__ import annotations

import math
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


def context_precision(
    ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int = 5
) -> float:
    """Average of precision@i at every position i (up to k) holding a relevant id."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("A test question needs at least one relevant chunk id.")
    if k < 1:
        raise ValueError("k must be 1 or more.")
    hits = 0
    precisions = []
    for position, chunk_id in enumerate(ranked_ids[:k], start=1):
        if chunk_id in relevant:
            hits += 1
            precisions.append(hits / position)
    return sum(precisions) / len(precisions) if precisions else 0.0


def percentile(values: Sequence[float], percent: float) -> float:
    """Percentile with linear interpolation, the same as pandas' quantile()
    that Lab 9 uses: 50 = the median, 95 = the 95th percentile."""
    if not values:
        raise ValueError("No values.")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100.")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class RetrievalScores:
    recall_at_k: float
    mrr: float
    questions: int
    k: int
    context_precision: float = 0.0
    found: int = 0  # questions with a relevant chunk in the top k


def evaluate(
    runs: Sequence[tuple[Sequence[str], Collection[str]]], k: int = 5
) -> RetrievalScores:
    """runs = one (ranked ids returned, relevant ids) pair per test question."""
    if not runs:
        raise ValueError("No test questions to evaluate.")
    recalls = [recall_at_k(ranked, relevant, k) for ranked, relevant in runs]
    ranks = [reciprocal_rank(ranked, relevant) for ranked, relevant in runs]
    precisions = [context_precision(ranked, relevant, k) for ranked, relevant in runs]
    found = sum(1 for ranked, relevant in runs if set(ranked[:k]) & set(relevant))
    return RetrievalScores(
        recall_at_k=sum(recalls) / len(runs),
        mrr=sum(ranks) / len(runs),
        questions=len(runs),
        k=k,
        context_precision=sum(precisions) / len(runs),
        found=found,
    )
