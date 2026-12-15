"""Reciprocal rank fusion (RRF).

BM25 scores and dense-search scores are on different scales, so we cannot
simply add them. RRF uses only the rank (1st, 2nd, 3rd, ...):

    score(chunk) = sum over lists of 1 / (k + rank in that list)

A chunk that is near the top of both lists gets the highest total.
Weighted RRF (Lab 5, Part 5) multiplies each list's part by a weight, so one
search method can count more than the other.
k = 60 is the value from the original RRF paper (Cormack et al., 2009);
it stops the very first rank from counting far more than the second.
"""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = DEFAULT_RRF_K,
    top_n: int | None = None,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Merge ranked lists of chunk ids into one list of (chunk_id, rrf_score).

    Each list must be best-first. If an id appears twice in one list, only its
    first (best) position counts. Equal scores keep the order in which the ids
    were first seen, so the result is the same every time.
    weights: one number per list (default: 1 for every list = plain RRF).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("Give one weight per ranked list.")
    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative.")

    scores: dict[str, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        if weight == 0:
            continue  # weight 0 switches this search off completely
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranked, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)

    fused = sorted(scores.items(), key=lambda item: -item[1])
    if top_n is not None:
        fused = fused[:top_n]
    return fused
