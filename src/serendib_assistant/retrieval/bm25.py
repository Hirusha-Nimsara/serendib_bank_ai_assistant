"""Keyword search with BM25.

BM25 gives a chunk a high score when it contains the question's words,
especially rare words (like "overdraft" or "LKR 1,500"). It is good at exact
terms and numbers, which matter a lot for bank fees and rates.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from rank_bm25 import BM25Okapi

from serendib_assistant.retrieval.chunks import Chunk

# Words are letters and digits. Numbers keep their commas and decimal points,
# so "1,000" and "5.5" stay one token instead of becoming "1", "000", "5", "5".
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-case the text and split it into word and number tokens."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    """A BM25 index over chunk text (the title is added so it can match too)."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("BM25Index needs at least one chunk.")
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        corpus = [tokenize(f"{chunk.title} {chunk.text}") for chunk in chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_ids: Collection[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to top_k (chunk_id, score) pairs, best first.

        Chunks that share no word with the question (score 0) are left out.
        If allowed_ids is given, only those chunks can be returned; this is
        how the metadata filter is applied.
        """
        if top_k < 1:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        # Sort by score, highest first. Ties keep the file order, so the
        # result is the same every time.
        order = sorted(range(len(scores)), key=lambda i: -scores[i])

        results: list[tuple[str, float]] = []
        for index in order:
            score = float(scores[index])
            if score <= 0:
                break
            chunk_id = self.chunk_ids[index]
            if allowed_ids is not None and chunk_id not in allowed_ids:
                continue
            results.append((chunk_id, score))
            if len(results) == top_k:
                break
        return results
