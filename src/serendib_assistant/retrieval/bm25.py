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

# Words are letters and digits. Numbers keep their decimal points and are read
# with their commas, so "1,000" and "5.5" stay one token instead of becoming
# "1", "000", "5", "5". The thousands commas are then removed, so "1,500" and
# "1500" match. This only changes the search tokens, never the cited text.
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

# The stopword list from the course labs (Lab 5). Off by default: switch it on
# with BM25_REMOVE_STOPWORDS=true and keep it only if the test set improves.
STOPWORDS = frozenset(
    """a an and are as at be by for from has have i in is it its of on or that the
    this to was were will with you your my me we our can do does what when where
    which who how if not am been so too any there much many get""".split()
)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Lower-case the text and split it into word and number tokens."""
    tokens = [
        t.replace(",", "") if t[0].isdigit() else t
        for t in _TOKEN.findall(text.lower())
    ]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


class BM25Index:
    """A BM25 index over chunk text (the title is added so it can match too)."""

    def __init__(self, chunks: Sequence[Chunk], remove_stopwords: bool = False) -> None:
        if not chunks:
            raise ValueError("BM25Index needs at least one chunk.")
        self.remove_stopwords = remove_stopwords
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        corpus = [
            tokenize(f"{chunk.title} {chunk.text}", remove_stopwords)
            for chunk in chunks
        ]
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
        tokens = tokenize(query, self.remove_stopwords)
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
