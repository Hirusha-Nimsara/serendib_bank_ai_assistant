"""Cross-encoder reranking.

BM25 and dense search look at the question and each chunk separately, which
is fast but rough. A cross-encoder reads the question and one chunk together
and gives a relevance score. That is more accurate but slow, so we only run it
on the ~20 chunks that fusion already picked, then keep the best few.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class Reranker(Protocol):
    """Anything that scores (question, text) pairs. Higher = more relevant."""

    model_name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """The real reranking model, from the sentence-transformers library.

    Downloaded the first time (about 90 MB for the MiniLM cross-encoder),
    then loaded from the local cache. Loaded only when first used.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        scores = self._model.predict(
            [(query, text) for text in texts], show_progress_bar=False
        )
        return [float(value) for value in scores]
