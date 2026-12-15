"""Metadata filter: limit a search to some institutions, categories or dates.

Example: a question about Sample Bank South fees should not return Sample Bank
North chunks. The filter decides which chunk ids are allowed, and both BM25
and dense search only return allowed chunks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

from serendib_assistant.retrieval.chunks import Chunk

_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _check_date(value: str | None, name: str) -> None:
    if value is None:
        return
    message = f"{name} must be a YYYY-MM-DD date."
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        raise ValueError(message)
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(message) from exc


@dataclass(frozen=True)
class SearchFilter:
    """Optional limits on a search. A field left as None means "no limit".

    effective_from / effective_to keep only chunks whose effective_date is in
    that range (both ends included). A chunk with no effective_date cannot be
    shown to be in the range, so it is left out when a date limit is set.
    """

    institution: str | None = None
    category: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None

    def __post_init__(self) -> None:
        _check_date(self.effective_from, "effective_from")
        _check_date(self.effective_to, "effective_to")
        if (
            self.effective_from
            and self.effective_to
            and self.effective_from > self.effective_to
        ):
            raise ValueError("effective_from must not be after effective_to.")

    def is_empty(self) -> bool:
        return not any(
            (self.institution, self.category, self.effective_from, self.effective_to)
        )

    def matches(self, chunk: Chunk) -> bool:
        if self.institution and chunk.institution.lower() != self.institution.lower():
            return False
        if self.category and chunk.category.lower() != self.category.lower():
            return False
        if self.effective_from or self.effective_to:
            if not chunk.effective_date:
                return False
            # YYYY-MM-DD strings sort in date order, so plain comparison works.
            if self.effective_from and chunk.effective_date < self.effective_from:
                return False
            if self.effective_to and chunk.effective_date > self.effective_to:
                return False
        return True

    def allowed_ids(self, chunks: Iterable[Chunk]) -> set[str] | None:
        """The chunk ids this filter allows, or None when there is no filter."""
        if self.is_empty():
            return None
        return {chunk.chunk_id for chunk in chunks if self.matches(chunk)}
