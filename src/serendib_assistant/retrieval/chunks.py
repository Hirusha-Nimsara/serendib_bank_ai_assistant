"""Load the chunk file that the data pipeline produces.

The file is JSON Lines: one JSON object per line, one object per chunk.
Every chunk must say where it came from (document, publisher, link), because
the assistant must cite the source of every answer.

Required keys: chunk_id, document_id, text, title, publisher, source_url
Optional keys: institution, page, section, category, publication_date,
               effective_date, format
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "chunk_id",
    "document_id",
    "text",
    "title",
    "publisher",
    "source_url",
)


OPTIONAL_FIELDS = (
    "institution",
    "page",
    "section",
    "category",
    "publication_date",
    "effective_date",
    "format",
)
# The categories the team agreed on. Others are allowed but reported, because
# the filter only matches the exact word ("credit card" is not "credit_card").
CATEGORIES = (
    "savings",
    "fixed_deposit",
    "credit_card",
    "personal_loan",
    "complaints",
    "regulation",
)

_DIGITS = re.compile(r"[0-9]+")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class ChunkFileError(ValueError):
    """The chunk file is missing, broken, or a chunk is missing required data."""


@dataclass(frozen=True)
class Chunk:
    """One piece of a source document, with its provenance."""

    chunk_id: str
    document_id: str
    text: str
    title: str
    publisher: str
    source_url: str
    institution: str = ""
    page: int | None = None
    section: str = ""
    category: str = ""
    publication_date: str = ""
    effective_date: str = ""
    source_format: str = ""


def _clean_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _clean_page(value: Any, where: str) -> int | None:
    """Pages may arrive as 3 or "3". Anything else is an error, not a guess."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ChunkFileError(f"{where}: 'page' must be a whole number.")
    if isinstance(value, int):
        page = value
    elif isinstance(value, str) and _DIGITS.fullmatch(value.strip()):
        # Only plain 0-9 digits: "²" passes str.isdigit() but is not a page number.
        page = int(value.strip())
    else:
        raise ChunkFileError(f"{where}: 'page' must be a whole number.")
    if page < 1:
        raise ChunkFileError(f"{where}: 'page' must be 1 or more.")
    return page


def _clean_date(value: Any, field: str, where: str) -> str:
    """Dates must be YYYY-MM-DD so they sort and compare correctly.

    Python's date.fromisoformat also accepts "20261215", so the shape is
    checked first. A date given as a number is an error, not an empty value.
    """
    if value is None or value == "":
        return ""
    message = f"{where}: '{field}' must be a YYYY-MM-DD date."
    if not isinstance(value, str):
        raise ChunkFileError(message)
    text = value.strip()
    if not text:
        return ""
    if not _ISO_DATE.fullmatch(text):
        raise ChunkFileError(message)
    try:
        date.fromisoformat(text)  # also rejects impossible dates like 2026-02-30
    except ValueError as exc:
        raise ChunkFileError(message) from exc
    return text


def chunk_from_dict(data: Any, where: str = "chunk") -> Chunk:
    """Turn one JSON object into a Chunk, or explain exactly what is wrong."""
    if not isinstance(data, dict):
        raise ChunkFileError(f"{where}: each line must be a JSON object.")

    missing = [name for name in REQUIRED_FIELDS if not _clean_text(data.get(name))]
    if missing:
        names = ", ".join(missing)
        raise ChunkFileError(f"{where}: missing or empty field(s): {names}.")

    return Chunk(
        chunk_id=_clean_text(data["chunk_id"]),
        document_id=_clean_text(data["document_id"]),
        text=_clean_text(data["text"]),
        title=_clean_text(data["title"]),
        publisher=_clean_text(data["publisher"]),
        source_url=_clean_text(data["source_url"]),
        institution=_clean_text(data.get("institution")),
        page=_clean_page(data.get("page"), where),
        section=_clean_text(data.get("section")),
        category=_clean_text(data.get("category")),
        publication_date=_clean_date(
            data.get("publication_date"), "publication_date", where
        ),
        effective_date=_clean_date(
            data.get("effective_date"), "effective_date", where
        ),
        source_format=_clean_text(data.get("format")),
    )


def load_chunks(path: str | Path) -> list[Chunk]:
    """Read every chunk from a .jsonl file. Stops at the first bad line."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ChunkFileError(f"Chunk file not found: {file_path}")

    chunks: list[Chunk] = []
    seen_ids: set[str] = set()
    with file_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{file_path.name} line {line_number}"
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ChunkFileError(f"{where}: not valid JSON ({exc.msg}).") from exc
            chunk = chunk_from_dict(data, where)
            if chunk.chunk_id in seen_ids:
                raise ChunkFileError(f"{where}: duplicate chunk_id '{chunk.chunk_id}'.")
            seen_ids.add(chunk.chunk_id)
            chunks.append(chunk)

    if not chunks:
        raise ChunkFileError(f"Chunk file is empty: {file_path}")
    return chunks


def unused_keys(path: str | Path) -> dict[str, int]:
    """Keys in the file that the search does not read, with how often they appear.

    Extra fields are allowed, but a misspelled key (for example "page_number"
    instead of "page") is silently ignored by the loader, so we report them.
    """
    known = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)
    counts: dict[str, int] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue  # load_chunks reports broken lines
            if isinstance(data, dict):
                for key in data.keys() - known:
                    counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def check_chunks(chunks: list[Chunk]) -> list[str]:
    """Problems that do not stop loading but make citations or search worse."""
    # Imported here to avoid a circular import (bm25 imports Chunk).
    from serendib_assistant.retrieval.bm25 import tokenize

    def count(test) -> int:
        return sum(1 for c in chunks if test(c))

    checks = [
        (count(lambda c: c.source_format == "pdf" and c.page is None),
         "PDF chunks have no page number (citations need it)"),
        (count(lambda c: c.source_format == "html" and not c.section),
         "web-page chunks have no section heading (citations need it)"),
        (count(lambda c: c.source_format not in ("pdf", "html")),
         'chunks have no format, or a format other than "pdf" or "html"'),
        (count(lambda c: not c.category),
         "chunks have no category (the category filter cannot find them)"),
        (count(lambda c: c.category and c.category not in CATEGORIES),
         f"chunks have a category outside the agreed list {', '.join(CATEGORIES)}"),
        (count(lambda c: not c.institution),
         "chunks have no institution (the institution filter cannot find them)"),
        (count(lambda c: len(tokenize(c.text)) < 0.5 * len(c.text.split())),
         "chunks are mostly not English letters or numbers "
         "(Sinhala, Tamil or garbled text: keyword search cannot read them)"),
    ]
    return [f"{n} of {len(chunks)} {message}" for n, message in checks if n]
