"""Ingest PDF and HTML documents into JSONL chunks.

Run from the repository root:
    python scripts/ingest_documents.py
    python scripts/ingest_documents.py --check-register   (only check the register)

The source register is the gate. A document is ingested only when its row has
an indexable permission, document_status accepted (or accepted_after_ocr),
validation_status validated, approval_status approved, and complete metadata.
Every document gets one report line: ACCEPTED, SKIPPED, NEEDS_REVIEW or FAILED.
The script exits with 1 when a document FAILED or when none was accepted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
from bs4 import BeautifulSoup
from dotenv import load_dotenv

fitz = pymupdf

ROOT = Path(__file__).resolve().parents[1]

# The project has no installable package yet, so add src/ to the import path.
sys.path.insert(0, str(ROOT / "src"))

from serendib_assistant.retrieval.chunks import CATEGORIES  # noqa: E402

REGISTER = ROOT / "data/source_register/source_register.csv"
RAW_DIR = ROOT / "data/raw"
OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_FILE = OUTPUT_DIR / "chunks.jsonl"
REPORT_FILE = OUTPUT_DIR / "ingestion_report.txt"

# S03 Step 2 and Lab 7 Part 1 (make_chunks): fixed word windows with overlap.
# A window has 150 words and the next one starts 120 words later, so two
# neighbours share 30 words. A last piece under 60 words is joined to the one
# before it. So a long text gives chunks of 60-179 words, most of them 150.
# A short page or section is one chunk of its own, even if it has few words.
# The title is put in front of every chunk at search time: bm25.py and
# dense.py both use "title + text", so the stored text stays clean to cite.
MAX_WORDS = 150
OVERLAP_WORDS = 30
MIN_LAST_WORDS = 60
# A table piece holds whole rows only, up to about this many words.
TABLE_MAX_WORDS = 150

# A page with fewer words than this may be a scan with a small text layer (for
# example only a footer), so OCR is tried too. The OCR text is used only if it
# has at least this many words more; otherwise the exact PDF text is better.
OCR_BELOW_WORDS = 20
OCR_EXTRA_WORDS = 20

# Old Sinhala fonts (FMAbhaya, DL-Manel ...) draw Sinhala letters but store
# English letters and signs, so their text reads like "ldâm;a .dia;=".
OLD_SINHALA_FONTS = ("FM", "DL-")

REQUIRED_REGISTER_FIELDS = {
    "document_id",
    "institution",
    "publisher",
    "document_title",
    "source_url",
    "collection_date",
    "format",
    "licence_or_terms",
    "permission_status",
}

# Allowed values for the status columns (data/source_register/README.md).
PERMISSION_VALUES = (
    "Pending verification",
    "Reuse permitted",
    "Permission required",
    "Reference only",
    "Excluded",
)
DOCUMENT_STATUS_VALUES = (
    "accepted",
    "accepted_after_ocr",
    "needs_review",
    "rejected",
)
VALIDATION_VALUES = ("pending_review", "validated", "needs_review")
APPROVAL_VALUES = ("pending", "approved", "rejected")
FORMAT_VALUES = ("pdf", "html")

# Only these permission values may be indexed.
# Team decision 17 Dec 2026: public bank/CBSL documents may be indexed for the
# academic demo (lecturer asked for real-world data); to be confirmed with the
# lecturer at the 18 Dec demo. Files stay private, answers always cite the
# source.
INDEXABLE_PERMISSIONS = ("Reuse permitted", "Reference only")
ACCEPTED_DOCUMENT_STATUSES = ("accepted", "accepted_after_ocr")

# The search loader refuses a chunk with an empty title, publisher or URL,
# and the institution filter needs institution, so all four must be filled.
NOT_EMPTY_FIELDS = ("document_title", "publisher", "source_url", "institution")
DATE_FIELDS = ("publication_date", "effective_date", "collection_date")

# Report labels, one per document.
ACCEPTED = "ACCEPTED"          # chunks written
SKIPPED = "SKIPPED"            # the register says: do not use this document
NEEDS_REVIEW = "NEEDS_REVIEW"  # a person must check or fill something first
FAILED = "FAILED"              # the code tried and something broke

def clean_text(value: str) -> str:
    """Normalize Unicode and remove excessive whitespace."""
    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("\x00", " ")
    return re.sub(r"\s+", " ", value).strip()


def clean_lines(value: str) -> str:
    """Clean each line but keep the line breaks (one table row per line)."""
    lines = (clean_text(line) for line in (value or "").splitlines())
    return "\n".join(line for line in lines if line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_chunk_file(path: Path, chunks: list[dict[str, Any]]) -> None:
    """Replace the chunk file in one step.

    Write everything to a temporary file next to it, then rename. If the run
    stops half-way, the old chunk file is still complete.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_jsonl(temporary, chunks)
    temporary.replace(path)


def valid_date(value: str, field: str, document_id: str) -> str:
    value = (value or "").strip()
    if not value:
        return ""

    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError(
            f"{document_id}: invalid {field}: {value!r}; use YYYY-MM-DD."
        ) from exc


def read_register(path: Path | None = None) -> list[dict[str, str]]:
    path = path or REGISTER
    if not path.is_file():
        raise FileNotFoundError(f"Source register not found: {path}")

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_REGISTER_FIELDS - fields

        if missing:
            raise ValueError(
                "Source register is missing columns: "
                + ", ".join(sorted(missing))
            )

        rows = list(reader)

    ids = [row["document_id"].strip() for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document_id found in source register.")

    return rows


def same_text(value: str) -> str:
    """Compare register values without caring about case or extra spaces."""
    return (value or "").strip().lower()


def is_one_of(value: str, allowed: tuple[str, ...]) -> bool:
    return same_text(value) in [same_text(item) for item in allowed]


def register_problems(row: dict[str, str]) -> list[str]:
    """List everything wrong in one register row. An empty list means complete.

    Blank status columns are not problems here: blank just means "not reviewed
    yet", and the gate treats it that way.
    """
    problems = []

    for field in NOT_EMPTY_FIELDS:
        if not row.get(field, "").strip():
            problems.append(f"{field} is empty")

    category = row.get("category", "").strip()
    if category not in CATEGORIES:
        problems.append(
            f"category {category!r} is not one of: {', '.join(CATEGORIES)}"
        )

    if not is_one_of(row.get("format", ""), FORMAT_VALUES):
        problems.append(f"format {row.get('format', '')!r} is not pdf or html")

    status_columns = {
        "permission_status": PERMISSION_VALUES,
        "document_status": DOCUMENT_STATUS_VALUES,
        "validation_status": VALIDATION_VALUES,
        "approval_status": APPROVAL_VALUES,
    }
    for column, allowed in status_columns.items():
        value = row.get(column, "").strip()
        if value and not is_one_of(value, allowed):
            problems.append(f"{column} {value!r} is not an allowed value")

    document_id = row.get("document_id", "").strip()
    for field in DATE_FIELDS:
        try:
            valid_date(row.get(field, ""), field, document_id)
        except ValueError:
            problems.append(f"{field} {row.get(field)!r} is not YYYY-MM-DD")

    return problems


def gate(row: dict[str, str]) -> tuple[str, str]:
    """Decide from the register row alone if a document may be ingested.

    Returns (label, reason). An empty label means: go ahead and extract.
    """
    document_status = same_text(row.get("document_status", ""))
    validation = same_text(row.get("validation_status", ""))
    approval = same_text(row.get("approval_status", ""))
    permission = row.get("permission_status", "").strip()

    if document_status == "rejected":
        return SKIPPED, "document_status is 'rejected'"

    if approval == "rejected":
        return SKIPPED, "approval_status is 'rejected'"

    if not is_one_of(permission, INDEXABLE_PERMISSIONS):
        return SKIPPED, (
            f"permission_status is {permission or 'blank'!r}; only "
            f"{', '.join(INDEXABLE_PERMISSIONS)} may be indexed"
        )

    problems = register_problems(row)
    if problems:
        return NEEDS_REVIEW, "; ".join(problems)

    if not is_one_of(document_status, ACCEPTED_DOCUMENT_STATUSES):
        return NEEDS_REVIEW, (
            "document_status must be accepted or accepted_after_ocr "
            f"(found {document_status or 'blank'!r})"
        )

    if validation != "validated":
        return NEEDS_REVIEW, (
            f"validation_status must be 'validated' "
            f"(found {validation or 'blank'!r})"
        )

    if approval != "approved":
        return NEEDS_REVIEW, (
            f"approval_status must be 'approved' (found {approval or 'blank'!r})"
        )

    return "", ""


def find_html(row: dict[str, str]) -> Path:
    """The saved copy of a web page (local_path). We never fetch it live: a
    live page can change or block us, and then two runs would differ."""
    local_path = row.get("local_path", "").strip()
    if not local_path:
        raise ValueError("Save the web page as .html and set local_path.")

    path = (ROOT / local_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Registered local_path not found: {path}")
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError(f"Expected a saved .html file, got {path.name}")
    return path


def find_pdf(row: dict[str, str]) -> Path:
    """Find a registered PDF using its explicit local_path or title."""
    local_path = row.get("local_path", "").strip()

    if local_path:
        path = (ROOT / local_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Registered local_path not found: {path}"
            )

        return path

    title = row["document_title"].strip().lower()
    candidates = list(RAW_DIR.rglob("*.pdf"))

    matches = [
        path for path in candidates
        if path.stem.lower() == title
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"{row['document_id']}: could not uniquely match PDF title "
            f"{title!r}. Add a local_path column to the register."
        )

    return matches[0]


def split_words(text: str) -> list[str]:
    """Cut text into windows of MAX_WORDS words with OVERLAP_WORDS overlap.

    If the last window has fewer than MIN_LAST_WORDS words (the overlap words
    count too), it is joined to the window before it instead of becoming a
    tiny chunk of its own. A text shorter than one window is one chunk.
    """
    words = text.split()
    step = MAX_WORDS - OVERLAP_WORDS

    starts = [0]
    while starts[-1] + MAX_WORDS < len(words):
        starts.append(starts[-1] + step)

    pieces = [words[start:start + MAX_WORDS] for start in starts]
    if len(pieces) > 1 and len(pieces[-1]) < MIN_LAST_WORDS:
        pieces.pop()
        pieces[-1] = words[starts[-2]:]

    return [" ".join(piece) for piece in pieces if piece]


def make_chunk(
    row: dict[str, str],
    text: str,
    chunk_number: int,
    *,
    page: int | None = None,
    section: str = "",
    source_format: str,
    extraction_method: str = "native_text",
    validation_status: str | None = None,
    content_type: str = "text",
) -> dict[str, Any]:

    # Counted per page (DOC-012-p3-c001), so new text on page 1 never
    # renumbers the chunks of page 3.
    document_id = row["document_id"].strip()
    location = f"p{page}" if page else "web"
    chunk_id = f"{document_id}-{location}-c{chunk_number:03d}"

    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "text": clean_lines(text),
        "title": row["document_title"].strip(),
        "publisher": row["publisher"].strip(),
        "source_url": row["source_url"].strip(),
        "institution": row["institution"].strip(),
        "page": page,
        "section": section,
        "category": row.get("category", "").strip(),
        "publication_date": valid_date(
            row.get("publication_date", ""),
            "publication_date",
            document_id,
        ),
        "effective_date": valid_date(
            row.get("effective_date", ""),
            "effective_date",
            document_id,
        ),
        "collection_date": valid_date(
            row["collection_date"],
            "collection_date",
            document_id,
        ),
        "format": source_format,
        "version": row.get("version", "").strip(),
        "extraction_method": extraction_method,
        "extraction_status": "extracted",
        "content_type": content_type,
        "validation_status": (
            validation_status
            or row.get("validation_status", "pending_review").strip()
            or "pending_review"
        ),
        "approval_status": (
            row.get("approval_status", "pending").strip() or "pending"
        ),
    }


def table_rows(table: Any) -> list[list[str]]:
    """The cells of one table, row by row, without empty rows."""
    rows = []
    for row in table.extract():
        # A "|" inside a cell would look like a new column.
        cells = [clean_text(str(cell or "")).replace("|", "/") for cell in row]
        if any(cells):
            rows.append(cells)
    return rows


def table_line(cells: list[str]) -> str:
    """One table row on one line, cells separated by " | " (like CSV)."""
    return " | ".join(cells)


def header_size(rows: list[list[str]]) -> int:
    """How many rows at the top of a table are its header.

    Bank tariffs number their rows (1, 2, 3 ...). Everything above the first
    numbered row is the header: often a title row plus the column names.
    At most 3 rows. A table without numbered rows has a one-row header.
    A table that starts with a numbered row has no header (0): it usually
    goes on from the page before, so its first row is data.
    Check the header in --preview when validating.
    """
    for index, row in enumerate(rows[:4]):
        if row[0].strip().rstrip(".").isdigit():
            return index
    return 1


def table_pieces(rows: list[list[str]]) -> list[str]:
    """Turn a table into text pieces: header row first, one row per line.

    S03 Step 1: tables are kept as rows (Markdown or CSV), not flattened into
    word soup. We use the CSV style without extra "|" or "---" marks, because
    the search's check_chunks() counts those marks as non-words.
    Lab 8 Part 4 ("search small, send big"): a whole table is one unit.
    A long table is split only between rows, and every piece repeats the
    header, so a row is never cut in half (a cut row is a chunking failure).
    """
    if not rows:
        return []

    size = header_size(rows)
    header = [table_line(row) for row in rows[:size]]  # empty if no header
    header_words = sum(len(cell.split()) for row in rows[:size] for cell in row)

    pieces = []
    current: list[str] = []
    words = header_words
    for row in rows[size:]:
        row_words = sum(len(cell.split()) for cell in row)
        if current and words + row_words > TABLE_MAX_WORDS:
            pieces.append("\n".join(header + current))
            current = []
            words = header_words
        current.append(table_line(row))
        words += row_words

    pieces.append("\n".join(header + current))
    return pieces


def split_page(
    page: Any, text: str, page_number: int, warnings: list[str]
) -> tuple[str, list[str]]:
    """Separate one page into normal text and table pieces.

    The words inside a table area are taken out of the normal text, so each
    table appears once, as its own chunk (before, every table appeared twice).
    S03 failure stages: a table read wrongly here is a "parsing" failure, so
    always read the parsed table next to the PDF before approving a document.
    """
    try:
        tables = page.find_tables().tables
    except Exception as exc:
        warnings.append(f"Page {page_number} table extraction failed: {exc}")
        return text, []

    if not tables:
        return text, []

    areas = [fitz.Rect(table.bbox) for table in tables]
    outside = []
    for block in page.get_text("blocks", sort=True):
        x0, y0, x1, y1, block_text = block[:5]
        centre = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if not any(centre in area for area in areas):
            outside.append(block_text)

    pieces = []
    for table in tables:
        pieces.extend(table_pieces(table_rows(table)))
    return clean_text(" ".join(outside)), pieces


def ocr_page(page: Any) -> str:
    """Read the text of one scanned page with Tesseract OCR.

    The Tesseract program is installed separately (see README). If it is not
    on the PATH, set TESSERACT_CMD in .env to its full path.
    """
    import pytesseract
    from PIL import Image

    command = os.environ.get("TESSERACT_CMD", "").strip()
    if command:
        pytesseract.pytesseract.tesseract_cmd = command

    # Render the page at twice the normal size: OCR reads small print better.
    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return clean_text(pytesseract.image_to_string(image, lang="eng"))


def remove_old_font_text(page: Any) -> bool:
    """Remove old-font Sinhala text from a page. True if there was any.

    Only the page in memory changes, never the PDF file. It runs before
    reading text and tables, so both are clean.
    """
    found = False
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):  # a picture block has no lines
            for span in line["spans"]:
                if span["font"].startswith(OLD_SINHALA_FONTS):
                    # Mark a thin strip through the middle of the words: the
                    # full box can touch English words on the next line.
                    x0, y0, x1, y1 = span["bbox"]
                    middle = (y0 + y1) / 2
                    strip = fitz.Rect(x0, middle - 0.5, x1, middle + 0.5)
                    page.add_redact_annot(strip, fill=False)
                    found = True

    if found:
        # Remove the marked text only; keep pictures and table lines.
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
        )
    return found


def read_page_text(
    page: Any, page_number: int, warnings: list[str]
) -> tuple[str, str]:
    """Read one page. Returns (text, extraction method).

    S03 Step 1: a scanned page has no text layer, or only a few words, so read
    it with OCR (Tesseract). A page that is still empty (blank page, logo
    only) gives "" and a warning; it never fails the document.
    """
    text = clean_text(page.get_text("text"))
    word_count = len(text.split())
    if word_count >= OCR_BELOW_WORDS:
        return text, "native_text"

    try:
        ocr_text = ocr_page(page)
    except Exception as exc:
        if text:
            warnings.append(
                f"Page {page_number}: only {word_count} words and OCR failed "
                f"({exc}); the text layer is kept."
            )
        else:
            warnings.append(
                f"Page {page_number}: no text layer and OCR failed "
                f"({exc}); page skipped."
            )
        return text, "native_text"

    extra_words = len(ocr_text.split()) - word_count
    if (ocr_text and not text) or extra_words >= OCR_EXTRA_WORDS:
        warnings.append(
            f"Page {page_number}: read with OCR; compare it with the PDF."
        )
        return ocr_text, "tesseract_ocr"

    if not text:
        warnings.append(
            f"Page {page_number}: no text (blank or image only); page skipped."
        )
    return text, "native_text"


def extract_pdf(
    row: dict[str, str],
) -> tuple[list[dict[str, Any]], str, list[str]]:

    path = find_pdf(row)

    if path.stat().st_size == 0:
        raise ValueError("PDF file is empty.")

    if path.read_bytes()[:5] != b"%PDF-":
        raise ValueError("File does not have a valid PDF signature.")

    digest = sha256_file(path)

    with fitz.open(path) as document:

        if document.is_encrypted:
            raise ValueError("Encrypted PDF requires review.")

        if document.page_count == 0:
            raise ValueError("PDF contains no pages.")

        result = []
        warnings = []

        for page_index, page in enumerate(document):

            page_number = page_index + 1
            chunk_number = 0  # chunk ids restart on every page
            if remove_old_font_text(page):
                warnings.append(
                    f"Page {page_number}: old-font Sinhala text skipped."
                )
            text, extraction_method = read_page_text(page, page_number, warnings)
            if not text:
                continue

            if text.count("\ufffd") > 2:
                raise ValueError(
                    f"Page {page_number} contains replacement characters."
                )

            # OCR text has no table structure; only native pages are searched.
            table_texts: list[str] = []
            if extraction_method == "native_text":
                text, table_texts = split_page(page, text, page_number, warnings)

            for piece in split_words(text):
                chunk_number += 1
                result.append(
                    make_chunk(
                        row,
                        piece,
                        chunk_number,
                        page=page_number,
                        source_format="pdf",
                        extraction_method=extraction_method,
                    )
                )

            for piece in table_texts:
                chunk_number += 1
                result.append(
                    make_chunk(
                        row,
                        piece,
                        chunk_number,
                        page=page_number,
                        source_format="pdf",
                        extraction_method=extraction_method,
                        content_type="table",
                    )
                )

        if not result:
            raise ValueError("No text found on any page.")

        return result, digest, warnings


def html_table_rows(table: Any) -> list[list[str]]:
    """The cells of an HTML <table>, row by row, without empty rows."""
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            clean_text(cell.get_text(" ", strip=True)).replace("|", "/")
            for cell in tr.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)
    return rows


def extract_html(
    row: dict[str, str],
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Read a saved web page: text grouped under its headings, plus tables."""
    path = find_html(row)
    content = path.read_bytes()
    soup = BeautifulSoup(content, "html.parser")

    for element in soup(
        ["script", "style", "nav", "footer", "header", "noscript", "form"]
    ):
        element.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup

    # (section heading, text of all its paragraphs) or (heading, table rows)
    sections: list[tuple[str, list[str]]] = []
    tables: list[tuple[str, list[list[str]]]] = []
    heading = clean_text(soup.title.get_text(" ")) if soup.title else ""
    paragraphs: list[str] = []

    for element in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        # Text inside a table or a nested list item is read with its parent.
        if element.name != "table" and element.find_parent(["table", "li"]):
            continue

        if element.name == "table":
            tables.append((heading, html_table_rows(element)))
            continue

        text = clean_text(element.get_text(" ", strip=True))
        if not text:
            continue

        if element.name in ("h1", "h2", "h3", "h4"):
            sections.append((heading, paragraphs))
            heading, paragraphs = text, []
        else:
            paragraphs.append(text)
    sections.append((heading, paragraphs))

    result = []
    chunk_number = 0
    for section, texts in sections:
        # Short paragraphs under one heading are joined before cutting, so a
        # page with many small <p> gives a few full chunks, not many tiny ones.
        for piece in split_words(" ".join(texts)):
            chunk_number += 1
            result.append(make_chunk(row, piece, chunk_number, section=section,
                                     source_format="html"))

    for section, rows in tables:
        for piece in table_pieces(rows):
            chunk_number += 1
            result.append(make_chunk(row, piece, chunk_number, section=section,
                                     source_format="html", content_type="table"))

    if not result:
        raise ValueError("No usable text found in HTML page.")

    return result, sha256_bytes(content), []


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn approved register documents into chunks.jsonl."
    )
    parser.add_argument("--register", type=Path, default=REGISTER,
                        help="source register CSV")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE,
                        help="chunk file to write (JSON Lines)")
    parser.add_argument("--report", type=Path, default=REPORT_FILE,
                        help="text report to write")
    parser.add_argument("--check-register", action="store_true",
                        help="only list register problems; ingest nothing")
    parser.add_argument("--preview", metavar="DOC_ID",
                        help="print the parsed chunks of one document, even "
                             "if it is not approved; write nothing")
    return parser.parse_args(argv)


def preview(rows: list[dict[str, str]], document_id: str) -> int:
    """Print what ingest would make of one document, without writing files.

    S03: "Always read the parsed text before indexing." Compare this output
    with the PDF (tables especially) before setting validation_status.
    """
    row = next(
        (r for r in rows if r["document_id"].strip() == document_id), None
    )
    if row is None:
        print(f"{document_id} is not in the register.")
        return 1

    try:
        if same_text(row["format"]) == "html":
            chunks, _, warnings = extract_html(row)
        else:
            chunks, _, warnings = extract_pdf(row)
    except Exception as exc:
        print(f"FAILED {document_id}: {exc}")
        return 1

    for warning in warnings:
        print(f"WARNING {document_id}: {warning}")
    for chunk in chunks:
        where = f"page {chunk['page']}" if chunk["page"] else chunk["section"]
        words = len(chunk["text"].split())
        print(f"\n=== {chunk['chunk_id']} | {where} | "
              f"{chunk['content_type']} | {words} words")
        print(chunk["text"])
    print(f"\n{len(chunks)} chunks. Nothing was written.")
    return 0


def check_register(rows: list[dict[str, str]]) -> int:
    """Print every register problem and what the gate would do. Ingest nothing.

    Returns 0 when no row has a problem, otherwise 1.
    """
    rows_with_problems = 0
    ready = 0

    for row in rows:
        document_id = row.get("document_id", "").strip()
        label, reason = gate(row)
        problems = register_problems(row)

        if label:
            print(f"{document_id}: {label} - {reason}")
        else:
            ready += 1
            print(f"{document_id}: READY")

        # A NEEDS_REVIEW reason already lists the problems; don't repeat them.
        if problems and label != NEEDS_REVIEW:
            for problem in problems:
                print(f"    - {problem}")

        if problems:
            rows_with_problems += 1

    institutions = Counter(row.get("institution", "").strip() for row in rows)
    print("\nInstitutions (each bank must be spelled one way only):")
    for name, count in sorted(institutions.items()):
        print(f"    {count:3d}  {name or '(empty)'}")

    print(
        f"\n{len(rows)} rows: {ready} ready to ingest, "
        f"{rows_with_problems} with problems."
    )
    return 1 if rows_with_problems else 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")  # for TESSERACT_CMD; .env is never committed
    args = parse_args(argv)
    rows = read_register(args.register)

    if args.check_register:
        return check_register(rows)

    if args.preview:
        return preview(rows, args.preview)

    print("Serendib document ingestion")
    print(f"Register: {args.register}")

    accepted_chunks = []
    report = []
    counts: Counter[str] = Counter()

    seen_hashes: dict[str, str] = {}
    seen_chunk_ids: set[str] = set()

    def note(label: str, document_id: str, reason: str) -> None:
        report.append(f"{label} {document_id}: {reason}")
        counts[label] += 1

    for row in rows:
        document_id = row["document_id"].strip()

        # 1. The register decides first; nothing is read for a blocked row.
        label, reason = gate(row)
        if label:
            note(label, document_id, reason)
            continue

        # 2. Read the file. Any error here is a real failure.
        try:
            fmt = same_text(row["format"])
            if fmt == "pdf":
                chunks, digest, warnings = extract_pdf(row)
            else:
                chunks, digest, warnings = extract_html(row)
        except Exception as exc:
            note(FAILED, document_id, str(exc))
            continue

        for warning in warnings:
            report.append(f"WARNING {document_id}: {warning}")

        # 3. Checks that need the extracted text.
        ocr_pages = sorted({
            chunk["page"] for chunk in chunks
            if chunk["extraction_method"] == "tesseract_ocr"
        })
        if ocr_pages and same_text(row["document_status"]) != "accepted_after_ocr":
            note(NEEDS_REVIEW, document_id, (
                f"OCR was used on page(s) {ocr_pages}. Compare the OCR text "
                "with the PDF, then set document_status to accepted_after_ocr."
            ))
            continue

        if digest in seen_hashes:
            note(NEEDS_REVIEW, document_id, (
                f"exact duplicate of {seen_hashes[digest]}; keep one version "
                "and reject the other in the register"
            ))
            continue

        repeated = [c["chunk_id"] for c in chunks if c["chunk_id"] in seen_chunk_ids]
        if repeated:
            note(FAILED, document_id, f"duplicate chunk id {repeated[0]}")
            continue

        seen_hashes[digest] = document_id
        seen_chunk_ids.update(chunk["chunk_id"] for chunk in chunks)
        accepted_chunks.extend(chunks)
        note(ACCEPTED, document_id, f"{len(chunks)} chunks, {fmt}")

    report.append("")
    report.append(
        f"Documents: {len(rows)} | accepted {counts[ACCEPTED]} | "
        f"skipped {counts[SKIPPED]} | needs review {counts[NEEDS_REVIEW]} | "
        f"failed {counts[FAILED]}"
    )

    if accepted_chunks:
        write_chunk_file(args.output, accepted_chunks)
        report.append(f"Chunks written: {len(accepted_chunks)} to {args.output}")
    else:
        # A bad run (for example the night before the demo) must never wipe
        # the chunks the search index was built from.
        report.append(
            f"No document was accepted, so {args.output} was NOT changed."
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n".join(report))
    print(f"Report saved to: {args.report}")

    # Exit code 1 tells the caller that something broke. The good documents
    # are still written above.
    if counts[FAILED] or not accepted_chunks:
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"INGESTION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
