
"""Ingest PDF and HTML documents into JSONL chunks.

Run from the repository root:
    python scripts/ingest_documents.py

Only documents with reuse permission, accepted document status,
validated extraction, and explicit approval are indexed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
import requests
from bs4 import BeautifulSoup

fitz = pymupdf

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "data/source_register/source_register.csv"
RAW_DIR = ROOT / "data/raw"
OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_FILE = OUTPUT_DIR / "chunks.jsonl"
REPORT_FILE = OUTPUT_DIR / "ingestion_report.txt"

MAX_WORDS = 160
OVERLAP_WORDS = 35
TIMEOUT = 25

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

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "SerendibBankAcademicResearch/1.0 (document ingestion)"
})


def clean_text(value: str) -> str:
    """Normalize Unicode and remove excessive whitespace."""
    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("\x00", " ")
    return re.sub(r"\s+", " ", value).strip()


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


def read_register() -> list[dict[str, str]]:
    if not REGISTER.is_file():
        raise FileNotFoundError(f"Source register not found: {REGISTER}")

    with REGISTER.open(encoding="utf-8-sig", newline="") as handle:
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
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + MAX_WORDS, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - OVERLAP_WORDS

    return chunks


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
) -> dict[str, Any]:

    document_id = row["document_id"].strip()
    location = f"p{page}" if page else "web"
    chunk_id = f"{document_id}-{location}-c{chunk_number:03d}"

    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "text": clean_text(text),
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
        "validation_status": (
            validation_status
            or row.get("validation_status", "pending_review").strip()
            or "pending_review"
        ),
        "approval_status": (
            row.get("approval_status", "pending").strip() or "pending"
        ),
    }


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
        chunk_number = 0
        warnings = []

        for page_index, page in enumerate(document):

            page_number = page_index + 1
            text = clean_text(page.get_text("text"))

            extraction_method = "native_text"
            validation_status = (
                row.get("validation_status", "pending_review").strip()
                or "pending_review"
            )

            # OCR fallback for scanned PDF pages.
            if not text:
                try:
                    import pytesseract
                    from PIL import Image

                    tesseract_cmd = os.environ.get(
                        "TESSERACT_CMD", ""
                    )

                    if not tesseract_cmd:
                        default_tesseract = Path(
                            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
                        )

                        if default_tesseract.is_file():
                            tesseract_cmd = str(default_tesseract)

                    if tesseract_cmd:
                        pytesseract.pytesseract.tesseract_cmd = (
                            tesseract_cmd
                        )

                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False,
                    )

                    image = Image.frombytes(
                        "RGB",
                        (pix.width, pix.height),
                        pix.samples,
                    )

                    text = clean_text(
                        pytesseract.image_to_string(
                            image,
                            lang="eng",
                        )
                    )

                except Exception as exc:
                    raise ValueError(
                        f"Page {page_number} OCR failed: {exc}"
                    ) from exc

                if not text:
                    raise ValueError(
                        f"Page {page_number} has no extractable text "
                        "after OCR."
                    )

                extraction_method = "tesseract_ocr"
                validation_status = "needs_review"

            if text.count("\ufffd") > 2:
                raise ValueError(
                    f"Page {page_number} contains replacement characters."
                )

            # Extract tables and report failures without hiding them.
            try:
                tables = page.find_tables()

                for table in tables.tables:
                    rows = table.extract()

                    for table_row in rows:
                        values = [
                            clean_text(str(value or ""))
                            for value in table_row
                        ]

                        if any(values):
                            text += "\n" + " | ".join(values)

            except Exception as exc:
                warnings.append(
                    f"Page {page_number} table extraction failed: {exc}"
                )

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
                        validation_status=validation_status,
                    )
                )

        return result, digest, warnings


def extract_html(
    row: dict[str, str],
) -> tuple[list[dict[str, Any]], str, list[str]]:

    url = row["source_url"].strip()

    if not url.startswith(("https://", "http://")):
        raise ValueError("HTML source URL must use HTTP or HTTPS.")

    response = SESSION.get(url, timeout=TIMEOUT)
    response.raise_for_status()

    if "text/html" not in response.headers.get(
        "Content-Type", ""
    ).lower():
        raise ValueError("Expected HTML content.")

    soup = BeautifulSoup(response.text, "html.parser")

    for element in soup(
        ["script", "style", "nav", "footer", "header", "noscript", "form"]
    ):
        element.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup

    result = []
    chunk_number = 0
    warnings = []

    current_heading = (
        clean_text(soup.title.get_text(" "))
        if soup.title
        else ""
    )

    for element in main.find_all(["h1", "h2", "h3", "p", "li"]):

        text = clean_text(element.get_text(" ", strip=True))

        if not text:
            continue

        if element.name in ("h1", "h2", "h3"):
            current_heading = text
            continue

        for piece in split_words(text):
            chunk_number += 1

            result.append(
                make_chunk(
                    row,
                    piece,
                    chunk_number,
                    section=current_heading,
                    source_format="html",
                )
            )

    if not result:
        raise ValueError("No usable text found in HTML page.")

    digest = hashlib.sha256(response.content).hexdigest()

    return result, digest, warnings


def main() -> int:

    print("Serendib document ingestion")
    print(f"Repository: {ROOT}")

    rows = read_register()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    accepted_chunks = []
    report = []

    seen_hashes: dict[str, str] = {}
    seen_chunk_ids: set[str] = set()

    for row in rows:

        document_id = row["document_id"].strip()
        permission = row["permission_status"].strip().lower()
        status = row.get("document_status", "").strip().lower()

        if permission != "reuse permitted":
            report.append(
                f"SKIPPED {document_id}: permission status is "
                f"{row['permission_status']!r}."
            )
            continue

        if status != "accepted":
            report.append(
                f"SKIPPED {document_id}: document_status must be "
                f"'accepted'; found {status or 'blank'}."
            )
            continue

        try:
            fmt = row["format"].strip().lower()

            if fmt == "pdf":
                chunks, digest, warnings = extract_pdf(row)

            elif fmt in ("html", "web"):
                chunks, digest, warnings = extract_html(row)

            else:
                raise ValueError(f"Unsupported format: {fmt!r}")

            for warning in warnings:
                report.append(
                    f"WARNING {document_id}: {warning}"
                )

            if digest in seen_hashes:
                raise ValueError(
                    f"Exact duplicate of {seen_hashes[digest]}; "
                    "review document version before indexing."
                )

            for chunk in chunks:
                if chunk["chunk_id"] in seen_chunk_ids:
                    raise ValueError(
                        f"Duplicate chunk ID: {chunk['chunk_id']}"
                    )

            # Extraction alone never grants approval to index.
            register_validation = (
                row.get("validation_status", "").strip().lower()
            )
            register_approval = (
                row.get("approval_status", "").strip().lower()
            )

            if (
                register_validation not in ("validated", "accepted")
                or register_approval not in ("approved", "accepted")
            ):
                report.append(
                    f"NEEDS_REVIEW {document_id}: extraction completed, "
                    "but validation_status must be 'validated' and "
                    "approval_status must be 'approved' before indexing."
                )
                continue

            if any(
                chunk["validation_status"].strip().lower()
                not in ("validated", "accepted")
                for chunk in chunks
            ):
                report.append(
                    f"NEEDS_REVIEW {document_id}: one or more chunks "
                    "still require validation."
                )
                continue

            if any(
                chunk["approval_status"].strip().lower()
                not in ("approved", "accepted")
                for chunk in chunks
            ):
                report.append(
                    f"NEEDS_REVIEW {document_id}: one or more chunks "
                    "are not approved."
                )
                continue

            for chunk in chunks:
                seen_chunk_ids.add(chunk["chunk_id"])

            seen_hashes[digest] = document_id
            accepted_chunks.extend(chunks)

            report.append(
                f"ACCEPTED {document_id}: {len(chunks)} chunks, "
                f"{row['format']}."
            )

        except Exception as exc:
            report.append(
                f"NEEDS_REVIEW {document_id}: {exc}"
            )

    # Write only explicitly approved and validated content.
    temporary_file = OUTPUT_FILE.with_suffix(".jsonl.tmp")

    write_jsonl(temporary_file, accepted_chunks)
    temporary_file.replace(OUTPUT_FILE)

    report.append("")
    report.append(f"Total registered documents: {len(rows)}")
    report.append(f"Approved chunks written: {len(accepted_chunks)}")
    report.append(f"Output: {OUTPUT_FILE.relative_to(ROOT)}")
    report.append(
        "Note: scanned PDFs, uncertain tables and unresolved metadata "
        "require manual review."
    )

    REPORT_FILE.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print("\n".join(report))
    print(f"\nReport saved to: {REPORT_FILE.relative_to(ROOT)}")

    return 0 if accepted_chunks else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"INGESTION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
