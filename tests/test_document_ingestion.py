
import json

import pymupdf
import pytest

from scripts import ingest_documents as ingestion


def sample_row(**overrides):
    row = {
        "document_id": "DOC-TEST-001",
        "institution": "Test Bank",
        "publisher": "Test Publisher",
        "document_title": "Test Document",
        "source_url": "https://example.com/test.pdf",
        "collection_date": "2026-12-16",
        "publication_date": "",
        "effective_date": "",
        "format": "pdf",
        "licence_or_terms": "Test only",
        "permission_status": "Pending verification",
        "local_path": "",
        "category": "testing",
        "document_status": "pending",
        "approval_status": "pending",
        "validation_status": "pending_review",
        "version": "1",
    }
    row.update(overrides)
    return row


def test_split_words_creates_chunks_with_overlap():
    text = " ".join(f"word{i}" for i in range(300))

    chunks = ingestion.split_words(text)

    assert len(chunks) > 1
    assert len(chunks[0].split()) == 160
    assert chunks[0].split()[-35:] == chunks[1].split()[:35]


def test_split_words_handles_empty_text():
    assert ingestion.split_words("") == []


def test_make_chunk_does_not_auto_approve():
    chunk = ingestion.make_chunk(
        sample_row(),
        "Example extracted content",
        1,
        page=1,
        source_format="pdf",
    )

    assert chunk["extraction_status"] == "extracted"
    assert chunk["validation_status"] == "pending_review"
    assert chunk["approval_status"] == "pending"


def test_make_chunk_includes_required_metadata():
    chunk = ingestion.make_chunk(
        sample_row(),
        "Example content",
        1,
        page=2,
        source_format="pdf",
    )

    assert chunk["document_id"] == "DOC-TEST-001"
    assert chunk["page"] == 2
    assert chunk["format"] == "pdf"
    assert chunk["publisher"] == "Test Publisher"
    assert chunk["source_url"] == "https://example.com/test.pdf"


def test_extract_pdf_creates_chunks(tmp_path, monkeypatch):
    pdf_path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        "This is a sample banking document for extraction testing."
    )
    document.save(pdf_path)
    document.close()

    monkeypatch.setattr(
        ingestion,
        "find_pdf",
        lambda row: pdf_path,
    )

    chunks, digest, warnings = ingestion.extract_pdf(sample_row())

    assert chunks
    assert len(digest) == 64
    assert chunks[0]["format"] == "pdf"
    assert "sample banking document" in chunks[0]["text"]
    assert isinstance(warnings, list)


def test_extract_pdf_rejects_invalid_file(tmp_path, monkeypatch):
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_text("This is not a PDF.", encoding="utf-8")

    monkeypatch.setattr(
        ingestion,
        "find_pdf",
        lambda row: invalid_pdf,
    )

    with pytest.raises(ValueError, match="PDF signature"):
        ingestion.extract_pdf(sample_row())


def test_extract_pdf_reports_table_extraction_failure(
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "table.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Banking document with a table.")
    document.save(pdf_path)
    document.close()

    class BrokenTablePage:
        def __init__(self, original_page):
            self.original_page = original_page

        def get_text(self, kind):
            return self.original_page.get_text(kind)

        def find_tables(self):
            raise RuntimeError("Simulated table extraction failure")

    class BrokenTableDocument:
        def __init__(self, original_document):
            self.original_document = original_document
            self.page_count = original_document.page_count
            self.is_encrypted = original_document.is_encrypted

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.original_document.close()

        def __iter__(self):
            for page in self.original_document:
                yield BrokenTablePage(page)

    original_open = ingestion.pymupdf.open

    def mocked_open(path):
        return BrokenTableDocument(original_open(path))

    monkeypatch.setattr(ingestion.pymupdf, "open", mocked_open)
    monkeypatch.setattr(ingestion, "find_pdf", lambda row: pdf_path)

    chunks, digest, warnings = ingestion.extract_pdf(sample_row())

    assert chunks
    assert any("table extraction failed" in warning for warning in warnings)


def test_extract_html_creates_chunks(monkeypatch):
    class FakeResponse:
        content = (
            b"<html><body><h1>Banking</h1>"
            b"<p>Sample HTML content.</p></body></html>"
        )
        text = content.decode("utf-8")
        headers = {"Content-Type": "text/html"}

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        ingestion.SESSION,
        "get",
        lambda *args, **kwargs: FakeResponse(),
    )

    chunks, digest, warnings = ingestion.extract_html(
        sample_row(
            format="html",
            source_url="https://example.com/banking",
        )
    )

    assert chunks
    assert chunks[0]["format"] == "html"
    assert len(digest) == 64
    assert isinstance(warnings, list)


def test_extract_html_rejects_non_html_content(monkeypatch):
    class FakeResponse:
        content = b"PDF content"
        text = "PDF content"
        headers = {"Content-Type": "application/pdf"}

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        ingestion.SESSION,
        "get",
        lambda *args, **kwargs: FakeResponse(),
    )

    with pytest.raises(ValueError, match="Expected HTML"):
        ingestion.extract_html(
            sample_row(
                format="html",
                source_url="https://example.com/document",
            )
        )


def test_sha256_duplicate_detection():
    first = ingestion.sha256_bytes(b"same document")
    second = ingestion.sha256_bytes(b"same document")
    different = ingestion.sha256_bytes(b"different document")

    assert first == second
    assert first != different


def test_read_register_rejects_duplicate_ids(tmp_path, monkeypatch):
    register = tmp_path / "source_register.csv"

    headers = list(sample_row().keys())

    with register.open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()

        row = sample_row()
        writer.writerow(row)
        writer.writerow(row)

    monkeypatch.setattr(ingestion, "REGISTER", register)

    with pytest.raises(ValueError, match="Duplicate document_id"):
        ingestion.read_register()


def test_write_jsonl_creates_valid_json(tmp_path):
    output = tmp_path / "chunks.jsonl"

    chunk = {
        "document_id": "DOC-TEST-001",
        "text": "Test content",
    }

    ingestion.write_jsonl(output, [chunk])

    with output.open(encoding="utf-8") as handle:
        saved = json.loads(handle.readline())

    assert saved == chunk


def test_empty_inventory_is_not_success(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "REGISTER", tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError):
        ingestion.read_register()