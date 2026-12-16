import csv

import pymupdf

from scripts import inventory_documents as inventory

OLD_HEADER = (
    inventory.BASE_FIELDS
    + inventory.INVENTORY_FIELDS
    + ["validation_status", "approval_status", "reviewer_notes"]
)


def make_pdf(path, text="Test page"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        document.save(path)


def write_register(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OLD_HEADER, restval="")
        writer.writeheader()
        writer.writerows(rows)


def read_register(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def use_temp_project(monkeypatch, tmp_path):
    """Point the script at a small project in tmp_path, not the real one."""
    source_dir = tmp_path / "data/raw/serendib_documents"
    register = tmp_path / "data/source_register/source_register.csv"
    monkeypatch.setattr(inventory, "ROOT", tmp_path)
    monkeypatch.setattr(inventory, "SOURCE_DIR", source_dir)
    monkeypatch.setattr(inventory, "REGISTER", register)
    return source_dir, register


def test_register_fields_keeps_unknown_columns_in_order():
    old = ["document_id", "validation_status", "approval_status"]

    fields = inventory.register_fields(old)

    assert fields[:3] == old
    assert set(inventory.FIELDS) <= set(fields)
    assert len(fields) == len(set(fields))


def test_register_fields_ignores_blank_header_from_trailing_comma():
    assert "" not in inventory.register_fields(["document_id", ""])


def test_inventory_keeps_extra_columns_and_their_values(monkeypatch, tmp_path):
    source_dir, register = use_temp_project(monkeypatch, tmp_path)
    make_pdf(source_dir / "known.pdf", "Known document")
    make_pdf(source_dir / "new.pdf", "New document")
    write_register(register, [{
        "document_id": "DOC-001",
        "document_title": "Known document",
        "local_path": "data/raw/serendib_documents/known.pdf",
        "validation_status": "validated",
        "approval_status": "approved",
    }])

    assert inventory.main() == 0

    header, rows = read_register(register)
    assert header == OLD_HEADER
    by_id = {row["document_id"]: row for row in rows}
    assert by_id["DOC-001"]["validation_status"] == "validated"
    assert by_id["DOC-001"]["approval_status"] == "approved"
    assert by_id["DOC-001"]["page_count"] == "1"
    assert len(by_id["DOC-001"]["sha256"]) == 64
    # A column the script does not know at all is kept too.
    assert "reviewer_notes" in header
    # The new PDF gets a row with the same columns, waiting for review.
    assert by_id["DOC-002"]["local_path"].endswith("new.pdf")
    assert by_id["DOC-002"]["document_status"] == "needs_review"
    assert by_id["DOC-002"]["validation_status"] == "pending_review"
    assert by_id["DOC-002"]["approval_status"] == "pending"


def test_inventory_adds_missing_review_columns(monkeypatch, tmp_path):
    source_dir, register = use_temp_project(monkeypatch, tmp_path)
    make_pdf(source_dir / "a.pdf")
    register.parent.mkdir(parents=True)
    with register.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerow(inventory.BASE_FIELDS)

    assert inventory.main() == 0

    header, rows = read_register(register)
    assert "validation_status" in header
    assert "approval_status" in header
    assert rows[0]["approval_status"] == "pending"


def test_inventory_twice_gives_the_same_register(monkeypatch, tmp_path):
    source_dir, register = use_temp_project(monkeypatch, tmp_path)
    make_pdf(source_dir / "a.pdf")
    write_register(register, [])

    assert inventory.main() == 0
    first = register.read_bytes()
    assert inventory.main() == 0

    assert register.read_bytes() == first
    assert first.startswith(b"\xef\xbb\xbf")  # BOM kept, like the committed file
    assert b"\r" not in first  # plain "\n" line ends, so git diff stays small
