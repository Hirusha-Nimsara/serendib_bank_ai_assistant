import csv
import hashlib
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data/raw/serendib_documents"
REGISTER = ROOT / "data/source_register/source_register.csv"

BASE_FIELDS = [
    "document_id", "institution", "publisher", "document_title",
    "source_url", "publication_date", "effective_date", "collection_date",
    "format", "licence_or_terms", "permission_status", "notes",
    "local_path", "category", "document_status", "version",
]

INVENTORY_FIELDS = ["page_count", "file_size_bytes", "sha256"]
FIELDS = BASE_FIELDS + INVENTORY_FIELDS


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if not SOURCE_DIR.is_dir():
        print(f"ERROR: Source folder missing: {SOURCE_DIR}")
        return 1

    pdf_files = sorted(
        path for path in SOURCE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        print("ERROR: No PDF documents found.")
        return 1

    if not REGISTER.is_file():
        print(f"ERROR: Source register missing: {REGISTER}")
        return 1

    with REGISTER.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        old_fields = reader.fieldnames or []

        missing = set(BASE_FIELDS) - set(old_fields)
        if missing:
            print("ERROR: Source register missing columns: " +
                  ", ".join(sorted(missing)))
            return 1

        existing_rows = list(reader)

    existing = {}
    for row in existing_rows:
        doc_id = (row.get("document_id") or "").strip()
        if not doc_id or doc_id in existing:
            print(f"ERROR: Blank or duplicate document ID: {doc_id}")
            return 1
        existing[doc_id] = {field: row.get(field, "") or "" for field in FIELDS}

    used_ids = set(existing)
    next_number = 1
    inventory = []
    failures = []

    for path in pdf_files:
        relative_path = path.relative_to(ROOT).as_posix()

        try:
            with pymupdf.open(path) as document:
                page_count = len(document)
                title = (document.metadata or {}).get("title") or path.stem

            if page_count < 1:
                raise ValueError("PDF contains no pages.")

            digest = sha256_file(path)

            matching = next(
                (
                    row for row in existing.values()
                    if row.get("local_path", "").replace("\\", "/")
                    == relative_path
                ),
                None,
            )

            if matching:
                row = matching.copy()
                row["page_count"] = str(page_count)
                row["file_size_bytes"] = str(path.stat().st_size)
                row["sha256"] = digest
                if not row["document_title"]:
                    row["document_title"] = title
            else:
                while f"DOC-{next_number:03d}" in used_ids:
                    next_number += 1

                document_id = f"DOC-{next_number:03d}"
                used_ids.add(document_id)
                next_number += 1

                duplicate = next(
                    (
                        old for old in existing.values()
                        if old.get("sha256") == digest and digest
                    ),
                    None,
                )

                notes = (
    f"Potential duplicate of {duplicate['document_id']}; "
    "manual version review required."
    if duplicate
    else (
        "Inventory generated; source and reuse rights "
        "require verification."
    )
)

                row = {
                    "document_id": document_id,
                    "institution": "",
                    "publisher": "",
                    "document_title": title,
                    "source_url": "",
                    "publication_date": "",
                    "effective_date": "",
                    "collection_date": "",
                    "format": "PDF",
                    "licence_or_terms": "Not yet verified",
                    "permission_status": "Pending verification",
                    "notes": notes,
                    "local_path": relative_path,
                    "category": "",
                    "document_status": "Pending verification",
                    "version": "",
                    "page_count": str(page_count),
                    "file_size_bytes": str(path.stat().st_size),
                    "sha256": digest,
                }

            inventory.append(row)
            print(f"SUCCESS: {row['document_id']} - {path.name}")

        except Exception as error:
            failures.append(path.name)
            print(f"ERROR: {path.name}: {error}")

    if not inventory:
        print("ERROR: No documents successfully inventoried.")
        return 1

    combined = dict(existing)
    for row in inventory:
        combined[row["document_id"]] = row

    temporary = REGISTER.with_suffix(".csv.tmp")

    try:
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(combined.values())

        temporary.replace(REGISTER)

    except OSError as error:
        print(f"ERROR: Could not update source register: {error}")
        return 1

    total_pages = sum(int(row["page_count"]) for row in inventory)

    print("\nINVENTORY SUMMARY")
    print(f"Documents inventoried: {len(inventory)}")
    print(f"Total pages: {total_pages}")
    print(f"Failed documents: {len(failures)}")
    print(f"Source register updated: {REGISTER}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())