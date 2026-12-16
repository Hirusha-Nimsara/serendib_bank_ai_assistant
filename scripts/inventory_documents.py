
import csv
import hashlib
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "raw" / "serendib_documents"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "document_inventory.csv"


def calculate_sha256(file_path):
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    if not SOURCE_DIR.exists():
        print(f"ERROR: Source folder not found: {SOURCE_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(SOURCE_DIR.rglob("*.pdf"))
    inventory = []

    for pdf_path in pdf_files:
        try:
            with pymupdf.open(pdf_path) as document:
                page_count = len(document)
                metadata = document.metadata or {}
                title = metadata.get("title") or pdf_path.stem

            inventory.append({
                "document_id": f"DOC-{len(inventory) + 1:03d}",
                "document_title": title,
                "filename": pdf_path.name,
                "local_path": str(pdf_path.relative_to(PROJECT_ROOT)),
                "format": "PDF",
                "page_count": page_count,
                "file_size_bytes": pdf_path.stat().st_size,
                "sha256": calculate_sha256(pdf_path),
                "status": "Pending verification",
            })

            print(f"SUCCESS: {pdf_path.name} ({page_count} pages)")

        except Exception as error:
            print(f"ERROR: {pdf_path.name}: {error}")

    fieldnames = [
        "document_id",
        "document_title",
        "filename",
        "local_path",
        "format",
        "page_count",
        "file_size_bytes",
        "sha256",
        "status",
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(inventory)

    total_pages = sum(item["page_count"] for item in inventory)

    print("\n========== INVENTORY SUMMARY ==========")
    print(f"PDF files found: {len(pdf_files)}")
    print(f"Successfully inventoried: {len(inventory)}")
    print(f"Total pages: {total_pages}")
    print(f"Inventory saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()