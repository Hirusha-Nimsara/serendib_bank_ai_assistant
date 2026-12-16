# Document Ingestion, Quality and Provenance

## Status

This document defines the planned ingestion pipeline. The repository currently has source-register planning material, but a complete PDF/web ingestion and validation pipeline has not yet been verified. Do not claim the R1 corpus target is met until the register and ingestion evidence show it.

## Source approval and identity

For every source, record:
- Stable document ID and exact title.
- Original publisher/institution and canonical URL.
- Format, file size and page count (where applicable).
- Publication date, effective-from/effective-to dates when stated, and collection date.
- Licence, reuse permission or applicable website terms, with a review note.
- Version or revision identifier and document status.

CBSL, Commercial Bank and People's Bank material is reference material from those institutions. Never label it as Serendib Bank policy. If sources conflict, identify the publisher and applicable date/version and explain the conflict; do not silently choose a value.

## Ingestion stages

1. Allowlisted acquisition: collect only approved public sources; record URL and collection date; respect terms and reasonable request rates.
2. File validation: check actual file type, size, page count, readability, encryption and corruption. Do not trust the extension alone.
3. Duplicate detection: compute SHA-256 for exact-byte duplicates and use canonical source/version metadata to identify likely revised or republished copies. Do not discard a new version as a duplicate.
4. Text extraction: use a suitable parser such as PyMuPDF for PDFs and an HTML parser for web pages. Preserve page boundaries and headings.
5. OCR fallback: detect image-only/scanned pages. Use Tesseract OCR when permitted and available; record which pages required OCR and that OCR may contain errors.
6. Extraction validation: check empty pages, missing page coverage, abnormal character ratios, replacement characters, unexpected page order and extraction failures.
7. Table validation: preserve table row/column relationships. For banking fees and rate tables, compare extracted values and headings with the original page. Flag uncertain rows for manual review; never silently guess a number.
8. Metadata normalization: normalize dates, currencies, units, institution names and document identifiers while preserving the original text and values.
9. Chunking: split by logical headings/sections with a tested size and overlap. Keep short fee tables and their headings together where possible. Store chunk IDs and exact page/section provenance.
   What the ingest script does now: text is cut into 150-word windows with a 30-word overlap, and a last piece under 60 words is joined to the one before (S03 Step 2, Lab 7 Part 1). Each table is its own chunk with its header row, one row per line, and a long table is split only between rows (Lab 8 Part 4). Chunk IDs are counted per page (`DOC-012-p3-c001`). Web pages are read from the saved copy in `local_path`, never fetched live, with paragraphs grouped under their heading and web tables kept.
10. Approval gate: only validated and approved content enters BM25, dense/vector indexes and the knowledge graph. Quarantined content must not be searchable by the assistant.
11. Index/version management: record the source corpus version used to build each index; rebuild or invalidate indexes and caches when approved content changes.

## Document status

Use explicit statuses:
- accepted: readable and validated.
- accepted_after_ocr: OCR used and reviewed to the required quality.
- needs_review: uncertain extraction, table values, metadata or licence status.
- rejected: corrupt, unsupported, encrypted without permission, unsafe or unusable, with a reason.

Only accepted content is indexed. The team should keep a review record for needs_review and rejected files.

The ingest script enforces this gate from the source register: a document is
indexed only when `permission_status` is indexable, `document_status` is
`accepted` or `accepted_after_ocr`, `validation_status` is `validated`,
`approval_status` is `approved`, and title, publisher, source URL, institution
and category are filled in. All allowed values and a checklist per row are in
`data/source_register/README.md`. Check the register without ingesting:
`python scripts/ingest_documents.py --check-register`.

## Chunk metadata contract

Each chunk should retain at least:
- document_id, chunk_id, title and original publisher.
- Canonical source URL and source format.
- Page number and/or section heading.
- Publication/effective date and collection date.
- Version identifier and corpus/index version.
- Extraction method (native text or OCR) and validation status.

The same provenance must be preserved when content is copied into vector search, BM25 results, knowledge-graph triples and generated citations.

## Retrieval and knowledge-graph rules

- Apply metadata filters for institution, product/category and effective date where relevant.
- Keep the publisher identity visible in answers and citations.
- Do not merge facts from different institutions as if they belong to one bank.
- Store provenance links for graph facts and make runtime SPARQL results traceable to source documents.
- When two documents conflict, consider issuer authority, document type, effective date and applicability. If the conflict cannot be resolved from evidence, state it and ask for review or refuse.

## Quality assurance before bulk ingestion

Build a small fixture set covering:
- A normal text PDF.
- A scanned PDF.
- A PDF containing a fee/rate table.
- A PDF with missing or malformed metadata.
- A corrupt or encrypted PDF.
- An HTML source with tables and navigation text.
- Two copies of the same document and two different versions.

Manually compare extracted fee/rate values with their source pages. Keep the fixture set synthetic or public and permitted for repository use. Add automated tests for page coverage, metadata completeness, duplicate/version handling, OCR status, table extraction flags and citation page mapping.

## R1 evidence

To claim R1 completion, retain:
- A completed source register with at least two approved public sources.
- At least two formats.
- At least 150 pages or 100 documents in the final approved corpus.
- Reproducible ingestion command/script and output summary.
- Evidence that source/page/section/date metadata survives extraction and chunking.
- Licence/permission review notes and collection dates.

Until those checks are complete, report the corpus as in progress rather than claiming compliance.
