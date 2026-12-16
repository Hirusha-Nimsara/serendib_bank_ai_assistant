# Public Document Source Register

This directory tracks public banking and regulatory sources considered for the
Serendib Bank AI Assistant project.

## Files

### `source_candidates.csv`

Records candidate sources identified for possible collection.

- Includes official document indexes, download libraries, individual PDF links
  and relevant public web pages.
- `candidate_id` uniquely identifies each candidate source.
- `review_date` records when the candidate source was reviewed or identified.
- `source_format` is provisional and must be verified by the Data Engineer.
- Publication and effective dates should remain blank until verified against
  the original source.
- Candidate entries do not count as collected documents.

### `source_register.csv`

Records individual documents actually collected and retained for the project.

Each collected document must have its own unique `document_id`.

Required metadata includes:

- Institution and publisher
- Document title and original source URL
- Publication date and effective date, where available
- Actual collection date
- Verified format (PDF, HTML or another supported format)
- Licence or reuse terms
- Permission status
- Relevant notes

Do not add a document to this register until it has actually been collected.
Never use a candidate review date as a document collection date.

## Allowed values (checked by the ingest script)

The ingest script reads only rows that pass every check below. Run
`python scripts/ingest_documents.py --check-register` to list every problem
without ingesting anything.

| Column | Allowed values | Notes |
| --- | --- | --- |
| `permission_status` | `Pending verification`, `Reuse permitted`, `Permission required`, `Reference only`, `Excluded` | Only `Reuse permitted` and `Reference only` are indexed (team decision 17 Dec 2026, to be confirmed with the lecturer at the 18 Dec demo). |
| `document_status` | `accepted`, `accepted_after_ocr`, `needs_review`, `rejected` | `accepted_after_ocr` only after the OCR text was compared with the PDF. |
| `validation_status` | `pending_review`, `validated`, `needs_review` | `validated` = someone read the parsed text and it matches the PDF. |
| `approval_status` | `pending`, `approved`, `rejected` | `approved` = the team agrees this document may be used. |
| `format` | `PDF`, `HTML` | Case does not matter. |
| `category` | `savings`, `fixed_deposit`, `credit_card`, `personal_loan`, `complaints`, `regulation` | Exactly these words (lower case, underscore). The search filter matches them exactly. |
| `publication_date`, `effective_date`, `collection_date` | `YYYY-MM-DD` or empty | Never guess a date. Leave it empty if the document does not say. |

`document_title`, `publisher`, `source_url` and `institution` must never be
empty for a document that will be ingested. Spell each institution one way
only, for example `Central Bank of Sri Lanka` (never `CBSL`). The
`--check-register` output lists every institution spelling so mistakes are
easy to see.

What the ingest report means:

- `ACCEPTED`: chunks were written.
- `SKIPPED`: the register says not to use it (permission, or `rejected`).
- `NEEDS_REVIEW`: a person must check or fill something first.
- `FAILED`: the script tried to read the file and something broke.

## Checklist for each row

1. Open the original file and the `source_url`. The file is the official one.
2. `document_title`: the real title printed on the document, not the file name.
3. `institution` (short name, one spelling) and `publisher` (as printed).
4. Dates: copy them from the document or leave them empty. `collection_date`
   is the day the file was downloaded.
5. `category`: one value from the list above.
6. `licence_or_terms` and `permission_status`: what the website's terms say.
7. Read the parsed text with
   `python scripts/ingest_documents.py --preview DOC-006` (it works before
   approval and writes nothing). Compare it with the PDF, especially fee and
   rate tables: every row whole, numbers right. Then set `validation_status`.
8. `document_status` and `approval_status` last, after steps 1 to 7.
9. Index pages, duplicates and outdated versions: `document_status = rejected`,
   with the reason in `notes`. Do not delete the row.

## Collection targets

The project requires:

- At least 150 pages OR at least 100 documents
- At least two public sources
- At least two formats, including PDF documents and web pages

Index pages and download-library pages help identify documents but must not be
counted as individual collected documents.

## Source and licensing rules

1. Prefer official publisher websites and preserve the original source URL.
2. Verify publication dates, effective dates and whether documents are current.
3. Check copyright, licence and reuse terms before redistributing collected files.
4. Do not assume that publicly accessible content is automatically licensed for
   unrestricted reuse.
5. Use the following permission statuses:
   - Pending verification
   - Reuse permitted
   - Permission required
   - Reference only
   - Excluded
6. Check for duplicate, superseded, withdrawn or outdated documents.
7. Do not collect confidential, restricted or real customer information.
8. Preserve the identity of the original institution and publisher.
9. Documents from other banks are external reference material only. Their
   products, rates, fees and terms must never be presented as Serendib Bank
   policies.

## Initial candidate sources

The initial candidates include:

- Central Bank of Sri Lanka (CBSL): banking directions, circulars, guidelines
  and financial consumer protection material.
- Commercial Bank of Ceylon: public rates, tariffs, account terms and
  downloadable resources.

The Data Engineer must verify each candidate, identify relevant individual
documents, collect them and update `source_register.csv` with accurate metadata.
