# Hybrid Retrieval (R2)

Owner: Retrieval workstream (issue #6). Code: `src/serendib_assistant/retrieval/`.

## What it does

`document_search(question)` finds the 5 chunks that best answer a question and
returns them as `evidence` and `citations` for the agent.

```text
question
  -> metadata filter (optional: institution, category, effective date)
  -> BM25 top 20 (keyword match)   +   dense top 20 (meaning match, Chroma)
  -> reciprocal rank fusion (k = 60, optional weights), keep 20
  -> cross-encoder reranking, keep 5
  -> evidence + citations
```

## R2 checklist

| R2 item | Where |
|---|---|
| BM25 | `bm25.py` (rank_bm25, `BM25Okapi`) |
| Dense search | `dense.py` (sentence-transformers, `all-MiniLM-L6-v2` by default) |
| Reciprocal rank fusion | `fusion.py` |
| Cross-encoder reranker | `rerank.py` (`cross-encoder/ms-marco-MiniLM-L6-v2` by default) |
| Metadata filter | `filters.py` (`SearchFilter`) |
| Vector database | Chroma, saved in `CHROMA_DIR` (`chroma_db/`, not committed) |
| Recall@5 and MRR | `metrics.py` and `scripts/evaluate_retrieval.py` |
| Context precision, median and p95 time (Session 5) | `metrics.py` and `scripts/evaluate_retrieval.py` |

## Input: the chunk file

The data pipeline writes one JSON object per line to `CHUNKS_PATH`
(default `data/processed/chunks.jsonl`).

| Field | Required | Example |
|---|---|---|
| `chunk_id` | yes, unique | `combank-tariff-2026-p3-c2` |
| `document_id` | yes | `combank-tariff-2026` |
| `text` | yes | the chunk text |
| `title` | yes | `Tariff schedule 2026` |
| `publisher` | yes | `Commercial Bank of Ceylon PLC` |
| `source_url` | yes | link to the original document |
| `institution` | no | used by the filter |
| `page` | no (PDF) | whole number, 1 or more |
| `section` | no (HTML) | heading the chunk sits under |
| `category` | no | `savings`, `fixed_deposit`, `credit_card`, `personal_loan`, `complaints`, `regulation` |
| `publication_date`, `effective_date` | no | `YYYY-MM-DD` |
| `format` | no | `pdf` or `html` |

A bad line stops loading with the file name, line number and the problem.

## Output: what the agent receives

```json
{
  "evidence":  [{"id": "<chunk_id>", "text": "...", "source": "<publisher>: <title>",
                 "page": 3, "section": "Fees", "title": "...", "publisher": "...",
                 "url": "...", "document_id": "...", "institution": "...",
                 "effective_date": "2026-01-01"}],
  "citations": [{"id": "cite-<chunk_id>", "evidence_id": "<chunk_id>",
                 "source": "...", "page": 3, "section": "Fees",
                 "title": "...", "publisher": "...", "url": "..."}],
  "ranking":   [{"chunk_id": "...", "rank": 1, "rrf_score": 0.0325,
                 "rerank_score": 7.1, "bm25_rank": 1, "dense_rank": 2}]
}
```

`source`, `page` and `section` are the same in evidence and citation, as
`validation.py` requires. A test checks that this output passes the validator.

## Setup and commands

Run from the repository root with the virtual environment active.

```bash
pip install -r requirements.txt
cp .env.example .env            # then check CHUNKS_PATH, CHROMA_DIR, model names
python scripts/build_index.py   # embed all chunks into Chroma (rerun when chunks change)
python scripts/try_search.py "What is the late payment fee on a credit card?"
python scripts/evaluate_retrieval.py --questions eval/test_set.csv --out eval/retrieval_results.csv
```

## Test set format

The evaluation script reads the Session 5 test-set format, one row per case:

| Column | Example |
|---|---|
| `question` | What is the late payment fee on the gold card? |
| `type` | `normal`, `multi-hop`, `unanswerable`, `tool` or `follow-up` |
| `reference_answer` | LKR 1,500 (or `REFUSE` for unanswerable) |
| `gold_chunk_ids` | `sbs-tariff-004`, several separated by `;`, empty for unanswerable |

`tests/fixtures/sample_test_set.csv` is a small synthetic example. The script
prints, for BM25 only, BM25 + dense, and the full system: Recall@5, MRR,
context precision, "found N of M", median and 95th percentile time, then the
scores per question type. `--out` saves every question's result so the team can
read each failure, as Session 5 asks.

## Settings to test on the real test set

Keep a change only if the numbers on the same test set go up.

| Setting | How | From |
|---|---|---|
| Weighted RRF | `--dense-weight 0.7` (BM25 gets 0.3) | Lab 5, Part 5 |
| Stopword removal for BM25 | `--remove-stopwords`, or `BM25_REMOVE_STOPWORDS=true` in `.env` | Lab 5 tokenizer |

The first run downloads the two models from Hugging Face (about 90 MB each)
and caches them. Later runs work offline.

## For the backend (FastAPI)

```python
from serendib_assistant.retrieval.service import create_document_search

document_search = create_document_search()   # once, at start-up
services = AgentServices(document_search=document_search, ...)
```

`create_document_search()` raises `ChunkFileError` if the chunk file is bad,
and `IndexNotReadyError` if the Chroma index is missing or was built from other
chunks or another model. The fix for the second one is `scripts/build_index.py`.

## Tests

`pytest tests/test_retrieval_*.py` runs without internet. The tests use
`tests/fixtures/sample_chunks.jsonl` (synthetic data, not real bank
information) and small fake models in `tests/retrieval_fakes.py`. The real
models are only used by the scripts.

## Limits

- Only checked on synthetic chunks so far. Results on the real corpus and the
  Recall@5 / MRR numbers are still to be produced.
- The agent's `document_search(question)` takes no filter, so the filter is
  used through `HybridRetriever.retrieve(question, SearchFilter(...))` until the
  agent passes one.
- The models are English-only. Sinhala or Tamil questions will not work well.
- Search does not decide whether evidence is good enough to answer. The answer
  step and `validation.py` refuse when the evidence does not support a claim.
