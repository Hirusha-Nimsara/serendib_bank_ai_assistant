# Requirements and Verification Traceability

## Purpose

Use this matrix to connect the assignment requirements to design, implementation, tests and evidence. A requirement is not complete because it appears in the charter. Update the status only after the relevant code, tests and demonstration evidence exist.

## Assignment requirements

| Requirement | Required outcome | Current repository evidence / gap | Verification evidence to add |
|---|---|---|---|
| R1 — Data pipeline | 150+ pages or 100+ documents, 2+ public sources, 2+ formats, repeatable ingestion and provenance register. | Source candidates/register planning exists; the approved corpus and complete ingestion pipeline are not yet verified. | Completed register, collection script, corpus summary, extraction/page-provenance tests. |
| R2 — Hybrid retrieval | BM25 + dense retrieval, RRF, cross-encoder reranking, metadata filtering and vector database. | Implemented in `src/serendib_assistant/retrieval/` with Chroma as the vector database (see `docs/HYBRID_RETRIEVAL.md`). Unit tests pass on synthetic chunks with fake models. Not yet run on the real corpus; Recall@5, MRR and context precision not yet measured. | Index build on the real chunks, `scripts/evaluate_retrieval.py` results for BM25-only vs hybrid vs hybrid + rerank. |
| R3 — Knowledge graph | 8+ classes, 6+ relations, 150+ triples, document-derived facts and runtime SPARQL. | Not yet verified as an integrated service. | Ontology, graph statistics, provenance checks and SPARQL integration tests. |
| R4 — Grounded answers | Evidence-grounded claims, source/page/section citations, refusal and follow-up rewrite. | Deterministic evidence validator and tests exist; semantic entailment, retrieval integration and follow-up integration are not fully verified. | Claim/citation tests, manual faithfulness checks, refusal and follow-up tests. |
| R5 — Agent | LangGraph, at least 3 tools, confirmation for writes, bounded steps, validation and trace. | LangGraph workflow, allow-listed tool names, bounded graph recursion, confirmation gate and validator exist; data services are injected and not yet connected to complete retrieval/KG/database implementations. | Integration tests with real local services, unauthorized-action tests, trace checks and demo. |
| R6 — Application | FastAPI + Streamlit or Gradio, localhost, answer/sources/tool calls, .env. | Streamlit interface (`ui/streamlit_app.py`) and API client (`src/serendib_assistant/api_client.py`) exist, with tests that use a fake backend. The FastAPI endpoints `GET /health` and `POST /api/chat` are not implemented yet, so a full localhost run is not verified. | Clean-install localhost run with the real FastAPI backend, screenshot/demo. |
| R7 — Evaluation | Required 30-case distribution, metrics, baseline comparison and reproducible script. | Evaluation dataset and reproducible full evaluation not yet verified. | Versioned test set, run script, results CSV/report, 10+ manual checks, repeated runs where practical. |
| R8 — Engineering | Shared repo, 3 meaningful commits/member, README, .env.example, no secrets, v1.0 tag. | Repository, README and .env.example exist; member contribution, secret scan and release tag must be checked at hand-in. | Contribution review, secret scan, clean setup, release/tag evidence. |
| R9 — Zero cost | Open-source/free stack and documented licences. | Initial free-tool direction exists; actual dependency and source licences need a final inventory. | Dependency licence inventory, source permission notes and confirmation no paid services are required. |

## Deterministic processing and reliability

| Control | Planned verification |
|---|---|
| Request routing | Test banking, unrelated, ambiguous, calculation and evidence-retrieval intents; verify uncertain requests clarify or fail closed. |
| Exact calculations | Use independent reference calculations; test zero, negative, boundary, precision, rounding, missing rate, wrong currency and stale effective dates. |
| Numeric evidence | Test invented values, conflicting values, unit/currency mismatches and citation/page mismatch. |
| LLM minimization | Compare identical tasks with deterministic routing enabled/disabled; report calls, tokens, latency and correctness. |
| Cache correctness | Test corpus-version invalidation, expiry, filter isolation, permission re-checks and no caching of customer-specific results or writes. |

## Security and privacy test suite

Add a separate security suite in addition to the assignment's 30 functional/evaluation cases:

1. Cross-session reads and writes are denied.
2. Session/record ID manipulation does not bypass authorization.
3. Complaint action requires explicit confirmation for the exact payload.
4. Replayed confirmation and duplicate submissions are rejected or idempotent.
5. Prompt injection in user text and retrieved documents cannot change policy or invoke unapproved tools.
6. Arbitrary SQL, shell, filesystem and network actions are unavailable.
7. API keys, passwords, tokens and sensitive content are not written to logs or returned in errors.
8. Cache entries cannot cross user/filter/corpus boundaries and stale entries are rejected.
9. Malformed, oversized, corrupt, encrypted and unsupported files are rejected or quarantined safely.
10. Extracted table values and page citations are checked against the original public document.
11. XSS-style content is rendered as text, not executable HTML.
12. API authorization, rate limits, CORS and CSRF controls are tested when applicable.

## Evaluation reporting rules

- Use approved reference documents and reviewed expected answers as ground truth; a human baseline is a comparison, not automatically ground truth.
- Run the same question set against each compared system.
- Report model/configuration, retrieval corpus version, parameters, number of runs and failures.
- Report correctness alongside token use and latency; lower cost is not success if accuracy or refusal quality drops.
- Separate measured results from targets and estimates.
- Record limitations and unresolved failures honestly.

## Completion rule

For every row, record the responsible issue/PR, implementation path, test command, latest result and reviewer. Do not mark a row complete until the evidence can be reproduced from a clean checkout.
