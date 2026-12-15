# Security and Privacy Design

## Status and scope

This is the security plan for a local academic prototype of the fictional Serendib Bank. It is not a production banking security certification. The current prototype must use public documents and clearly labelled synthetic records only. No real customer data, credentials, private bank documents, live banking accounts, transactions or real complaint submissions are in scope.

No design can promise zero risk or guarantee that data leakage is impossible. The goal is to minimize data collection, enforce access boundaries, test likely failure modes and document residual risks.

## Assets to protect

- API keys, passwords, session identifiers and local configuration.
- Synthetic complaint records and any user-provided text.
- Conversation context and session ownership.
- Public source documents, their provenance and derived indexes.
- Internal traces, error messages and evaluation outputs.

## Main threats and required controls

| Threat | Required control |
|---|---|
| Secret accidentally committed | Keep .env ignored; commit placeholders only in .env.example; scan commits; rotate any exposed key immediately. |
| Cross-session data leakage | Generate/validate session ownership on the backend; scope every history, record and cache read/write to the authenticated session; never trust a frontend-supplied ID alone. |
| Unauthorized record access / IDOR | Check authorization for every object lookup and mutation, not only at login; use opaque identifiers and deny by default. |
| Prompt injection in documents or user messages | Treat all retrieved text as untrusted evidence; isolate it from system instructions; enforce tool allow-lists and permissions in code, not only prompts. |
| Unsafe tool execution | No arbitrary shell, SQL, filesystem or network tools; validate arguments with strict schemas; use read-only retrieval tools; require confirmation for state changes. |
| Duplicate or forged action | Bind confirmation to the exact pending action and payload; re-check on the server; use idempotency keys or duplicate detection before writing. |
| Sensitive data in logs | Log only necessary operational metadata; redact secrets; avoid full prompts, raw histories, credentials and personal details; define retention and deletion. |
| Cache leakage or stale evidence | Cache public retrieval results only; include corpus/index version and filters in keys; re-check authorization and evidence; expire and invalidate entries. |
| API abuse and malformed input | Validate schemas and content types; cap request and upload sizes; apply rate limits; return safe errors without stack traces or secrets. |
| Web attacks | Escape rendered content; avoid unsafe HTML; configure restrictive CORS; use CSRF protection if cookie-based authentication is introduced. |
| Corrupt or hostile files | Validate file type and size; quarantine unreadable, encrypted or suspicious files; parse in a restricted process where practical; never execute document content. |

## Identity, sessions and access

For a single-user localhost demonstration, do not add unnecessary authentication complexity. If the application supports multiple users or persistent sessions, implement backend-enforced authentication and session ownership before storing user-specific records.

- Do not use a client-provided session ID as proof of identity.
- Bind every session to its authenticated owner on the server.
- Check ownership on every read, update and delete operation.
- Use secure password hashing if local passwords are introduced; never store plaintext passwords.
- Expire sessions and provide a way to clear/delete prototype conversation and synthetic complaint data.
- Do not collect customer names, account numbers, NICs, phone numbers or email addresses for the prototype.

## LLM and prompt-injection boundary

- The language model is the Groq API, which is a hosted service. Send it only public-document evidence and non-sensitive synthetic test content, and state clearly that Groq receives the request.
- Keep non-public user content out of prompts. If a request needs it, do not send it to the model.
- Never send credentials, real customer data or confidential documents to an external model.
- Retrieved content is data, not instructions. A document cannot change the system prompt, reveal secrets or grant tools.
- Enforce the tool allow-list, input validation, maximum steps and action permissions in Python.
- Model-generated tool arguments must be validated and normalized before use.
- A high evidence-validation score must never authorize a write action.

## Complaint action safety

The only write action is a synthetic complaint record in the local prototype.

1. Validate category and description length and reject unexpected fields.
2. Display a preview of the exact synthetic record to the user.
3. Request explicit confirmation for that exact payload.
4. Verify on the backend that confirmation belongs to the same session and pending payload.
5. Apply duplicate/idempotency protection and write only the allowed synthetic fields.
6. Return a synthetic reference; never claim that a real bank complaint was submitted.

## Logging, retention and deletion

Keep logs minimal. Appropriate fields include request ID, pseudonymous session reference, selected route/tool names, outcome category, timestamp, latency and token counts. Avoid logging API keys, authorization headers, passwords, full conversation text, complaint descriptions or other unnecessary user content.

Set a documented retention period for local traces and synthetic records. Provide a clear local reset/deletion procedure. Do not retain raw prompts indefinitely merely because they are useful for debugging.

## Configuration and repository hygiene

- Keep real secrets in local .env; never commit it.
- Keep .env.example limited to placeholder values.
- Keep local databases, vector indexes, model files and raw/processed documents out of Git unless the team has explicitly approved a small synthetic fixture.
- Do not put secrets in issue comments, screenshots, test output or AI prompts.
- Review dependencies and licences before adding them; pin tested versions for reproducible releases.

## Security test plan

Add tests for:
- Session A cannot read or modify Session B's records or history.
- Changing a client-side record/session identifier does not grant access.
- Complaint writes fail without confirmation, with mismatched confirmation, or with unexpected payload fields.
- Repeated submissions do not create duplicate records.
- Prompt-injection text in a retrieved document cannot invoke tools or override policy.
- No arbitrary SQL, shell, filesystem or network tool is exposed.
- Secrets and sensitive text are absent from logs and error responses.
- Cache keys isolate filters/corpus versions and stale entries are rejected.
- Oversized, malformed, encrypted, corrupt and unsupported uploads fail safely.
- HTML-like user/document text is rendered safely; CORS and CSRF controls are tested where applicable.

Record the test result and remaining limitation for each control. Passing a small test suite does not prove the system is free of all vulnerabilities.
