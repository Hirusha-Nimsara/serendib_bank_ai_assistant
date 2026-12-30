# Serendib Bank AI Assistant

Group A · Case 1 (Serendib Bank, banking and finance)
HNDDSFTM0605 Generative AI for Information Access · NIBM · Group Project (20% of the module)
Lecturer: Anjana Jayasinghe

This page lists what the group **must** do, taken from the Group Project Brief and the Case Studies. Read it fully before you start. Design decisions, tools and plans will be recorded elsewhere (the project charter and the docs folder), not here.

---

## 1. The task

The group acts as the AI team of a company. We must design, build, test and present a working AI assistant, from raw documents to a running application. It must use retrieval-augmented generation (RAG) and agentic AI, and meet the standards a real software company would expect.

The assistant must:

- answer questions from a real document collection, with citations, and refuse when the documents do not support an answer;
- use a knowledge graph for exact facts;
- act as an agent: decide which tool to use, use at least three tools, and ask the user to confirm before it changes anything;
- run as a complete application on our own computers (localhost), with a web interface;
- be tested with numbers, to show how well it works.

## 2. Our case: Serendib Bank (fictional)

A licensed commercial bank with about 90 branches and a call centre in Colombo, offering savings accounts, fixed deposits, credit cards and personal loans.

**Problem:** about 4,000 calls a day. Most callers ask what a product costs, what its conditions are, how two products compare, and how to make a complaint. Answers are spread across long PDFs (tariff schedules, product terms, customer charters, Central Bank regulations). Agents search by hand while the customer waits. Wrong fees or out-of-date rates cause complaints and refunds, the bank cannot show a regulator where an answer came from, and some complaints are never recorded.

**Who is affected:** call-centre agents, customers, and the compliance team.

**What the bank wants:**

- exact answers about products and fees in seconds, not minutes;
- every answer traceable to an approved document and its date;
- no complaint lost: each one recorded and followed up;
- fewer complaints caused by wrong information.

**What the bank insists on:**

- numbers must be exact (a wrong fee or rate is worse than no answer);
- the assistant must never give investment or personal financial advice;
- no real customer data while the system is being built;
- the bank's own documents are not ready, so the prototype uses public documents from licensed banks and the Central Bank of Sri Lanka.

**Questions the group must answer (in the charter):**

- Which user do we help first: the agent, the customer or the compliance team? Why?
- Which ten questions do callers ask most? Which need an exact number?
- When the answer is not written in a document but must be worked out, how does the system get it right?
- What may the assistant do on its own, and what must a person confirm first?
- How do we show that every answer is correct and traceable?

We may narrow the problem (for example, fewer banks or products) and must explain what we narrowed and why in the charter.

## 3. Requirements (R1 to R9)

| # | Requirement | What "done" looks like |
|---|---|---|
| R1 | Data pipeline | At least 150 pages (or 100 documents) from at least 2 public sources, in at least 2 formats (for example PDF and web pages). A script that ingests, cleans and chunks them and can be rerun. Every chunk keeps its source, page or section, and date. A data source register lists each source, its link, its licence or permission, and the date collected. |
| R2 | Hybrid retrieval | BM25 and dense search fused with reciprocal rank fusion, then a cross-encoder reranker. At least one metadata filter (for example by date or category). Results stored in a vector database. |
| R3 | Knowledge graph | An ontology with at least 8 classes and 6 relations, and at least 150 triples. At least part of the graph is built from the documents by code. The agent queries it with SPARQL when it runs. |
| R4 | Grounded answers | Answers use only retrieved passages and graph facts. Every claim is cited to its source and page or section. The assistant says "I could not find this in the documents" when evidence is missing. Follow-up questions are rewritten using the chat history. |
| R5 | Agentic workflow | A LangGraph agent that chooses between at least three tools: document search, a knowledge graph query, and at least one action tool that changes something (for example a record in a SQLite database). Action tools need user confirmation first. The agent has a step limit, checks tool inputs, and saves a trace of every run. |
| R6 | Complete application | A FastAPI backend and a Streamlit or Gradio web interface that shows the answer, the sources and the tool calls. Runs on localhost by following the README. Settings and keys come from a `.env` file, never from the code. |
| R7 | Evaluation | At least 30 test cases: 10 normal questions, 5 multi-hop, 5 that the documents cannot answer, 5 tool tasks and 5 follow-ups. Report Recall@5 and MRR, answer correctness and faithfulness (LLM judge, with at least 10 answers checked by hand), agent task success, and response time (median and 95th percentile). Compare a simple baseline with the final system. One script reproduces all the numbers. |
| R8 | Good engineering | A GitHub repository shared with the lecturer. Each member makes at least 3 meaningful commits in their own name. A README that explains how to set up and run the system, and a `.env.example`. No keys in the repository. A `v1.0` tag at hand-in. |
| R9 | Zero cost | Only open-source software and free services (no payment card). The README lists the licence of each main library and data source. |

**Zero cost, open source only.** Paid APIs are not allowed. The system must keep working within Groq's free limits, with a short wait and retry on rate limits so the app does not crash.

## 4. Milestones

Deadlines are at 11:59 pm on the date shown.

| Date | What | Marked? |
|---|---|---|
| Fri 27 Nov 2026 · Session 3 | Brief and case studies released. Read the case, choose the group leader, start the AI-use log | Yes |
| Before Fri 27 Nov | Contact group members, make a group chat | Yes |
| Tue 1 Dec 2026 | Leader emails anjanaj@vl.nibm.lk with the leader's name, the group letter and the GitHub repository link | Yes |
| Fri 11 Dec 2026 | Project charter on the LMS (about two pages): users and problem; scope; data source register; five competency questions; tools; architecture sketch; plan for the two checkpoints | No (feedback) |
| Mon 14 Dec 2026 | Charter feedback meeting with the lecturer, about 7 minutes per group | No (feedback) |
| Fri 18 Dec 2026 · Session 6 | Checkpoint 1, walking skeleton: 5-minute demo on localhost. Documents in, hybrid search, an answer with a citation | No (feedback) |
| Fri 8 Jan 2027 · Session 8 | Checkpoint 2: 5-minute demo of the agent using its tools and the knowledge graph, with first evaluation numbers | No (feedback) |
| Tue 2 Feb 2027 | Final hand-in on the LMS (group and individual) | **Yes** |
| Fri 5 Feb 2027 · Session 10 | Final presentation, 35 minutes per group | **Yes** |

No class on Fri 25 Dec, Fri 15 Jan or Fri 22 Jan. The lecturer will announce any date changes on the LMS.

## 5. What to hand in (Tue 2 Feb 2027)

**As a group**

- Repository: the GitHub link with the `v1.0` tag. It must run from a clean start by following the README.
- Technical design document (about 2,500 to 3,000 words) with seven sections: 1 Problem, users and success measures (300 words); 2 Data (400); 3 Architecture (600); 4 Knowledge graph (300); 5 Agent (400); 6 Evaluation (500); 7 Running and next steps (300).
- Evaluation results: the test set (CSV) and the results table, produced by the evaluation script.
- Backup demo video: 3 minutes at most.

**Each student, individually** (Individual Submission Template, appears on the LMS on Sun 31 Jan)

- Reflection (about 500 words): what you built, one problem you solved, and what you would do differently.
- AI-use log: a table with columns date, AI tool, what you asked, what you used from the answer, what you changed, and how you checked it was right. **Start now and add to it every week.**

## 6. Final presentation (Fri 5 Feb 2027)

35 minutes per group:

1. Presentation and live demo (15 minutes, group). The demo should show a cited answer, a knowledge graph fact, an agent task with confirmation, and one refusal when the documents do not answer.
2. Peer panel questions (5 minutes). The panel for our presentation is Group B. Our group sits on the panel for Group D and must submit the Peer Panel Evaluation Form on the LMS by 11:59 pm on Fri 5 Feb.
3. Individual Q&A (15 minutes, individual marks). The lecturer chooses who answers. No notes and no AI tools. Each student gets two or three questions: about their own component, about another part of the system or the end-to-end flow, and a "what if" question. We may be asked to open our code or run a small change live.

**Everyone must understand the whole system, not only their own part.**

## 7. Marking

100 marks, scaled to 20% of the module. 40 marks are for the group and 60 for each student individually.

| Group mark (40) | Marks |
|---|---|
| End-to-end system and live demo | 15 |
| Engineering quality | 10 |
| Evaluation | 10 |
| Design document and presentation | 5 |

| Individual mark (60) | Marks |
|---|---|
| Q&A: your own component | 20 |
| Q&A: the whole system | 15 |
| Q&A: reasoning and trade-offs | 10 |
| Q&A: communication | 5 |
| Contribution and AI-use log | 10 |

**Understanding rule:** if a student scores below 20 out of 50 in the four Q&A criteria, the group mark for that student is capped at 20 out of 40. A student who did not contribute may have their group mark reduced. A student who misses the final presentation without a valid reason receives 0 for the Q&A.

## 8. Rules for every member

- **AI tools:** allowed to help us learn, code and write, but every use must be recorded in the AI-use log, and we must understand everything we submit. If we cannot explain it, it does not count. Follow NIBM's academic integrity rules.
- **Data and privacy:** use only public documents or documents we have written permission to use. No personal data in documents, test cases, screenshots or logs. Anything invented must be labelled fictional or synthetic. Check each source's licence or terms, and download politely.
- **Keys and secrets:** keep keys in a `.env` file that is never committed. A key found in the repository loses marks.
- **Commits:** everyone writes code and commits it in their own name, at least 3 meaningful commits each.
- **Zero cost:** no paid APIs and no payment cards.
- **Late submission:** late submissions lose marks.

## 9. Free tools named in the Brief

Groq free tier or Ollama (language model), sentence-transformers (embeddings and reranking), rank_bm25, FAISS, Chroma or Qdrant (search), rdflib (knowledge graph, Turtle and SPARQL), LangGraph (agent), FastAPI with Streamlit or Gradio (application), RAGAS or our own metrics code (evaluation), Git and GitHub.


## 10. Project design and implementation notes

The charter is the short project proposal. Detailed implementation plans are kept separately to avoid repeating the same material:

- [Project Charter](docs/PROJECT_CHARTER.md) — users, scope, sources, competency questions, tools, architecture and checkpoints.
- [Deterministic Routing and Cache Design](docs/DETERMINISTIC_ROUTING_AND_CACHE.md) — when to use Python rules/calculations versus an LLM, and safe cache boundaries.
- [Security and Privacy Design](docs/SECURITY_AND_PRIVACY.md) — session isolation, access checks, prompt-injection boundaries, action confirmation, logging and security tests.
- [Document Ingestion and Provenance](docs/DATA_INGESTION_AND_PROVENANCE.md) — PDF/OCR validation, duplicate/version handling, table checks, chunk metadata and source provenance.
- [Requirements Traceability](docs/REQUIREMENTS_TRACEABILITY.md) — R1–R9 mapped to implementation gaps and verification evidence.
- [Agent Evidence Validation](docs/AGENT_EVIDENCE_VALIDATION.md) — deterministic claim/citation checks, correction and refusal behaviour.
- [LangGraph Agent Workflow](docs/LANGGRAPH_AGENT_WORKFLOW.md) — current orchestration module and injected service contracts.
- [Hybrid Retrieval](docs/HYBRID_RETRIEVAL.md) — BM25, dense search with Chroma, fusion, reranking, the chunk format and the `document_search` output.

**Important:** these documents distinguish existing repository components from planned work. A design description is not evidence that the feature is implemented, integrated or secure. Update the traceability matrix only after implementation and reproducible tests.

## 11. Build the chunk file (data pipeline)

The real documents are not in git. Put them in `data/raw/serendib_documents/`
(the paths are in `data/source_register/source_register.csv`).

**Tesseract (only needed for scanned PDF pages).** `pip install -r requirements.txt`
installs `pytesseract`, but the Tesseract program itself is installed separately:

| System | Install | Then |
| --- | --- | --- |
| Linux (Ubuntu) | `sudo apt install tesseract-ocr` | nothing, it is on the PATH |
| Windows | UB Mannheim installer: https://github.com/UB-Mannheim/tesseract/wiki | set `TESSERACT_CMD` in `.env` to the full path of `tesseract.exe` |
| macOS | `brew install tesseract` | nothing, it is on the PATH |

Check it with `tesseract --version`. Without Tesseract the pipeline still runs:
scanned pages are skipped with a warning in the report.

Run from the repository root:

1. `python scripts/inventory_documents.py`: adds new files to the register (pages, size, SHA-256).
2. Fill in the register by hand (see `data/source_register/README.md`), then
   `python scripts/ingest_documents.py --check-register` until the demo rows are READY.
3. `python scripts/ingest_documents.py`: writes `data/processed/chunks.jsonl` and a report.
4. `python scripts/build_index.py`: builds the search index from the chunks.

## 12. Run the Streamlit interface

The web page is in `ui/streamlit_app.py`. It sends questions to the FastAPI backend and displays the answer, sources and tool calls. It does not call the language model directly.

## 13. Set up (once)

You need Python 3.12, Git and an internet connection.

From the repository root:

```bash
git clone https://github.com/serendib-assist-team/serendib_bank_ai_assistant.git
cd serendib_bank_ai_assistant
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Windows, activate the environment with `.venv\\Scripts\\activate` and copy the environment file with `copy .env.example .env`.

Add your Groq API key to `.env` as `GROQ_API_KEY`. Never commit `.env` or share its contents.

The first run may download embedding and reranking models from Hugging Face, so an internet connection is required.

## 14. Run the assistant

1. Make sure the approved document corpus and retrieval index have been prepared.
2. Start the FastAPI backend from the repository root:

   ```bash
   PYTHONPATH=src uvicorn serendib_assistant.main:app --host 127.0.0.1 --port 8000
   ```

3. Open a second terminal, activate the project environment and start Streamlit:

   ```bash
   streamlit run ui/streamlit_app.py
   ```

4. Open the address printed by Streamlit, normally `http://localhost:8501`.

### Backend endpoints

- `GET /health` — checks whether the API process is responding.
- `POST /api/chat` — sends a question to the integrated LangGraph agent.
- `POST /api/actions/confirm` — handles pending-action confirmation when a confirmation handler is configured.
- `POST /api/actions/cancel` — cancels a pending action.

The backend initializes retrieval and agent services lazily when the first chat request arrives. Therefore, a successful health check does not guarantee that the document index and Groq services are ready.

**Important:** Chat requests require an approved and validated document corpus, a working retrieval index and valid Groq configuration. Complaint submission is not yet connected to persistent storage.

### Tests

The interface and API client tests can run without starting the backend or connecting to Groq:

```bash
pytest -q tests/test_streamlit_app.py tests/test_api_client.py
```

Run the complete test suite with:

```bash
pytest -q
```

### Hybrid search demonstration

After preparing the document chunks, run:

```bash
python scripts/try_search.py "What is the PIN replacement fee for a People's Bank credit card?"
```
