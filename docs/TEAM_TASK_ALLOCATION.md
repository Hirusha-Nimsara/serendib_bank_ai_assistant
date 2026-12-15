# Team Task Allocation

This document records the proposed workstream structure for the Serendib Bank AI Assistant project (Group A).

The group now has seven confirmed members. Each workstream below has one owner. The owners are listed in the section "Who owns each workstream".

## Workstream allocation

| Slot | Workstream / role | Main responsibilities | GitHub issues |
|---|---|---|---|
| 1 | Backend and Integration | Coordinate the project; build/connect the FastAPI backend; manage end-to-end integration, safety checks and demo readiness. | [#12](../issues/12), [#15](../issues/15) |
| 2 | Data Engineer – Document Collection and Processing | Identify and collect public banking and regulatory documents from at least two sources and two formats (PDF and web pages); maintain the source register, verify publication/effective dates and licence or reuse terms, and extract, clean and chunk content while preserving source, page/section and date metadata. Initial source candidates: **Central Bank of Sri Lanka (CBSL)** – banking directions, circulars, guidelines and consumer-protection regulations; **Commercial Bank of Ceylon** – public tariffs, fees, account terms, product information and FAQs. These are external reference sources and must never be represented as Serendib Bank policies. | [#4](../issues/4), [#5](../issues/5) |
| 3 | Retrieval Engineer – Hybrid Search | Implement BM25 and dense retrieval, vector storage, Reciprocal Rank Fusion, cross-encoder reranking, metadata filtering and retrieval tests. | [#6](../issues/6) |
| 4 | Knowledge Graph Engineer | Design the RDF ontology, populate and validate the graph, preserve provenance, and implement safe runtime SPARQL query access. | [#7](../issues/7), [#8](../issues/8) |
| 5 | RAG Engineer – Grounded Answers | Generate answers only from retrieved evidence and graph facts; implement source citations, unsupported-question handling, follow-up context and tests. | [#9](../issues/9) |
| 6 | Agent Engineer – LangGraph and Actions | Build the LangGraph tool-selection workflow; integrate document search and KG tools; implement the synthetic complaint action with validation and explicit confirmation before state changes. | [#10](../issues/10), [#11](../issues/11) |
| 7 | Application and Evaluation Engineer | Build the Streamlit interface and the evaluation dataset/metrics/baseline comparison. The Streamlit interface is already built, so the main work left is the evaluation set, the metrics script and the baseline comparison. | [#13](../issues/13), [#14](../issues/14) |

## Who owns each workstream

| Slot | Owner | Student ID |
|---|---|---|
| 1 – Backend and Integration | Pawara Sithumina Sanjeewa Vithanage | COHNDDS252F-003 |
| 2 – Data Engineer | Mohammed Shaham ZameerDeen | COHNDDS252F-029 |
| 3 – Retrieval Engineer | D M D Gunawardhana | COHNDDS252F-004 |
| 4 – Knowledge Graph Engineer | F.A.M. Muaadh | COHNDDS252F-017 |
| 5 – RAG Engineer | W.A.H.N. Fernando | COHNDDS252F-009 |
| 6 – Agent Engineer | M.G Ravindu Abheetha Molagoda | COHNDDS252F-016 |
| 7 – Application and Evaluation | Mohamed Sathakathulla Mohamed Ibrahim | COHNDDS252F-020 |

The 18 Dec demo needs documents, search, an answer with a citation, and the backend. So slots 1, 2, 3 and 5 are the first to start.

## Shared responsibilities

- **Project charter:** All members contribute requirements, scope, public-source ideas, risks and architecture input. The group leader consolidates the submission. See [Issue #3](../issues/3).
- **Integration:** The group leader coordinates integration, but every workstream owner must test and fix their own component when it is connected to the system. See [Issue #15](../issues/15).
- **Evaluation:** The evaluation owner coordinates the framework. Each technical workstream contributes test cases for its own component, including normal, multi-hop, unanswerable, tool-use and follow-up cases. See [Issue #14](../issues/14).
- **Source provenance:** The Data Engineer maintains document identity and source metadata. The RAG and Knowledge Graph workstream owners must preserve this provenance when using the collected information.
- **Documentation:** Every member documents their component, setup, decisions, tests and limitations. The group jointly reviews the final technical design and README. See [Issue #16](../issues/16).

## Team working rules

1. Assign each GitHub issue to the owner named in the table above.
2. Each member works on a separate feature branch and submits changes through a pull request to `main`. Do not push directly to `main`.
3. Each member must make at least three meaningful commits under their own GitHub account, as required by the project brief.
4. Members must understand the overall system, not only their assigned component, and should be able to explain their own implementation and tests.
5. Do not close an issue merely because someone reports that it is finished. Close it after reviewing the implementation, tests and merged pull request.
6. Use only the approved zero-cost/free-tier stack. Never commit API keys, passwords, tokens or real customer data.
7. If someone cannot finish their part, tell the group leader early so the work can be shared. Do not wait until a checkpoint.

## Issue ownership versus project-wide contribution

The issue links above show the main workstream ownership areas; they do not prevent other members from contributing reviews, test cases, documentation or integration support. Work should be coordinated so that dependencies are completed in time for the project checkpoints.
