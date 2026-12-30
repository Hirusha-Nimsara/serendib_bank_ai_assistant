"""Configured FastAPI entry point for the Serendib banking assistant."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Any
from uuid import uuid4

from fastapi import FastAPI

from serendib_assistant.agent import run_agent
from serendib_assistant.api import (
    BackendUnavailableError,
    ChatRequest,
    ComplaintDetails,
    create_app,
)
from serendib_assistant.application import AgentRuntime, create_agent_runtime
from serendib_assistant.grounding import (
    bank_patterns,
    is_complaint_query,
    passage_text,
    unsupported_topic,
)
from serendib_assistant.llm import create_chat_model
from serendib_assistant.retrieval.chunks import load_chunks
from serendib_assistant.retrieval.config import load_config
from serendib_assistant.retrieval.service import create_document_search
from serendib_assistant.rewrite import make_question_rewriter

logger = logging.getLogger(__name__)

COMPLAINT_UNAVAILABLE_MESSAGE = (
    "Complaint submission is not available yet. "
    "You can still ask questions about complaint procedures."
)

UNSUPPORTED_ANSWER = (
    "I couldn't find sufficient approved evidence to answer that question."
)

MAX_CONVERSATIONS = 200
MAX_HISTORY_MESSAGES = 10


def _load_bank_patterns() -> dict[str, list[str]]:
    """Load bank names found in the approved document corpus."""

    try:
        config = load_config()
        chunks = load_chunks(config.chunks_path)

        institutions = (
            chunk.institution
            for chunk in chunks
            if getattr(chunk, "institution", None)
        )

        return bank_patterns(institutions)

    except Exception:
        logger.exception(
            "Could not load institution names from the document corpus."
        )

        # Known Sri Lankan banks are still checked if metadata loading fails.
        return bank_patterns()


def _get_evidence_items(value: Any) -> list[dict[str, Any]]:
    """Return valid evidence dictionaries from a retrieval result."""

    if not isinstance(value, list):
        return []

    return [
        item
        for item in value
        if isinstance(item, dict)
    ]


def _collect_evidence(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect evidence returned by the agent and its document-search tool."""

    evidence: list[dict[str, Any]] = []

    evidence.extend(_get_evidence_items(result.get("evidence")))

    tool_results = result.get("tool_results", {})

    if isinstance(tool_results, dict):
        document_result = tool_results.get("document_search", {})

        if isinstance(document_result, dict):
            evidence.extend(
                _get_evidence_items(document_result.get("evidence"))
            )

    # Remove duplicate evidence records using their IDs.
    unique: dict[str, dict[str, Any]] = {}

    for index, item in enumerate(evidence):
        evidence_id = item.get("id")

        if evidence_id is None:
            evidence_id = f"unknown-{index}"

        unique[str(evidence_id)] = item

    return list(unique.values())


def _get_claim_ids(
    claims: Any,
) -> tuple[set[str], set[str]]:
    """Extract evidence IDs and citation IDs used by validated claims."""

    evidence_ids: set[str] = set()
    citation_ids: set[str] = set()

    if not isinstance(claims, list):
        return evidence_ids, citation_ids

    for claim in claims:
        if not isinstance(claim, dict):
            continue

        claim_evidence = claim.get("evidence_ids", [])
        claim_citations = claim.get("citation_ids", [])

        if isinstance(claim_evidence, list):
            evidence_ids.update(
                str(item)
                for item in claim_evidence
                if item is not None
            )

        if isinstance(claim_citations, list):
            citation_ids.update(
                str(item)
                for item in claim_citations
                if item is not None
            )

    return evidence_ids, citation_ids


def _remember_turn(
    history: OrderedDict[str, list[dict[str, str]]],
    lock: threading.Lock,
    conversation_id: str,
    question: str,
    answer: str,
) -> None:
    """Save a conversation turn while limiting memory usage."""

    with lock:
        messages = history.setdefault(conversation_id, [])

        messages.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )

        del messages[:-MAX_HISTORY_MESSAGES]

        history.move_to_end(conversation_id)

        while len(history) > MAX_CONVERSATIONS:
            history.popitem(last=False)


def create_integrated_app() -> FastAPI:
    """Create the API and lazily initialize its application services."""

    app = create_app()

    runtime: AgentRuntime | None = None
    runtime_lock = threading.Lock()
    document_search_cache = None

    question_rewriter = None
    banks: dict[str, list[str]] = {}

    conversation_history: OrderedDict[
        str, list[dict[str, str]]
    ] = OrderedDict()

    history_lock = threading.Lock()

    def get_runtime() -> AgentRuntime:
        """Initialize retrieval and the agent once."""

        nonlocal runtime
        nonlocal question_rewriter
        nonlocal banks
        nonlocal document_search_cache

        if runtime is not None:
            return runtime

        with runtime_lock:
            if runtime is not None:
                return runtime

            try:
                # Create the approved document-search service.
                document_search = create_document_search()

                # Cache searches so the pre-check and agent can reuse results.
                cached_document_search = lru_cache(maxsize=64)(
                    document_search
                )

                # Load bank names from the approved document corpus.
                loaded_banks = _load_bank_patterns()

                # Create one model shared by rewriting and the agent.
                chat_model = create_chat_model()

                loaded_rewriter = make_question_rewriter(chat_model)

                def unavailable_complaint_recorder(
                    payload: dict[str, Any],
                ) -> dict[str, Any]:
                    raise BackendUnavailableError(
                        "Complaint submission is not configured."
                    )

                loaded_runtime = create_agent_runtime(
                    document_search=cached_document_search,
                    record_complaint=unavailable_complaint_recorder,
                    chat_model=chat_model,
                )

                # Assign only after successful initialization.
                banks = loaded_banks
                question_rewriter = loaded_rewriter
                document_search_cache = cached_document_search
                runtime = loaded_runtime

            except BackendUnavailableError:
                raise

            except Exception as exc:
                logger.exception(
                    "Could not initialize the assistant application services."
                )

                raise BackendUnavailableError(
                    "Required assistant services are unavailable."
                ) from exc

        return runtime

    def chat_handler(request: ChatRequest) -> dict[str, Any]:
        """Process a user message through the grounded banking assistant."""

        application_runtime = get_runtime()

        conversation_id = (
            request.conversation_id or uuid4().hex
        )

        # Get earlier messages for follow-up question rewriting.
        with history_lock:
            previous_messages = list(
                conversation_history.get(conversation_id, [])
            )

        original_question = request.message.strip()

        if not original_question:
            return {
                "answer": UNSUPPORTED_ANSWER,
                "sources": [],
                "tool_calls": [],
                "confirmation_required": False,
                "conversation_id": conversation_id,
            }

        # Rewrite questions such as "What about its fees?"
        # into standalone questions using conversation history.
        rewritten_question = question_rewriter(
            original_question,
            previous_messages,
        )

        complaint_query = is_complaint_query(original_question)

                # Retrieve evidence before running the agent.
        try:
            if document_search_cache is None:
                raise BackendUnavailableError(
                    "Document search is not initialized."
                )

            document_search_result = document_search_cache(
                rewritten_question
            )

        except BackendUnavailableError:
            raise

        except Exception as exc:
            logger.exception("Document-search pre-check failed.")

            raise BackendUnavailableError(
                "The assistant could not retrieve approved evidence."
            ) from exc

        precheck_evidence = _get_evidence_items(
            document_search_result.get("evidence")
            if isinstance(document_search_result, dict)
            else None
        )

        # Check whether the requested product or bank exists in the
        # retrieved evidence before allowing an answer.
        if not complaint_query:
            precheck_texts = [
                passage_text(item)
                for item in precheck_evidence
            ]

            unsupported = unsupported_topic(
                original_question,
                precheck_texts,
                bank_texts=precheck_texts,
                banks=banks,
            )

            if unsupported:
                answer = UNSUPPORTED_ANSWER

                _remember_turn(
                    conversation_history,
                    history_lock,
                    conversation_id,
                    original_question,
                    answer,
                )

                return {
                    "answer": answer,
                    "sources": [],
                    "tool_calls": [
                        {
                            "name": "document_search",
                            "status": "completed",
                            "summary": "Document search completed.",
                        }
                    ],
                    "confirmation_required": False,
                    "conversation_id": conversation_id,
                }

        # Run the actual LangGraph agent.
        try:
            result = run_agent(
                application_runtime.agent,
                {"question": rewritten_question},
            )

        except Exception as exc:
            logger.exception("The assistant agent failed.")

            raise BackendUnavailableError(
                "The assistant could not complete the request."
            ) from exc

        if not isinstance(result, dict):
            raise BackendUnavailableError(
                "The assistant returned an invalid response."
            )

        # Complaint submission is disabled until its backend is ready.
        if result.get("complaint_confirmation_required") is True:
            answer = COMPLAINT_UNAVAILABLE_MESSAGE
            sources: list[dict[str, Any]] = []

        else:
            answer = str(
                result.get("final_answer")
                or result.get("answer")
                or UNSUPPORTED_ANSWER
            ).strip()

            if not answer:
                answer = UNSUPPORTED_ANSWER

            # Collect all evidence returned by the agent.
            agent_evidence = _collect_evidence(result)

            all_evidence = precheck_evidence + agent_evidence

            # Remove duplicate evidence records.
            unique_evidence: dict[str, dict[str, Any]] = {}

            for index, item in enumerate(all_evidence):
                evidence_id = item.get("id")

                if evidence_id is None:
                    evidence_id = f"unknown-{index}"

                unique_evidence[str(evidence_id)] = item

            all_evidence = list(unique_evidence.values())

            # Get the evidence and citations actually used by claims.
            used_evidence_ids, used_citation_ids = _get_claim_ids(
                result.get("claims")
            )

            cited_evidence = [
                item
                for item in all_evidence
                if str(item.get("id")) in used_evidence_ids
            ]

            # Validate product and bank coverage after answer generation.
            if not complaint_query:
                cited_texts = [
                    passage_text(item)
                    for item in cited_evidence
                ]

                all_retrieved_texts = [
                    passage_text(item)
                    for item in all_evidence
                ]

                unsupported = unsupported_topic(
                    original_question,
                    cited_texts,
                    bank_texts=all_retrieved_texts,
                    banks=banks,
                )

                if unsupported:
                    answer = UNSUPPORTED_ANSWER
                    cited_evidence = []
                    used_citation_ids = set()

            # Convert only claim-linked citations into API sources.
            sources = []
            citations = result.get("citations", [])

            if isinstance(citations, list):
                seen_sources: set[tuple[Any, ...]] = set()

                for citation in citations:
                    if not isinstance(citation, dict):
                        continue

                    citation_id = citation.get("id")
                    evidence_id = citation.get("evidence_id")

                    if citation_id is None:
                        continue

                    if str(citation_id) not in used_citation_ids:
                        continue

                    if evidence_id is not None:
                        if str(evidence_id) not in used_evidence_ids:
                            continue

                    title = citation.get("title")
                    publisher = citation.get("publisher")

                    if not isinstance(title, str) or not title.strip():
                        continue

                    if not isinstance(publisher, str) or not publisher.strip():
                        continue

                    source = {
                        "title": title,
                        "publisher": publisher,
                        "page": citation.get("page"),
                        "section": citation.get("section"),
                        "url": citation.get("url"),
                    }

                    source_key = (
                        source["title"],
                        source["publisher"],
                        source["page"],
                        source["section"],
                        source["url"],
                    )

                    if source_key not in seen_sources:
                        seen_sources.add(source_key)
                        sources.append(source)

        # Report only tools that the agent actually selected.
        tool_calls: list[dict[str, str]] = []

        tool_plan = result.get("tool_plan", [])
        tool_results = result.get("tool_results", {})

        if isinstance(tool_plan, list) and isinstance(tool_results, dict):
            for tool_name in tool_plan:
                if not isinstance(tool_name, str):
                    continue

                executed = tool_name in tool_results

                if tool_name == "document_search":
                    summary = (
                        "Document search completed."
                        if executed
                        else "Document search was not completed."
                    )

                elif tool_name == "knowledge_graph_query":
                    summary = (
                        "Knowledge graph query completed."
                        if executed
                        else "Knowledge graph query was not completed."
                    )

                elif tool_name == "complaint_record":
                    summary = "Complaint submission is not available yet."

                else:
                    summary = (
                        "Tool executed."
                        if executed
                        else "Tool was not executed."
                    )

                tool_calls.append(
                    {
                        "name": tool_name,
                        "status": "completed" if executed else "not_run",
                        "summary": summary,
                    }
                )

        # Save the original question and final answer.
        _remember_turn(
            conversation_history,
            history_lock,
            conversation_id,
            original_question,
            answer,
        )

        return {
            "answer": answer,
            "sources": sources,
            "tool_calls": tool_calls,
            "confirmation_required": False,
            "conversation_id": conversation_id,
        }

    def confirmation_handler(
        pending_action_id: str,
        details: ComplaintDetails,
    ) -> dict[str, Any]:
        """Keep complaint confirmation disabled until implemented."""

        raise BackendUnavailableError(
            "Complaint submission is not configured yet."
        )

    # Configure the existing API routes.
    app.state.chat_handler = chat_handler
    app.state.confirmation_handler = confirmation_handler

    return app


# Run with:
# uvicorn serendib_assistant.main:app --reload

app = create_integrated_app()