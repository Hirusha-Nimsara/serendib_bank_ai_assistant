"""FastAPI backend (R6): the Streamlit page talks to this server.

Run from the repository root (the folder with README.md):

    uvicorn serendib_assistant.api:app --app-dir src --port 8000

Endpoints (contract C5, the same shape as src/serendib_assistant/api_client.py):

    GET  /health    -> {"status": "ok"}, or HTTP 503 while not ready
    POST /api/chat  -> {"message", "conversation_id", "action"}
                       returns {"answer", "conversation_id", "sources",
                                "tool_calls", "pending_action"}

The models and indexes load ONCE when the server starts (that takes a while),
not on every question. The server keeps each conversation's last messages in
memory, so follow-up questions can be rewritten.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("serendib.api")

AnswerFunction = Callable[..., dict[str, Any]]
MAX_TURNS = 10  # messages kept per conversation (5 questions and 5 answers)


class ChatAction(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    decision: Literal["confirm", "cancel"]


class ChatRequest(BaseModel):
    message: str = Field(default="", max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)
    action: ChatAction | None = None


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    sources: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    pending_action: dict[str, Any] | None = None


# Words that usually point back to the previous question ("Is it the same...?").
_FOLLOW_UP = re.compile(r"\b(it|its|that|this|same|those|these|they|them)\b", re.I)


def with_previous_question(message: str, history: list[dict[str, str]] | None) -> str:
    """Checkpoint 1 stand-in for rewrite.py: add the last question to a follow-up.

    "Is it the same for all card types?" means nothing on its own, so the search
    and the model also get the question before it. A new question without such
    words is sent as it is.
    """
    previous = [m["content"] for m in history or [] if m.get("role") == "user"]
    if not previous or not _FOLLOW_UP.search(message):
        return message
    return f"Previous question: {previous[-1]}\nFollow-up question: {message}"


# Products and banks a question can name. If the question names one and none of
# the passages the answer cites mentions it, the answer is about something else
# (for example a credit card rate given for a personal loan question).
_PRODUCTS = {
    "loan": r"loans?",
    "leasing": r"leas(?:e|es|ing)",
    "pawning": r"pawn(?:ing)?",
    "mortgage": r"mortgages?",
    "credit card": r"credit[- ]cards?",
    "debit card": r"debit[- ]cards?",
    "fixed deposit": r"fixed[- ]deposits?",
    "savings": r"savings?",
    "current account": r"current accounts?",
    "overdraft": r"overdrafts?",
}
_BANKS = {
    "Serendib Bank": r"serendib",
    "People's Bank": r"people'?s bank",
    "DFCC Bank": r"dfcc",
    "Amana Bank": r"amana",
    "MCB Bank": r"\bmcb\b",
    "HNB": r"\bhnb\b|hatton national",
}


def unsupported_topic(question: str, cited_texts: list[str]) -> str | None:
    """Return a product or bank the question names but no cited passage mentions."""
    evidence = " ".join(cited_texts).lower()
    for name, pattern in {**_PRODUCTS, **_BANKS}.items():
        regex = re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)
        if regex.search(question) and not regex.search(evidence):
            return name
    return None


def simple_answer_function() -> AnswerFunction:
    """Checkpoint 1 version: hybrid search + Groq answer, no graph, no actions.

    Used only while assistant.py (Part 6) is not merged yet. It uses the
    LangGraph agent that is already in the repo, with the real document search.
    """
    from serendib_assistant.agent import build_agent, run_agent
    from serendib_assistant.llm import create_groq_services
    from serendib_assistant.retrieval.service import create_document_search
    from serendib_assistant.validation import REFUSAL_MESSAGE

    def no_graph(question: str) -> dict[str, Any]:
        return {"facts": [], "evidence": [], "citations": []}

    def no_write(payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("The complaint action is not connected yet.")

    search = create_document_search()
    last_search: dict[str, Any] = {}

    def document_search(question: str) -> dict[str, Any]:
        # Remember the last result, so the pre-check below and the agent
        # search only once for the same question.
        if last_search.get("question") != question:
            last_search.update(question=question, result=search(question))
        return last_search["result"]

    graph = build_agent(create_groq_services(
        document_search=document_search,
        knowledge_graph_query=no_graph,
        record_complaint=no_write,
    ))

    def answer(message: str, history=None, action=None) -> dict[str, Any]:
        if action:
            return {"answer": "Actions are not connected yet.", "tool_calls": []}
        question = with_previous_question(message, history)
        # Pre-check: if no passage found mentions the product or bank asked
        # about, refuse now, without calling the language model at all.
        found = document_search(question).get("evidence") or []
        found_texts = [
            " ".join(str(e.get(k) or "") for k in ("title", "publisher", "text"))
            for e in found
        ]
        if unsupported_topic(message, found_texts):
            return {"answer": REFUSAL_MESSAGE, "sources": [], "pending_action": None,
                    "tool_calls": [{"name": "document_search", "status": "ok",
                                    "summary": "No passage covers this question."}]}
        result = run_agent(graph, {"question": question})
        text = result.get("final_answer") or REFUSAL_MESSAGE
        used = {cid for claim in result.get("claims", [])
                for cid in claim.get("citation_ids", [])}
        keys = ("title", "publisher", "page", "section", "url")
        sources = [
            {key: c.get(key) for key in keys}
            for c in result.get("citations", []) if c.get("id") in used
        ]
        tools = [{"name": name, "status": "ok", "summary": ""}
                 for name in result.get("tool_plan", [])]
        used_evidence = {eid for claim in result.get("claims", [])
                         for eid in claim.get("evidence_ids", [])}
        cited_texts = [
            " ".join(str(e.get(k) or "") for k in ("title", "publisher", "text"))
            for e in result.get("evidence", []) if e.get("id") in used_evidence
        ]
        missing = unsupported_topic(message, cited_texts)
        if text != REFUSAL_MESSAGE and missing:
            logger.info("Refused: the cited passages do not mention %s.", missing)
            text = REFUSAL_MESSAGE
        if result.get("complaint_confirmation_required"):
            text = "Recording complaints is not connected yet."
        if text == REFUSAL_MESSAGE:
            sources = []
        return {"answer": text, "sources": sources, "tool_calls": tools,
                "pending_action": None}

    return answer


def default_answer_function() -> AnswerFunction:
    """The full assistant (Part 6) if it is merged, else the Checkpoint 1 version."""
    try:
        from serendib_assistant.assistant import build_assistant

        return build_assistant().ask
    except ImportError as exc:  # a part is not merged into main yet
        logger.warning("Using the Checkpoint 1 version (%s).", exc)
        return simple_answer_function()


def create_app(
    answer_function: AnswerFunction | None = None,
    loader: Callable[[], AnswerFunction] = default_answer_function,
) -> FastAPI:
    """Make the app. Tests pass a fake answer_function; the server loads it."""
    state: dict[str, Any] = {"answer": answer_function, "error": None}
    conversations: dict[str, list[dict[str, str]]] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["answer"] is None:
            try:
                state["answer"] = loader()
            except Exception as exc:  # for example: index not built, no key
                state["error"] = f"{type(exc).__name__}: {exc}"
                logger.error("Assistant not ready: %s", state["error"])
        yield

    app = FastAPI(title="Serendib Bank AI Assistant", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        if state["answer"] is None:
            raise HTTPException(503, detail=state["error"] or "Still starting.")
        return {"status": "ok"}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        answer = state["answer"]
        if answer is None:
            raise HTTPException(
                503,
                detail="The assistant is not ready: "
                + (state["error"] or "starting").rstrip(".")
                + ". Check the server window (did you run scripts/build_index.py?).",
            )
        message = request.message.strip()
        if not message and request.action is None:
            raise HTTPException(422, detail="Please type a question.")

        conversation_id = request.conversation_id or uuid.uuid4().hex
        history = conversations.setdefault(conversation_id, [])
        action = request.action.model_dump() if request.action else None
        try:
            reply = answer(message, history=list(history), action=action)
        except Exception as exc:
            # Log the details for us; never send a stack trace or key to the page.
            logger.exception("Chat request failed")
            raise HTTPException(
                502,
                detail="The assistant could not answer right now (the language "
                "model may be busy). Please try again in a minute.",
            ) from exc

        if message:
            history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": reply.get("answer", "")})
        del history[:-MAX_TURNS]

        return ChatResponse(
            answer=reply.get("answer", ""),
            conversation_id=conversation_id,
            sources=reply.get("sources") or [],
            tool_calls=reply.get("tool_calls") or [],
            pending_action=reply.get("pending_action"),
        )

    return app


app = create_app()
