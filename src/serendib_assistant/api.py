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
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("serendib.api")

AnswerFunction = Callable[..., dict[str, Any]]
Rewriter = Callable[[str, list[dict[str, str]] | None], str]
MAX_TURNS = 10  # messages kept per conversation (5 questions and 5 answers)
MAX_CONVERSATIONS = 200  # newest conversations kept in memory; older ones dropped
MAX_FOLLOW_UP_WORDS = 12  # a follow-up is a short question
MAX_TOPIC_CHARS = 200  # how much of the earlier question is added to a follow-up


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


# ------------------------------------------------------------- follow-ups ----
# TEMPORARY: a Checkpoint 1 stand-in for rewrite.py (#9). When rewrite.py is
# merged, load_rewriter() uses it instead.
_FOLLOW_UP_START = re.compile(
    r"^\s*(what about|how about|and for|and what|and the|what if)\b", re.IGNORECASE
)
_FOLLOW_UP_WORD = re.compile(r"\b(it|its|same|those|these|they|them)\b", re.IGNORECASE)


def is_follow_up(message: str) -> bool:
    """A short question that points back ("Is it the same...?", "What about gold?")."""
    if len(message.split()) >= MAX_FOLLOW_UP_WORDS:
        return False
    return bool(_FOLLOW_UP_START.search(message) or _FOLLOW_UP_WORD.search(message))


def with_previous_question(message: str, history: list[dict[str, str]] | None) -> str:
    """Add the earlier stand-alone question to a follow-up.

    "Is it the same for all card types?" means nothing on its own. The topic is
    the last user message that was NOT itself a follow-up, so a third question
    in a row still gets the first one. The follow-up goes first, so a long
    earlier question cannot push it past what the embedding model reads.
    """
    if not is_follow_up(message):
        return message
    for item in reversed(history or []):
        content = item.get("content", "")
        if item.get("role") == "user" and content and not is_follow_up(content):
            return f"{message}\nEarlier question: {content[:MAX_TOPIC_CHARS]}"
    return message


def load_rewriter() -> Rewriter:
    """rewrite.py (#9) if it is merged, else with_previous_question.

    rewrite.py gives make_question_rewriter(chat_model), which returns
    rewrite_question(question, history) -> a stand-alone question.
    """
    try:
        from serendib_assistant.rewrite import make_question_rewriter
    except ModuleNotFoundError as exc:
        if exc.name != "serendib_assistant.rewrite":
            raise
        return with_previous_question
    from serendib_assistant.llm import create_chat_model

    return make_question_rewriter(create_chat_model())


# ------------------------------------------------------------ scope check ----
# Products and banks a question can name. If the question names one and the
# passages do not mention it, an answer would be about something else (for
# example a credit card rate given for a personal loan question). Each entry
# lists words that mean the same thing.
PRODUCTS: dict[str, list[str]] = {
    "loan": [r"loans?", r"(?<!cash )advances?"],
    "leasing": [r"leas(?:e|es|ing)"],
    "pawning": [r"pawn(?:ing)?", r"gold loans?"],
    "housing loan": [r"mortgages?", r"housing loans?", r"home loans?"],
    "credit card": [r"credit[- ]cards?"],
    "debit card": [r"debit[- ]cards?"],
    "fixed deposit": [r"fixed[- ]deposits?", r"term deposits?", r"FDs?"],
    "savings": [r"savings"],
    "current account": [r"current accounts?"],
    "overdraft": [r"overdrafts?"],
}
KNOWN_BANKS: dict[str, list[str]] = {
    "Serendib Bank": [r"serendib\s+bank"],
    "People's Bank": [r"people[’']?s\s+bank"],
    "Central Bank of Sri Lanka": [r"central\s+bank(?:\s+of\s+sri\s+lanka)?", r"cbsl"],
    "DFCC Bank": [r"dfcc"],
    "Amana Bank": [r"amana"],
    "MCB Bank": [r"mcb"],
    "Hatton National Bank": [r"hnb", r"hatton\s+national"],
    "Commercial Bank": [r"commercial\s+bank", r"combank"],
    "Bank of Ceylon": [r"bank\s+of\s+ceylon", r"boc"],
    "Sampath Bank": [r"sampath"],
    "National Savings Bank": [r"national\s+savings\s+bank", r"nsb"],
    "Public Bank": [r"public\s+bank"],
    "Seylan Bank": [r"seylan"],
    "Nations Trust Bank": [r"nations\s+trust", r"ntb"],
    "National Development Bank": [r"national\s+development\s+bank", r"ndb"],
    "Pan Asia Bank": [r"pan\s+asia"],
}
_COMPLAINT = re.compile(r"\bcomplain(?:t|ts|ing)?\b", re.IGNORECASE)


def _regex(patterns: Iterable[str]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.IGNORECASE)


def bank_patterns(institutions: Iterable[str] = ()) -> dict[str, list[str]]:
    """KNOWN_BANKS plus every institution in the chunks that none of them covers."""
    banks = {name: list(patterns) for name, patterns in KNOWN_BANKS.items()}
    for name in sorted({i.strip() for i in institutions if i and i.strip()}):
        if any(_regex(p).search(name) for p in banks.values()):
            continue
        words = [re.escape(word).replace("'", "[’']?") for word in name.split()]
        banks[name] = [r"\s+".join(words)]
    return banks


def unsupported_topic(
    question: str,
    texts: list[str],
    bank_texts: list[str] | None = None,
    banks: dict[str, list[str]] | None = None,
) -> str | None:
    """Return a product or bank the question names that the passages never mention.

    Products are looked up in `texts` (the passages the answer cites). Banks are
    looked up in `bank_texts` (all retrieved passages), so an answer that cites a
    CBSL guideline for a People's Bank question is not refused. Both default to
    the same list.
    """
    product_text = " ".join(texts)
    bank_text = product_text if bank_texts is None else " ".join(bank_texts)
    for name, patterns in PRODUCTS.items():
        regex = _regex(patterns)
        if regex.search(question) and not regex.search(product_text):
            return name
    for name, patterns in (banks or KNOWN_BANKS).items():
        regex = _regex(patterns)
        if regex.search(question) and not regex.search(bank_text):
            return name
    return None


def _passage_text(item: dict[str, Any]) -> str:
    keys = ("title", "publisher", "institution", "section", "text")
    return " ".join(str(item.get(key) or "") for key in keys)


def _institutions_in_chunks() -> list[str]:
    """Institutions in the chunk file, or none if it cannot be read."""
    from serendib_assistant.retrieval.chunks import ChunkFileError, load_chunks
    from serendib_assistant.retrieval.config import load_config

    try:
        return [chunk.institution for chunk in load_chunks(load_config().chunks_path)]
    except ChunkFileError:
        return []


# ------------------------------------------------------- Checkpoint 1 ask ----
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

    load_dotenv()  # the search settings in .env, the same ones build_index.py uses
    # Cache by question, so the pre-check below and the agent search only once.
    # lru_cache is thread-safe: requests never see another question's passages.
    document_search = lru_cache(maxsize=64)(create_document_search())
    banks = bank_patterns(_institutions_in_chunks())
    rewrite = load_rewriter()

    graph = build_agent(
        create_groq_services(
            document_search=document_search,
            knowledge_graph_query=no_graph,
            record_complaint=no_write,
        )
    )

    def refuse(summary: str) -> dict[str, Any]:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "pending_action": None,
            "tool_calls": [
                {"name": "document_search", "status": "ok", "summary": summary}
            ],
        }

    def answer(message: str, history=None, action=None) -> dict[str, Any]:
        if action:
            return {"answer": "Actions are not connected yet.", "tool_calls": []}
        question = rewrite(message, list(history or []))
        # A complaint is not a document question, so the scope check is skipped.
        check_scope = not _COMPLAINT.search(message)

        # Pre-check: if no passage found mentions the product or bank asked
        # about, refuse now, without calling the language model at all.
        found = document_search(question).get("evidence") or []
        found_texts = [_passage_text(item) for item in found]
        if check_scope and unsupported_topic(message, found_texts, banks=banks):
            return refuse(f"{len(found)} passages found; none covers this question.")

        result = run_agent(graph, {"question": question})
        text = result.get("final_answer") or REFUSAL_MESSAGE
        claims = result.get("claims", [])
        used = {cid for claim in claims for cid in claim.get("citation_ids", [])}
        keys = ("title", "publisher", "page", "section", "url")
        sources = [
            {key: c.get(key) for key in keys}
            for c in result.get("citations", [])
            if c.get("id") in used
        ]

        # Post-check: products in the cited passages, banks in all passages.
        used_evidence = {
            eid for claim in claims for eid in claim.get("evidence_ids", [])
        }
        cited_texts = [
            _passage_text(item)
            for item in result.get("evidence", [])
            if item.get("id") in used_evidence
        ]
        missing = check_scope and unsupported_topic(
            message, cited_texts, bank_texts=found_texts, banks=banks
        )
        if text != REFUSAL_MESSAGE and missing:
            logger.info("Refused: the cited passages do not mention %s.", missing)
            text = REFUSAL_MESSAGE
        if result.get("complaint_confirmation_required"):
            text = "Recording complaints is not connected yet."
        if text == REFUSAL_MESSAGE:
            sources = []
        return {
            "answer": text,
            "sources": sources,
            "tool_calls": _tool_calls(result),
            "pending_action": None,
        }

    return answer


def _tool_calls(result: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per tool the agent chose, with what it did."""
    results = result.get("tool_results") or {}
    rows = []
    for name in result.get("tool_plan", []):
        if name == "document_search":
            count = len((results.get(name) or {}).get("evidence") or [])
            rows.append({"name": name, "status": "ok", "summary": f"{count} passages"})
        elif name == "complaint_record":
            rows.append(
                {"name": name, "status": "not connected", "summary": "Nothing saved."}
            )
        else:
            rows.append(
                {"name": name, "status": "not connected", "summary": "No graph yet."}
            )
    if "validation_passed" in result:
        passed = bool(result.get("validation_passed"))
        rows.append(
            {
                "name": "evidence_validation",
                "status": "passed" if passed else "failed",
                "summary": f"penalty score {result.get('penalty_score', 0)}",
            }
        )
    return rows


def default_answer_function() -> AnswerFunction:
    """The full assistant (Part 6) if it is merged, else the Checkpoint 1 version.

    Only a missing project module (a part not merged yet) falls back. A missing
    library or an error inside a merged assistant.py stops the start-up, and
    /health shows why.
    """
    try:
        from serendib_assistant.assistant import build_assistant
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("serendib_assistant."):
            raise
        logger.warning("Using the Checkpoint 1 version (%s).", exc)
        return simple_answer_function()
    return build_assistant().ask


def _not_ready_hint(error_type: str, error: str) -> str:
    if error_type in {"ChunkFileError", "IndexNotReadyError", "FileNotFoundError"}:
        return "Run scripts/ingest_documents.py and scripts/build_index.py."
    if "GROQ_API_KEY" in error:
        return "Add your GROQ_API_KEY to .env and restart the server."
    return "Check the server window for the error."


# --------------------------------------------------------------------- app ----
def create_app(
    answer_function: AnswerFunction | None = None,
    loader: Callable[[], AnswerFunction] = default_answer_function,
) -> FastAPI:
    """Make the app. Tests pass a fake answer_function; the server loads it."""
    state: dict[str, Any] = {"answer": answer_function, "error": None, "hint": ""}
    conversations: OrderedDict[str, list[dict[str, str]]] = OrderedDict()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["answer"] is None:
            try:
                state["answer"] = loader()
            except Exception as exc:  # for example: index not built, no key
                state["error"] = f"{type(exc).__name__}: {exc}"
                state["hint"] = _not_ready_hint(type(exc).__name__, str(exc))
                logger.error("Assistant not ready: %s", state["error"])
        yield

    app = FastAPI(title="Serendib Bank AI Assistant", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        # A short text the page can show, without repeating the user's input.
        fields = sorted({".".join(map(str, e["loc"][1:])) for e in exc.errors()})
        detail = "The request is not valid: " + (", ".join(fields) or "body") + "."
        return JSONResponse(status_code=422, content={"detail": detail})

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
                + ". "
                + (state["hint"] or "Please wait a moment."),
            )
        message = request.message.strip()
        if not message and request.action is None:
            raise HTTPException(422, detail="Please type a question.")

        conversation_id = request.conversation_id or uuid.uuid4().hex
        history = conversations.setdefault(conversation_id, [])
        conversations.move_to_end(conversation_id)
        while len(conversations) > MAX_CONVERSATIONS:
            conversations.popitem(last=False)  # forget the oldest conversation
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

        if message:  # an action-only turn (Confirm/Cancel) is not a chat turn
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
