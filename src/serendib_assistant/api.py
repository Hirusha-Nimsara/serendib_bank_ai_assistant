
"""FastAPI backend for the Serendib Bank AI Assistant."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ACTION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
PENDING_ACTION_TTL_SECONDS = 300


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ComplaintDetails(StrictModel):
    """Synthetic complaint details displayed before the user confirms."""

    category: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=2000)


class Source(StrictModel):
    title: str = Field(max_length=500)
    publisher: str = Field(max_length=300)
    page: int | None = Field(default=None, ge=1)
    section: str | None = Field(default=None, max_length=500)
    url: str | None = Field(default=None, max_length=2048)


class ToolCall(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    status: str = Field(min_length=1, max_length=40)
    summary: str = Field(max_length=1000)


class ChatRequest(StrictModel):
    """Incoming chat request from the Streamlit frontend."""

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=64)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be empty.")
        return value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        if value is not None and not CONVERSATION_ID_RE.fullmatch(value):
            raise ValueError(
                "conversation_id must be 1–64 letters, digits, underscores, "
                "or hyphens and start with a letter or digit."
            )
        return value


class ConfirmationRequest(StrictModel):
    """Confirm a server-issued pending action within its original conversation."""

    pending_action_id: str = Field(min_length=32, max_length=32)
    conversation_id: str = Field(min_length=1, max_length=64)

    @field_validator("pending_action_id")
    @classmethod
    def validate_action_id(cls, value: str) -> str:
        if not ACTION_ID_RE.fullmatch(value):
            raise ValueError("pending_action_id is invalid.")
        return value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        if not CONVERSATION_ID_RE.fullmatch(value):
            raise ValueError(
                "conversation_id must be 1–64 letters, digits, underscores, "
                "or hyphens and start with a letter or digit."
            )
        return value


class CancellationRequest(StrictModel):
    """Cancel a pending action belonging to the requesting conversation."""

    pending_action_id: str = Field(min_length=32, max_length=32)
    conversation_id: str = Field(min_length=1, max_length=64)

    @field_validator("pending_action_id")
    @classmethod
    def validate_action_id(cls, value: str) -> str:
        if not ACTION_ID_RE.fullmatch(value):
            raise ValueError("pending_action_id is invalid.")
        return value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        if not CONVERSATION_ID_RE.fullmatch(value):
            raise ValueError(
                "conversation_id must be 1–64 letters, digits, underscores, "
                "or hyphens and start with a letter or digit."
            )
        return value


class ChatResponse(StrictModel):
    """Response returned to the Streamlit frontend."""

    answer: str
    conversation_id: str
    sources: list[Source] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    confirmation_required: bool = False
    pending_action_id: str | None = None
    pending_action: ComplaintDetails | None = None


class ConfirmationResponse(StrictModel):
    answer: str
    conversation_id: str
    sources: list[Source] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    confirmation_required: bool = False
    pending_action_id: str | None = None


class CancellationResponse(StrictModel):
    """Response returned after a pending action is cancelled."""

    status: str
    conversation_id: str


ChatHandler = Callable[[ChatRequest], dict[str, Any]]
ConfirmationHandler = Callable[[str, ComplaintDetails], dict[str, Any]]


class InvalidRequestError(ValueError):
    """A handler rejected a semantically invalid request (HTTP 400)."""


class RateLimitError(RuntimeError):
    """An upstream service is temporarily rate limited (HTTP 429)."""


class BackendUnavailableError(RuntimeError):
    """A required backend service is unavailable (HTTP 503)."""


@dataclass(frozen=True)
class PendingAction:
    conversation_id: str
    details: ComplaintDetails
    created_at: float


def _model_list(model: type[BaseModel], value: Any) -> list[BaseModel]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Expected a list in handler response.")
    return [model.model_validate(item) for item in value]


def create_app(
    chat_handler: ChatHandler | None = None,
    confirmation_handler: ConfirmationHandler | None = None,
    *,
    pending_action_ttl: int = PENDING_ACTION_TTL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Create the API application with injectable handlers and volatile state.

    Pending proposals are stored in process memory and expire after the
    configured TTL. No complaint persistence is implemented here.
    """

    if pending_action_ttl <= 0:
        raise ValueError("pending_action_ttl must be greater than zero.")

    app = FastAPI(
        title="Serendib Bank AI Assistant API",
        version="1.0.0",
        description="Backend API for the university banking assistant project.",
    )

    app.state.chat_handler = chat_handler
    app.state.confirmation_handler = confirmation_handler
    app.state.pending_actions = {}
    app.state.pending_actions_lock = threading.Lock()
    app.state.pending_action_ttl = pending_action_ttl
    app.state.clock = clock

    @app.get("/health")
    def health() -> dict[str, str]:
        """Check whether the API process is responding."""
        return {"status": "ok"}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Process one chat message using the configured application handler."""

        handler = app.state.chat_handler

        if handler is None:
            raise HTTPException(
                status_code=503,
                detail="The chat service is not configured yet.",
            )

        try:
            result = handler(request)

            if not isinstance(result, dict):
                raise TypeError("Chat handler must return a dictionary.")

            answer = result.get("answer")
            if not isinstance(answer, str):
                raise TypeError("Chat handler must return an answer string.")

            returned_id = result.get("conversation_id")
            conversation_id = (
                returned_id
                if isinstance(returned_id, str) and returned_id
                else request.conversation_id or str(uuid4())
            )

            if not CONVERSATION_ID_RE.fullmatch(conversation_id):
                raise ValueError("Handler returned an invalid conversation ID.")

            confirmation_required = result.get("confirmation_required", False)
            if not isinstance(confirmation_required, bool):
                raise ValueError("confirmation_required must be a boolean.")

            action_id = None
            pending_details = None

            if confirmation_required:
                if result.get("pending_action_id"):
                    raise ValueError("Handlers cannot choose pending action IDs.")

                raw_details = result.get("pending_action")
                if not isinstance(raw_details, dict):
                    raise ValueError(
                        "A confirmation response needs exact pending_action details."
                    )

                pending_details = ComplaintDetails.model_validate(raw_details)
                action_id = uuid4().hex

                # Remove expired proposals before storing a new one.
                now = app.state.clock()

                with app.state.pending_actions_lock:
                    expired_ids = [
                        existing_id
                        for existing_id, pending in app.state.pending_actions.items()
                        if now - pending.created_at >= app.state.pending_action_ttl
                    ]

                    for expired_id in expired_ids:
                        del app.state.pending_actions[expired_id]

                    app.state.pending_actions[action_id] = PendingAction(
                        conversation_id,
                        pending_details,
                        now,
                    )

            return ChatResponse(
                answer=answer,
                conversation_id=conversation_id,
                sources=_model_list(Source, result.get("sources", [])),
                tool_calls=_model_list(ToolCall, result.get("tool_calls", [])),
                confirmation_required=confirmation_required,
                pending_action_id=action_id,
                pending_action=pending_details,
            )

        except InvalidRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RateLimitError as exc:
            raise HTTPException(
                status_code=429,
                detail="The assistant is busy. Please try again shortly.",
                headers={"Retry-After": "2"},
            ) from exc
        except BackendUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail="The assistant service is temporarily unavailable.",
            ) from exc
        except (ValueError, TypeError) as exc:
            logger.info("Invalid chat handler response: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="The assistant returned an invalid response.",
            ) from exc
        except Exception as exc:
            logger.exception("Chat request failed")
            raise HTTPException(
                status_code=500,
                detail="The assistant could not process this request.",
            ) from exc

    @app.post("/api/actions/confirm", response_model=ConfirmationResponse)
    def confirm_action(request: ConfirmationRequest) -> ConfirmationResponse:
        """Confirm a pending action belonging to the requesting conversation."""

        handler = app.state.confirmation_handler

        if handler is None:
            raise HTTPException(
                status_code=503,
                detail="The confirmation service is not configured yet.",
            )

        now = app.state.clock()

        with app.state.pending_actions_lock:
            pending = app.state.pending_actions.get(request.pending_action_id)

            if pending is None:
                raise HTTPException(
                    status_code=404,
                    detail="Pending action not found.",
                )

            # Verify conversation ownership before consuming the action.
            if pending.conversation_id != request.conversation_id:
                raise HTTPException(
                    status_code=404,
                    detail="Pending action not found.",
                )

            # Expire at the exact TTL boundary.
            if now - pending.created_at >= app.state.pending_action_ttl:
                del app.state.pending_actions[request.pending_action_id]
                raise HTTPException(
                    status_code=409,
                    detail="Pending action expired. Submit the request again.",
                )

            # Consume before calling the handler to prevent replay.
            del app.state.pending_actions[request.pending_action_id]

        try:
            result = handler(request.pending_action_id, pending.details)

            if not isinstance(result, dict):
                raise TypeError("Confirmation handler must return a dictionary.")

            answer = result.get("answer")
            if not isinstance(answer, str):
                raise TypeError("Confirmation handler must return an answer string.")

            returned_id = result.get(
                "conversation_id",
                pending.conversation_id,
            )

            if not isinstance(returned_id, str) or not CONVERSATION_ID_RE.fullmatch(
                returned_id
            ):
                raise ValueError(
                    "Confirmation handler returned invalid conversation ID."
                )

            return ConfirmationResponse(
                answer=answer,
                conversation_id=returned_id,
                sources=_model_list(Source, result.get("sources", [])),
                tool_calls=_model_list(ToolCall, result.get("tool_calls", [])),
            )

        except Exception as exc:
            logger.exception("Confirmation request failed")
            raise HTTPException(
                status_code=500,
                detail="The assistant could not process this confirmation.",
            ) from exc

    @app.post("/api/actions/cancel", response_model=CancellationResponse)
    def cancel_action(request: CancellationRequest) -> CancellationResponse:
        """Cancel a pending action belonging to the requesting conversation."""

        now = app.state.clock()

        with app.state.pending_actions_lock:
            pending = app.state.pending_actions.get(request.pending_action_id)

            if pending is None:
                raise HTTPException(
                    status_code=404,
                    detail="Pending action not found.",
                )

            # Do not allow another conversation to cancel this action.
            if pending.conversation_id != request.conversation_id:
                raise HTTPException(
                    status_code=404,
                    detail="Pending action not found.",
                )

            # Expired actions cannot be cancelled or confirmed.
            if now - pending.created_at >= app.state.pending_action_ttl:
                del app.state.pending_actions[request.pending_action_id]
                raise HTTPException(
                    status_code=409,
                    detail="Pending action expired.",
                )

            # Remove the action from server memory.
            # A later confirmation attempt will receive HTTP 404.
            del app.state.pending_actions[request.pending_action_id]

        return CancellationResponse(
            status="cancelled",
            conversation_id=request.conversation_id,
        )

    return app


# Allows: uvicorn serendib_assistant.api:app --reload
# The real chat handler will be injected during application integration.
app = create_app()
