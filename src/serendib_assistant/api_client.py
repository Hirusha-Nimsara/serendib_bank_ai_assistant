"""Small HTTP client that the Streamlit interface uses to call the FastAPI backend.

The Streamlit app never talks to the language model directly. It only sends the
user's message to the backend and shows what comes back: the answer, the
sources and the tool calls.

Backend contract (to be implemented in FastAPI):

    GET  /health    -> {"status": "ok"}
    POST /api/chat  -> {"message": str, "conversation_id": str | None}
                       returns {"answer": str,
                                "conversation_id": str | None,
                                "sources": [{"title", "publisher", "page",
                                             "section", "url"}],
                                "tool_calls": [{"name", "status", "summary"}]}
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import requests

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
HEALTH_TIMEOUT_SECONDS = 3.0
CHAT_TIMEOUT_SECONDS = 90.0


class ApiError(Exception):
    """The backend could not be reached or returned something we cannot use."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class ChatReply:
    """A parsed answer from POST /api/chat."""

    answer: str
    conversation_id: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def get_base_url() -> str:
    """Read the backend address from API_BASE_URL (set in .env) or use the default."""
    return os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/")


def check_health(base_url: str, timeout: float = HEALTH_TIMEOUT_SECONDS) -> bool:
    """Return True only if GET /health answers with HTTP 200."""
    try:
        response = requests.get(f"{base_url}/health", timeout=timeout)
    except requests.RequestException:
        return False
    return response.status_code == 200


def _error_text(response: requests.Response) -> str:
    """Pick a short, readable message from an error response."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail:
        return detail
    return f"Request failed (HTTP {response.status_code})."


def _dict_list(value: Any) -> list[dict[str, Any]]:
    """Keep only dict items, so an odd backend reply cannot break the page."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def send_message(
    base_url: str,
    message: str,
    conversation_id: str | None = None,
    timeout: float = CHAT_TIMEOUT_SECONDS,
) -> ChatReply:
    """Send one user message to POST /api/chat and return the parsed reply."""
    payload: dict[str, Any] = {"message": message}
    if conversation_id:
        payload["conversation_id"] = conversation_id

    try:
        response = requests.post(
            f"{base_url}/api/chat", json=payload, timeout=timeout
        )
    except requests.Timeout as exc:
        raise ApiError(
            "The API took too long to answer. Please try again."
        ) from exc
    except requests.RequestException as exc:
        raise ApiError(
            "The API is unavailable. Start the FastAPI server and try again."
        ) from exc

    if not response.ok:
        raise ApiError(_error_text(response), status=response.status_code)

    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError("The API sent a reply that is not valid JSON.") from exc

    answer = data.get("answer") if isinstance(data, dict) else None
    if not isinstance(answer, str):
        raise ApiError("The API reply has no 'answer' text.")

    returned_id = data.get("conversation_id")
    return ChatReply(
        answer=answer,
        conversation_id=returned_id if isinstance(returned_id, str) else None,
        sources=_dict_list(data.get("sources")),
        tool_calls=_dict_list(data.get("tool_calls")),
    )
