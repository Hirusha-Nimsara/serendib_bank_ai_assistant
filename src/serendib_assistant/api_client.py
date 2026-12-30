
"""HTTP client used by the Streamlit interface to communicate with FastAPI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import requests

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
HEALTH_TIMEOUT_SECONDS = 3.0
CHAT_TIMEOUT_SECONDS = 90.0
CONFIRMATION_TIMEOUT_SECONDS = 30.0
CANCELLATION_TIMEOUT_SECONDS = 30.0


class ApiError(Exception):
    """The backend could not be reached or returned something unusable."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class ChatReply:
    """A parsed answer from the chat or confirmation endpoint."""

    answer: str
    conversation_id: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    confirmation_required: bool = False
    pending_action_id: str | None = None
    pending_action: dict[str, Any] | None = None


@dataclass
class CancellationReply:
    """A parsed response from the action cancellation endpoint."""

    status: str
    conversation_id: str


def get_base_url() -> str:
    """Read the backend address from API_BASE_URL or use the local default."""
    return os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/")


def check_health(base_url: str, timeout: float = HEALTH_TIMEOUT_SECONDS) -> bool:
    """Return True only if GET /health answers with HTTP 200."""
    try:
        response = requests.get(f"{base_url}/health", timeout=timeout)
    except requests.RequestException:
        return False

    return response.status_code == 200


def _error_text(response: requests.Response) -> str:
    """Extract a readable message from an API error response."""
    try:
        body = response.json()
        detail = body.get("detail") if isinstance(body, dict) else None
    except (ValueError, AttributeError):
        detail = None

    if isinstance(detail, str) and detail:
        return detail

    return f"Request failed (HTTP {response.status_code})."


def _dict_list(value: Any) -> list[dict[str, Any]]:
    """Keep only dictionary items from a backend list."""
    if not isinstance(value, list):
        return []

    return [item for item in value if isinstance(item, dict)]


def _parse_reply(response: requests.Response) -> ChatReply:
    """Validate and parse a successful chat or confirmation response."""
    if not response.ok:
        raise ApiError(_error_text(response), status=response.status_code)

    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError("The API sent a reply that is not valid JSON.") from exc

    if not isinstance(data, dict):
        raise ApiError("The API reply has no 'answer' text.")

    answer = data.get("answer")
    if not isinstance(answer, str):
        raise ApiError("The API reply has no 'answer' text.")

    conversation_id = data.get("conversation_id")
    confirmation_required = data.get("confirmation_required", False)
    pending_action_id = data.get("pending_action_id")
    pending_action = data.get("pending_action")

    if not isinstance(confirmation_required, bool):
        raise ApiError("The API returned an invalid confirmation status.")

    if pending_action_id is not None and not isinstance(pending_action_id, str):
        raise ApiError("The API returned an invalid pending action ID.")

    if pending_action is not None and not isinstance(pending_action, dict):
        raise ApiError("The API returned invalid pending action details.")

    return ChatReply(
        answer=answer,
        conversation_id=(conversation_id if isinstance(conversation_id, str) else None),
        sources=_dict_list(data.get("sources")),
        tool_calls=_dict_list(data.get("tool_calls")),
        confirmation_required=confirmation_required,
        pending_action_id=pending_action_id,
        pending_action=pending_action,
    )


def _parse_cancellation(response: requests.Response) -> CancellationReply:
    """Validate and parse a successful cancellation response."""
    if not response.ok:
        raise ApiError(_error_text(response), status=response.status_code)

    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError(
            "The API sent a cancellation reply that is not valid JSON."
        ) from exc

    if not isinstance(data, dict):
        raise ApiError("The API returned an invalid cancellation reply.")

    status = data.get("status")
    conversation_id = data.get("conversation_id")

    if status != "cancelled":
        raise ApiError("The API did not confirm that the action was cancelled.")

    if not isinstance(conversation_id, str) or not conversation_id:
        raise ApiError("The API returned an invalid cancellation conversation ID.")

    return CancellationReply(
        status=status,
        conversation_id=conversation_id,
    )


def _post(
    url: str,
    payload: dict[str, Any],
    timeout: float,
) -> requests.Response:
    """Send a POST request and convert network failures into ApiError."""
    try:
        return requests.post(url, json=payload, timeout=timeout)
    except requests.Timeout as exc:
        raise ApiError("The API took too long to answer. Please try again.") from exc
    except requests.RequestException as exc:
        raise ApiError(
            "The API is unavailable. Start the FastAPI server and try again."
        ) from exc


def send_message(
    base_url: str,
    message: str,
    conversation_id: str | None = None,
    timeout: float = CHAT_TIMEOUT_SECONDS,
) -> ChatReply:
    """Send a message to POST /api/chat."""
    payload: dict[str, Any] = {"message": message}

    if conversation_id:
        payload["conversation_id"] = conversation_id

    response = _post(
        f"{base_url}/api/chat",
        payload,
        timeout,
    )

    return _parse_reply(response)


def confirm_action(
    base_url: str,
    pending_action_id: str,
    conversation_id: str,
    timeout: float = CONFIRMATION_TIMEOUT_SECONDS,
) -> ChatReply:
    """Confirm a pending action through POST /api/actions/confirm."""
    payload = {
        "pending_action_id": pending_action_id,
        "conversation_id": conversation_id,
    }

    response = _post(
        f"{base_url}/api/actions/confirm",
        payload,
        timeout,
    )

    return _parse_reply(response)


def cancel_action(
    base_url: str,
    pending_action_id: str,
    conversation_id: str,
    timeout: float = CANCELLATION_TIMEOUT_SECONDS,
) -> CancellationReply:
    """Cancel a pending action through POST /api/actions/cancel."""
    payload = {
        "pending_action_id": pending_action_id,
        "conversation_id": conversation_id,
    }

    response = _post(
        f"{base_url}/api/actions/cancel",
        payload,
        timeout,
    )

    return _parse_cancellation(response)
