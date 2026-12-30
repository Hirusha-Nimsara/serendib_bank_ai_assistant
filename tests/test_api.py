
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from serendib_assistant.api import (
    BackendUnavailableError,
    RateLimitError,
    create_app,
)


def test_health_endpoint():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_endpoint_returns_expected_response():
    def fake_handler(request):
        return {
            "answer": f"Received: {request.message}",
            "conversation_id": request.conversation_id,
            "sources": [
                {
                    "title": "Test document",
                    "publisher": "Test Bank",
                    "page": 1,
                }
            ],
            "tool_calls": [
                {
                    "name": "document_search",
                    "status": "success",
                    "summary": "Found evidence.",
                }
            ],
        }

    client = TestClient(create_app(fake_handler))

    response = client.post(
        "/api/chat",
        json={
            "message": "What are the bank fees?",
            "conversation_id": "test-conversation",
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["answer"] == "Received: What are the bank fees?"
    assert data["conversation_id"] == "test-conversation"
    assert data["sources"][0]["title"] == "Test document"
    assert data["tool_calls"][0]["name"] == "document_search"
    assert data["confirmation_required"] is False


def test_chat_generates_conversation_id():
    client = TestClient(create_app(lambda request: {"answer": "Hello"}))

    response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 200
    assert response.json()["conversation_id"]


def test_chat_rejects_empty_message():
    client = TestClient(create_app(lambda request: {"answer": "Hello"}))

    response = client.post("/api/chat", json={"message": "   "})

    assert response.status_code == 422


def test_chat_rejects_invalid_conversation_id():
    client = TestClient(create_app(lambda request: {"answer": "Hello"}))

    response = client.post(
        "/api/chat",
        json={"message": "Hello", "conversation_id": "../bad"},
    )

    assert response.status_code == 422
    assert "conversation_id" in response.json()["detail"][0]["loc"]


def test_chat_rejects_unknown_fields_and_overlong_message():
    client = TestClient(create_app(lambda request: {"answer": "Hello"}))

    assert (
        client.post(
            "/api/chat",
            json={"message": "Hello", "confirmed": True},
        ).status_code
        == 422
    )

    assert (
        client.post(
            "/api/chat",
            json={"message": "x" * 4001},
        ).status_code
        == 422
    )


def test_confirmation_proposal_returns_exact_details_and_opaque_id():
    app = create_app(
        lambda request: {
            "answer": "Review this synthetic complaint before confirmation.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Synthetic complaint text",
            },
        },
        lambda action_id, details: {"answer": "Recorded synthetic complaint."},
    )

    client = TestClient(app)

    response = client.post(
        "/api/chat",
        json={"message": "Record a complaint"},
    )

    data = response.json()

    assert response.status_code == 200
    assert data["confirmation_required"] is True
    assert data["pending_action"] == {
        "category": "Service",
        "description": "Synthetic complaint text",
    }
    assert len(data["pending_action_id"]) == 32
    assert data["conversation_id"]
    assert (
        app.state.pending_actions[data["pending_action_id"]].details.description
        == "Synthetic complaint text"
    )


def test_confirm_uses_server_held_details_and_is_single_use():
    calls = []

    app = create_app(
        lambda request: {
            "answer": "Please confirm.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Exact text",
            },
        },
        lambda action_id, details: (
            calls.append((action_id, details.model_dump())) or {"answer": "Recorded."}
        ),
    )

    client = TestClient(app)

    proposal = client.post(
        "/api/chat",
        json={"message": "Record this"},
    ).json()

    confirmation_payload = {
        "pending_action_id": proposal["pending_action_id"],
        "conversation_id": proposal["conversation_id"],
    }

    confirmed = client.post(
        "/api/actions/confirm",
        json=confirmation_payload,
    )

    assert confirmed.status_code == 200

    assert calls == [
        (
            proposal["pending_action_id"],
            {
                "category": "Service",
                "description": "Exact text",
            },
        )
    ]

    replay = client.post(
        "/api/actions/confirm",
        json=confirmation_payload,
    )

    assert replay.status_code == 404


def test_confirmation_rejects_wrong_conversation_without_consuming_action():
    calls = []

    app = create_app(
        lambda request: {
            "answer": "Please confirm.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Exact text",
            },
        },
        lambda action_id, details: calls.append(action_id) or {"answer": "Recorded."},
    )

    client = TestClient(app)

    proposal = client.post(
        "/api/chat",
        json={"message": "Record this"},
    ).json()

    wrong_conversation = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": proposal["pending_action_id"],
            "conversation_id": "another-conversation",
        },
    )

    assert wrong_conversation.status_code == 404
    assert calls == []

    correct_conversation = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": proposal["pending_action_id"],
            "conversation_id": proposal["conversation_id"],
        },
    )

    assert correct_conversation.status_code == 200
    assert len(calls) == 1


def test_confirmation_unknown_or_expired_action_statuses():
    now = [10.0]

    app = create_app(
        lambda request: {
            "answer": "Please confirm.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Exact text",
            },
        },
        lambda action_id, details: {"answer": "Recorded."},
        pending_action_ttl=5,
        clock=lambda: now[0],
    )

    client = TestClient(app)

    unknown = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": "0" * 32,
            "conversation_id": "test-conversation",
        },
    )

    assert unknown.status_code == 404

    proposal = client.post(
        "/api/chat",
        json={
            "message": "Record this",
            "conversation_id": "test-conversation",
        },
    ).json()

    now[0] = 16.0

    expired = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": proposal["pending_action_id"],
            "conversation_id": proposal["conversation_id"],
        },
    )

    assert expired.status_code == 409


def test_confirmation_expires_at_exact_ttl_boundary():
    now = [10.0]

    app = create_app(
        lambda request: {
            "answer": "Please confirm.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Exact text",
            },
        },
        lambda action_id, details: {"answer": "Recorded."},
        pending_action_ttl=5,
        clock=lambda: now[0],
    )

    client = TestClient(app)

    proposal = client.post(
        "/api/chat",
        json={
            "message": "Record this",
            "conversation_id": "boundary-test",
        },
    ).json()

    now[0] = 15.0

    response = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": proposal["pending_action_id"],
            "conversation_id": proposal["conversation_id"],
        },
    )

    assert response.status_code == 409
    assert proposal["pending_action_id"] not in app.state.pending_actions


def test_expired_pending_actions_are_cleaned_up_when_new_proposal_is_created():
    now = [10.0]

    app = create_app(
        lambda request: {
            "answer": "Please confirm.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Exact text",
            },
        },
        lambda action_id, details: {"answer": "Recorded."},
        pending_action_ttl=5,
        clock=lambda: now[0],
    )

    client = TestClient(app)

    first_proposal = client.post(
        "/api/chat",
        json={
            "message": "First proposal",
            "conversation_id": "cleanup-test",
        },
    ).json()

    first_action_id = first_proposal["pending_action_id"]

    assert first_action_id in app.state.pending_actions

    now[0] = 15.0

    second_proposal = client.post(
        "/api/chat",
        json={
            "message": "Second proposal",
            "conversation_id": "cleanup-test",
        },
    ).json()

    second_action_id = second_proposal["pending_action_id"]

    assert second_action_id in app.state.pending_actions
    assert first_action_id not in app.state.pending_actions


def test_confirmation_id_validation_and_service_unavailable():
    client = TestClient(create_app())

    invalid = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": "not-an-id",
            "conversation_id": "test-conversation",
        },
    )

    assert invalid.status_code == 422

    valid_shape = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": "0" * 32,
            "conversation_id": "test-conversation",
        },
    )

    assert valid_shape.status_code == 503


def test_confirmation_rejects_invalid_or_missing_conversation_id():
    client = TestClient(create_app())

    invalid = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": "0" * 32,
            "conversation_id": "../bad",
        },
    )

    assert invalid.status_code == 422

    missing = client.post(
        "/api/actions/confirm",
        json={"pending_action_id": "0" * 32},
    )

    assert missing.status_code == 422


def test_create_app_rejects_non_positive_pending_action_ttl():
    with pytest.raises(ValueError):
        create_app(pending_action_ttl=0)

    with pytest.raises(ValueError):
        create_app(pending_action_ttl=-1)


def test_chat_maps_rate_limit_and_backend_unavailable_safely():
    limited = TestClient(
        create_app(lambda request: (_ for _ in ()).throw(RateLimitError()))
    ).post("/api/chat", json={"message": "Hello"})

    unavailable = TestClient(
        create_app(lambda request: (_ for _ in ()).throw(BackendUnavailableError()))
    ).post("/api/chat", json={"message": "Hello"})

    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "2"
    assert unavailable.status_code == 503


def test_chat_returns_503_when_handler_is_not_configured():
    client = TestClient(create_app())

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 503


def test_chat_returns_safe_error_when_handler_fails():
    def failing_handler(request):
        raise RuntimeError("Internal database details")

    client = TestClient(create_app(failing_handler))

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The assistant could not process this request."
    )
    assert "Internal database details" not in response.text


def test_chat_returns_safe_error_for_invalid_handler_response():
    client = TestClient(create_app(lambda request: {"answer": 123}))

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == ("The assistant returned an invalid response.")


def test_chat_rejects_invalid_source_data():
    client = TestClient(
        create_app(
            lambda request: {
                "answer": "Here is the answer.",
                "sources": [{"title": "Test", "publisher": "Bank", "page": 0}],
            }
        )
    )

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == ("The assistant returned an invalid response.")


def test_confirmation_handler_failure_does_not_allow_replay():
    calls = []

    def failing_confirmation_handler(action_id, details):
        calls.append(action_id)
        raise RuntimeError("Internal database details")

    client = TestClient(
        create_app(
            lambda request: {
                "answer": "Please confirm.",
                "confirmation_required": True,
                "pending_action": {
                    "category": "Service",
                    "description": "Synthetic complaint",
                },
            },
            failing_confirmation_handler,
        )
    )

    proposal = client.post(
        "/api/chat",
        json={"message": "Record a complaint"},
    ).json()

    payload = {
        "pending_action_id": proposal["pending_action_id"],
        "conversation_id": proposal["conversation_id"],
    }

    failed = client.post("/api/actions/confirm", json=payload)

    assert failed.status_code == 500
    assert failed.json()["detail"] == (
        "The assistant could not process this confirmation."
    )
    assert "Internal database details" not in failed.text

    replay = client.post("/api/actions/confirm", json=payload)

    assert replay.status_code == 404
    assert calls == [proposal["pending_action_id"]]


def test_confirmation_rejects_invalid_handler_response():
    client = TestClient(
        create_app(
            lambda request: {
                "answer": "Please confirm.",
                "confirmation_required": True,
                "pending_action": {
                    "category": "Service",
                    "description": "Synthetic complaint",
                },
            },
            lambda action_id, details: {"answer": 123},
        )
    )

    proposal = client.post(
        "/api/chat",
        json={"message": "Record a complaint"},
    ).json()

    response = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": proposal["pending_action_id"],
            "conversation_id": proposal["conversation_id"],
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The assistant could not process this confirmation."
    )


def test_chat_sanitizes_handler_raised_http_exception():
    def failing_handler(request):
        raise HTTPException(
            status_code=500,
            detail="Internal database credentials and connection details",
        )

    client = TestClient(create_app(failing_handler))

    response = client.post(
        "/api/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The assistant could not process this request."
    )
    assert "credentials" not in response.text
    assert "connection details" not in response.text


def test_confirmation_sanitizes_handler_raised_http_exception():
    def failing_confirmation_handler(action_id, details):
        raise HTTPException(
            status_code=500,
            detail="Internal database credentials and connection details",
        )

    client = TestClient(
        create_app(
            lambda request: {
                "answer": "Please confirm.",
                "confirmation_required": True,
                "pending_action": {
                    "category": "Service",
                    "description": "Synthetic complaint",
                },
            },
            failing_confirmation_handler,
        )
    )

    proposal_response = client.post(
        "/api/chat",
        json={"message": "Record a complaint"},
    )

    assert proposal_response.status_code == 200
    proposal = proposal_response.json()

    response = client.post(
        "/api/actions/confirm",
        json={
            "pending_action_id": proposal["pending_action_id"],
            "conversation_id": proposal["conversation_id"],
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The assistant could not process this confirmation."
    )
    assert "credentials" not in response.text
    assert "connection details" not in response.text


# ---------------------------------------------------------------------------
# Server-side cancellation tests
# ---------------------------------------------------------------------------


def create_cancellation_test_app(clock=None, ttl=300, confirmation_handler=None):
    """Create an app with a predictable pending complaint proposal."""

    kwargs = {
        "chat_handler": lambda request: {
            "answer": "Please review this proposal.",
            "confirmation_required": True,
            "pending_action": {
                "category": "Service",
                "description": "Synthetic complaint for cancellation testing",
            },
        },
        "confirmation_handler": confirmation_handler
        or (lambda action_id, details: {"answer": "Recorded."}),
        "pending_action_ttl": ttl,
    }

    if clock is not None:
        kwargs["clock"] = clock

    return create_app(**kwargs)


def create_test_proposal(client, conversation_id="cancel-test"):
    """Create a pending action and return its confirmation identifiers."""

    response = client.post(
        "/api/chat",
        json={
            "message": "Record a synthetic complaint",
            "conversation_id": conversation_id,
        },
    )

    assert response.status_code == 200

    proposal = response.json()

    return {
        "pending_action_id": proposal["pending_action_id"],
        "conversation_id": proposal["conversation_id"],
    }


def test_cancellation_succeeds_for_owning_conversation():
    app = create_cancellation_test_app()
    client = TestClient(app)

    proposal = create_test_proposal(client)

    response = client.post("/api/actions/cancel", json=proposal)

    assert response.status_code == 200
    assert response.json() == {
        "status": "cancelled",
        "conversation_id": proposal["conversation_id"],
    }
    assert proposal["pending_action_id"] not in app.state.pending_actions


def test_cancellation_rejects_wrong_conversation_without_consuming_action():
    app = create_cancellation_test_app()
    client = TestClient(app)

    proposal = create_test_proposal(client)

    wrong_conversation = {
        "pending_action_id": proposal["pending_action_id"],
        "conversation_id": "another-conversation",
    }

    response = client.post(
        "/api/actions/cancel",
        json=wrong_conversation,
    )

    assert response.status_code == 404
    assert proposal["pending_action_id"] in app.state.pending_actions

    # The rightful conversation can still cancel it.
    correct_response = client.post(
        "/api/actions/cancel",
        json=proposal,
    )

    assert correct_response.status_code == 200
    assert proposal["pending_action_id"] not in app.state.pending_actions


def test_cancellation_rejects_unknown_action():
    client = TestClient(create_cancellation_test_app())

    response = client.post(
        "/api/actions/cancel",
        json={
            "pending_action_id": "0" * 32,
            "conversation_id": "cancel-test",
        },
    )

    assert response.status_code == 404


def test_cancellation_rejects_expired_action_and_removes_it():
    now = [10.0]

    app = create_cancellation_test_app(
        clock=lambda: now[0],
        ttl=5,
    )
    client = TestClient(app)

    proposal = create_test_proposal(client)

    assert proposal["pending_action_id"] in app.state.pending_actions

    now[0] = 15.0

    response = client.post(
        "/api/actions/cancel",
        json=proposal,
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Pending action expired."
    assert proposal["pending_action_id"] not in app.state.pending_actions


def test_cancelled_action_cannot_be_confirmed_or_cancelled_again():
    confirmation_calls = []

    app = create_cancellation_test_app(
        confirmation_handler=lambda action_id, details: (
            confirmation_calls.append(action_id) or {"answer": "Recorded."}
        )
    )
    client = TestClient(app)

    proposal = create_test_proposal(client)

    cancelled = client.post(
        "/api/actions/cancel",
        json=proposal,
    )

    assert cancelled.status_code == 200

    # Confirmation must fail because cancellation removed the server-side action.
    confirmation = client.post(
        "/api/actions/confirm",
        json=proposal,
    )

    assert confirmation.status_code == 404
    assert confirmation_calls == []

    # Replaying cancellation must also fail.
    replayed_cancellation = client.post(
        "/api/actions/cancel",
        json=proposal,
    )

    assert replayed_cancellation.status_code == 404
