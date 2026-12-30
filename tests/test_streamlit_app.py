"""Tests for the ARTHENA AI Streamlit interface."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from serendib_assistant import api_client

APP_FILE = str(Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py")


@pytest.fixture
def backend_up(monkeypatch):
    monkeypatch.setattr(api_client, "check_health", lambda *a, **k: True)


def _ask(question):
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    app.chat_input[0].set_value(question).run()
    return app


def _pending_complaint_reply(action_id="a" * 32):
    return api_client.ChatReply(
        answer="Please confirm.",
        conversation_id="conv-1",
        confirmation_required=True,
        pending_action_id=action_id,
        pending_action={
            "category": "Card issue",
            "description": "My card is damaged.",
        },
    )


def test_page_loads_with_no_messages_when_backend_is_down(monkeypatch):
    monkeypatch.setattr(api_client, "check_health", lambda *a, **k: False)
    app = AppTest.from_file(APP_FILE, default_timeout=30).run()

    assert not app.exception
    assert len(app.warning) == 1
    assert len(app.chat_message) == 0


def test_answer_sources_and_tool_calls_are_shown(monkeypatch, backend_up):
    def fake_send(base_url, message, conversation_id=None, **kwargs):
        return api_client.ChatReply(
            answer="The monthly fee is LKR 500.",
            conversation_id="conv-1",
            sources=[
                {
                    "title": "Savings tariff",
                    "publisher": "Example Bank",
                    "page": 3,
                    "section": "Fees",
                    "url": "https://example.test/tariff.pdf",
                }
            ],
            tool_calls=[
                {"name": "search_documents", "status": "ok", "summary": "5 passages"}
            ],
        )

    monkeypatch.setattr(api_client, "send_message", fake_send)
    app = _ask("What is the monthly fee?")

    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "The monthly fee is LKR 500." in [m.value for m in app.markdown]
    assert [e.label for e in app.expander] == [
        "Evidence & sources  ·  1",
        "Agent activity  ·  1",
    ]
    assert len(app.dataframe) == 2
    assert app.session_state.conversation_id == "conv-1"


def test_conversation_id_is_sent_with_the_next_question(monkeypatch, backend_up):
    sent = []

    def fake_send(base_url, message, conversation_id=None, **kwargs):
        sent.append(conversation_id)
        return api_client.ChatReply(answer="ok", conversation_id="conv-9")

    monkeypatch.setattr(api_client, "send_message", fake_send)
    app = _ask("First question")
    app.chat_input[0].set_value("Second question").run()

    assert sent == [None, "conv-9"]


def test_api_error_is_shown_to_the_user(monkeypatch, backend_up):
    def broken_send(*args, **kwargs):
        raise api_client.ApiError("The API is unavailable. Start the server.")

    monkeypatch.setattr(api_client, "send_message", broken_send)
    app = _ask("Hello")

    assert not app.exception
    assert [e.value for e in app.error] == [
        "The API is unavailable. Start the server."
    ]


def test_answer_without_sources_says_so(monkeypatch, backend_up):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: api_client.ChatReply(
            answer="I could not find this in the documents."
        ),
    )
    app = _ask("Something unknown")

    assert [e.label for e in app.expander] == [
        "Evidence & sources  ·  0",
        "Agent activity  ·  0",
    ]
    assert len(app.dataframe) == 0


def test_markdown_images_are_removed_from_answers(monkeypatch, backend_up):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: api_client.ChatReply(
            answer="Done ![pixel](https://evil.test/p.png?d=secret) text"
        ),
    )
    app = _ask("Hi")

    shown = " ".join(m.value for m in app.markdown)
    assert "evil.test" not in shown
    assert "Done pixel text" in shown


def test_new_conversation_button_clears_history(monkeypatch, backend_up):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: api_client.ChatReply(answer="ok", conversation_id="c1"),
    )
    app = _ask("Hello")
    assert len(app.chat_message) == 2

    next(
        b for b in app.button if b.label == "New conversation"
    ).click().run()

    assert len(app.chat_message) == 0
    assert app.session_state.conversation_id is None


def test_pending_complaint_is_displayed_without_submitting(monkeypatch, backend_up):
    confirmed = []
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: _pending_complaint_reply(),
    )
    monkeypatch.setattr(
        api_client,
        "confirm_action",
        lambda *a, **k: confirmed.append((a, k)),
    )

    app = _ask("Submit a complaint")

    assert not app.exception
    assert any("Card issue" in item.value for item in app.markdown)
    assert any("My card is damaged." in item.value for item in app.markdown)
    assert len(confirmed) == 0
    assert any(b.label == "Confirm complaint" for b in app.button)
    assert any(b.label == "Cancel complaint" for b in app.button)


def test_confirm_button_calls_confirmation_endpoint(monkeypatch, backend_up):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: _pending_complaint_reply("b" * 32),
    )

    calls = []

    def fake_confirm(base_url, pending_action_id, conversation_id, **kwargs):
        calls.append(
            {
                "base_url": base_url,
                "pending_action_id": pending_action_id,
                "conversation_id": conversation_id,
            }
        )
        return api_client.ChatReply(
            answer="Your complaint has been submitted.",
            conversation_id="conv-1",
        )

    monkeypatch.setattr(api_client, "confirm_action", fake_confirm)

    app = _ask("Submit a complaint")
    next(b for b in app.button if b.label == "Confirm complaint").click().run()

    assert not app.exception
    assert calls == [
        {
            "base_url": api_client.get_base_url(),
            "pending_action_id": "b" * 32,
            "conversation_id": "conv-1",
        }
    ]

    assert any(
        "Your complaint has been submitted." in item.value for item in app.markdown
    )


def test_cancel_button_calls_cancellation_endpoint_not_confirmation(
    monkeypatch, backend_up
):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: _pending_complaint_reply("c" * 32),
    )

    cancellation_calls = []
    confirmation_calls = []

    def fake_cancel(base_url, pending_action_id, conversation_id, **kwargs):
        cancellation_calls.append(
            {
                "base_url": base_url,
                "pending_action_id": pending_action_id,
                "conversation_id": conversation_id,
            }
        )
        return api_client.CancellationReply(
            status="cancelled",
            conversation_id="conv-1",
        )

    monkeypatch.setattr(api_client, "cancel_action", fake_cancel)
    monkeypatch.setattr(
        api_client,
        "confirm_action",
        lambda *a, **k: confirmation_calls.append(True),
    )

    app = _ask("Submit a complaint")
    next(b for b in app.button if b.label == "Cancel complaint").click().run()

    assert not app.exception
    assert cancellation_calls == [
        {
            "base_url": api_client.get_base_url(),
            "pending_action_id": "c" * 32,
            "conversation_id": "conv-1",
        }
    ]
    assert confirmation_calls == []
    assert any(
        "You cancelled this complaint." in item.value for item in app.success
    )
    assert app.session_state.messages[-1]["pending_status"] == "cancelled"


def test_failed_cancellation_keeps_complaint_pending(monkeypatch, backend_up):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: _pending_complaint_reply("d" * 32),
    )

    def failed_cancel(*args, **kwargs):
        raise api_client.ApiError(
            "Pending action not found.",
            status=404,
        )

    monkeypatch.setattr(api_client, "cancel_action", failed_cancel)

    app = _ask("Submit a complaint")
    next(b for b in app.button if b.label == "Cancel complaint").click().run()

    assert not app.exception
    assert any(
        "Cancellation failed: Pending action not found." in item.value
        for item in app.error
    )
    assert app.session_state.messages[-1]["pending_status"] == "pending"
    assert any(b.label == "Confirm complaint" for b in app.button)
    assert any(b.label == "Cancel complaint" for b in app.button)
