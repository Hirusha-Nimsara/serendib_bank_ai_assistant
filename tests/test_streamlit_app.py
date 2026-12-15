"""Checks that the Streamlit page shows the answer, sources and tool calls.

The backend is replaced by a fake, so these tests do not need FastAPI or Groq.
"""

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


def test_page_loads_with_no_messages_when_backend_is_down(monkeypatch):
    monkeypatch.setattr(api_client, "check_health", lambda *a, **k: False)
    app = AppTest.from_file(APP_FILE, default_timeout=30).run()

    assert not app.exception
    assert app.title[0].value == "Serendib Bank AI Assistant"
    assert len(app.warning) == 1  # "Not connected" notice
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
    assert [e.label for e in app.expander] == ["Sources (1)", "Tool calls (1)"]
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
    assert [e.value for e in app.error] == ["The API is unavailable. Start the server."]


def test_answer_without_sources_says_so(monkeypatch, backend_up):
    monkeypatch.setattr(
        api_client,
        "send_message",
        lambda *a, **k: api_client.ChatReply(
            answer="I could not find this in the documents."
        ),
    )
    app = _ask("Something unknown")

    assert [e.label for e in app.expander] == ["Sources (0)", "Tool calls (0)"]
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

    next(b for b in app.button if b.label == "New conversation").click().run()

    assert len(app.chat_message) == 0
    assert app.session_state.conversation_id is None
