
import pytest
import requests

from serendib_assistant import api_client


class FakeResponse:
    """Stands in for requests.Response so no real network is used."""

    def __init__(self, status_code=200, json_data=None, json_error=False):
        self.status_code = status_code
        self._json_data = json_data
        self._json_error = json_error

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        if self._json_error:
            raise ValueError("not json")
        return self._json_data


def test_get_base_url_uses_env_and_strips_trailing_slash(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://example.test:9000/")
    assert api_client.get_base_url() == "http://example.test:9000"


def test_get_base_url_has_a_local_default(monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    assert api_client.get_base_url() == "http://127.0.0.1:8000"


def test_check_health_true_only_for_http_200(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(200))
    assert api_client.check_health("http://x") is True

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(500))
    assert api_client.check_health("http://x") is False


def test_check_health_false_when_server_is_down(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", boom)
    assert api_client.check_health("http://x") is False


def test_send_message_parses_answer_sources_and_tool_calls(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        seen["json"] = json
        return FakeResponse(
            200,
            {
                "answer": "The fee is LKR 500 [1].",
                "conversation_id": "abc",
                "sources": [{"title": "Tariff", "page": 3}, "bad item"],
                "tool_calls": [{"name": "search_documents", "status": "ok"}],
            },
        )

    monkeypatch.setattr(requests, "post", fake_post)
    reply = api_client.send_message("http://x", "What is the fee?", "abc")

    assert seen["url"] == "http://x/api/chat"
    assert seen["json"] == {"message": "What is the fee?", "conversation_id": "abc"}
    assert reply.answer == "The fee is LKR 500 [1]."
    assert reply.conversation_id == "abc"
    assert reply.sources == [{"title": "Tariff", "page": 3}]  # non-dict dropped
    assert reply.tool_calls == [{"name": "search_documents", "status": "ok"}]


def test_send_message_leaves_out_conversation_id_on_first_message(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["json"] = json
        return FakeResponse(200, {"answer": "Hi"})

    monkeypatch.setattr(requests, "post", fake_post)
    reply = api_client.send_message("http://x", "Hello")

    assert seen["json"] == {"message": "Hello"}
    assert reply.sources == []
    assert reply.tool_calls == []
    assert reply.conversation_id is None


def test_send_message_server_down_gives_clear_error(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", boom)
    with pytest.raises(api_client.ApiError, match="unavailable"):
        api_client.send_message("http://x", "Hello")


def test_send_message_timeout_gives_clear_error(monkeypatch):
    def slow(*args, **kwargs):
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "post", slow)
    with pytest.raises(api_client.ApiError, match="too long"):
        api_client.send_message("http://x", "Hello")


def test_send_message_uses_detail_from_error_response(monkeypatch):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: FakeResponse(429, {"detail": "Rate limit. Try again soon."}),
    )
    with pytest.raises(api_client.ApiError, match="Rate limit") as info:
        api_client.send_message("http://x", "Hello")
    assert info.value.status == 429


def test_send_message_error_without_detail_shows_status(monkeypatch):
    monkeypatch.setattr(
        requests, "post", lambda *a, **k: FakeResponse(500, json_error=True)
    )
    with pytest.raises(api_client.ApiError, match="HTTP 500"):
        api_client.send_message("http://x", "Hello")


def test_send_message_rejects_reply_that_is_not_json(monkeypatch):
    monkeypatch.setattr(
        requests, "post", lambda *a, **k: FakeResponse(200, json_error=True)
    )
    with pytest.raises(api_client.ApiError, match="not valid JSON"):
        api_client.send_message("http://x", "Hello")


@pytest.mark.parametrize("body", [{}, {"answer": 5}, ["answer"], None])
def test_send_message_rejects_reply_without_answer_text(monkeypatch, body):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200, body))
    with pytest.raises(api_client.ApiError, match="no 'answer'"):
        api_client.send_message("http://x", "Hello")


def test_cancel_action_sends_action_and_conversation_ids(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        seen["json"] = json
        return FakeResponse(
            200,
            {
                "status": "cancelled",
                "conversation_id": "conv-123",
            },
        )

    monkeypatch.setattr(requests, "post", fake_post)

    reply = api_client.cancel_action(
        "http://x",
        pending_action_id="a" * 32,
        conversation_id="conv-123",
    )

    assert seen["url"] == "http://x/api/actions/cancel"
    assert seen["json"] == {
        "pending_action_id": "a" * 32,
        "conversation_id": "conv-123",
    }
    assert reply.status == "cancelled"
    assert reply.conversation_id == "conv-123"


def test_cancel_action_server_down_gives_clear_error(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", boom)

    with pytest.raises(api_client.ApiError, match="unavailable"):
        api_client.cancel_action("http://x", "a" * 32, "conv-123")


def test_cancel_action_timeout_gives_clear_error(monkeypatch):
    def slow(*args, **kwargs):
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "post", slow)

    with pytest.raises(api_client.ApiError, match="too long"):
        api_client.cancel_action("http://x", "a" * 32, "conv-123")


def test_cancel_action_uses_detail_from_error_response(monkeypatch):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: FakeResponse(
            404,
            {"detail": "Pending action not found."},
        ),
    )

    with pytest.raises(api_client.ApiError, match="not found") as info:
        api_client.cancel_action("http://x", "a" * 32, "conv-123")

    assert info.value.status == 404


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"status": "pending", "conversation_id": "conv-123"},
        {"status": "cancelled"},
        {"status": "cancelled", "conversation_id": ""},
        ["cancelled"],
        None,
    ],
)
def test_cancel_action_rejects_invalid_success_response(monkeypatch, body):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: FakeResponse(200, body),
    )

    with pytest.raises(api_client.ApiError):
        api_client.cancel_action("http://x", "a" * 32, "conv-123")


def test_cancel_action_rejects_non_json_response(monkeypatch):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: FakeResponse(200, json_error=True),
    )

    with pytest.raises(api_client.ApiError, match="not valid JSON"):
        api_client.cancel_action("http://x", "a" * 32, "conv-123")
