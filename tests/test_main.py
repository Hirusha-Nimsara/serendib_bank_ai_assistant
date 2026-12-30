
"""Tests for the configured FastAPI application entry point."""

from fastapi.testclient import TestClient

from serendib_assistant import main


def test_chat_uses_agent_and_returns_sources(monkeypatch):
    calls = {"retrieval": 0, "agent": 0}

    class FakeRuntime:
        agent = object()

    evidence = {
        "id": "chunk-1",
        "text": "A savings account is a deposit account.",
        "title": "Savings Account Guide",
        "publisher": "Synthetic Test Publisher",
        "page": 4,
        "section": "Savings",
        "institution": "Serendib Bank",
    }

    citation = {
        "id": "cite-1",
        "evidence_id": "chunk-1",
        "title": "Savings Account Guide",
        "publisher": "Synthetic Test Publisher",
        "page": 4,
        "section": "Savings",
        "url": "https://example.org/savings",
    }

    def fake_document_search():
        calls["retrieval"] += 1

        def search(question):
            return {
                "evidence": [evidence],
                "citations": [citation],
            }

        return search

    def fake_create_runtime(**kwargs):
        assert callable(kwargs["document_search"])
        assert callable(kwargs["record_complaint"])
        return FakeRuntime()

    def fake_run_agent(agent, state):
        calls["agent"] += 1
        assert state["question"] == "What is a savings account?"

        return {
            "final_answer": "A savings account is a deposit account.",
            "evidence": [evidence],
            "claims": [
                {
                    "text": "A savings account is a deposit account.",
                    "evidence_ids": ["chunk-1"],
                    "citation_ids": ["cite-1"],
                }
            ],
            "citations": [citation],
            "tool_plan": ["document_search"],
            "tool_results": {
                "document_search": {
                    "evidence": [evidence],
                    "citations": [citation],
                }
            },
        }

    monkeypatch.setattr(
        main,
        "create_document_search",
        fake_document_search,
    )
    monkeypatch.setattr(
        main,
        "create_agent_runtime",
        fake_create_runtime,
    )
    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    client = TestClient(main.create_integrated_app())

    response = client.post(
        "/api/chat",
        json={"message": "What is a savings account?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "A savings account is a deposit account."
    assert data["confirmation_required"] is False
    assert data["pending_action_id"] is None

    assert len(data["sources"]) == 1
    assert data["sources"][0]["title"] == "Savings Account Guide"

    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["name"] == "document_search"
    assert data["tool_calls"][0]["status"] == "completed"

    assert calls == {"retrieval": 1, "agent": 1}


def test_runtime_is_initialized_only_once(monkeypatch):
    calls = {"retrieval": 0, "runtime": 0}

    class FakeRuntime:
        agent = object()

    def fake_document_search():
        calls["retrieval"] += 1
        return lambda question: {"evidence": [], "citations": []}

    def fake_create_runtime(**kwargs):
        calls["runtime"] += 1
        return FakeRuntime()

    monkeypatch.setattr(
        main,
        "create_document_search",
        fake_document_search,
    )
    monkeypatch.setattr(
        main,
        "create_chat_model",
        lambda: object(),
    )
    monkeypatch.setattr(
        main,
        "create_agent_runtime",
        fake_create_runtime,
    )
    monkeypatch.setattr(
        main,
        "run_agent",
        lambda agent, state: {
            "final_answer": "Test answer.",
            "citations": [],
            "claims": [],
            "tool_plan": [],
            "tool_results": {},
        },
    )

    client = TestClient(main.create_integrated_app())

    first = client.post(
        "/api/chat",
        json={"message": "First question"},
    )
    second = client.post(
        "/api/chat",
        json={"message": "Second question"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert calls == {"retrieval": 1, "runtime": 1}


def test_missing_retrieval_service_returns_503(monkeypatch):
    def failing_document_search():
        raise RuntimeError(
            "The approved retrieval corpus is unavailable."
        )

    monkeypatch.setattr(
        main,
        "create_document_search",
        failing_document_search,
    )

    client = TestClient(main.create_integrated_app())

    response = client.post(
        "/api/chat",
        json={"message": "What are the banking fees?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The assistant service is temporarily unavailable."
    )


def test_complaint_request_does_not_create_pending_action(monkeypatch):
    class FakeRuntime:
        agent = object()

    def fake_document_search():
        return lambda question: {"evidence": [], "citations": []}

    def fake_create_runtime(**kwargs):
        return FakeRuntime()

    def fake_run_agent(agent, state):
        return {
            "final_answer": "Please confirm your complaint.",
            "complaint_confirmation_required": True,
            "citations": [],
            "claims": [],
            "tool_plan": ["complaint_record"],
            "tool_results": {},
        }

    monkeypatch.setattr(
        main,
        "create_document_search",
        fake_document_search,
    )
    monkeypatch.setattr(
        main,
        "create_chat_model",
        lambda: object(),
    )
    monkeypatch.setattr(
        main,
        "create_agent_runtime",
        fake_create_runtime,
    )
    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    client = TestClient(main.create_integrated_app())

    response = client.post(
        "/api/chat",
        json={"message": "I want to submit a complaint."},
    )

    assert response.status_code == 200

    data = response.json()

    assert "not available yet" in data["answer"]
    assert data["confirmation_required"] is False
    assert data["pending_action_id"] is None
