"""Tests for the FastAPI backend with a fake assistant (no models, no Groq)."""

from fastapi.testclient import TestClient

from serendib_assistant.api import create_app


class FakeAssistant:
    def __init__(self):
        self.calls = []

    def ask(self, message, history=None, action=None):
        self.calls.append({"message": message, "history": history, "action": action})
        if action:
            return {"answer": "Cancelled. Nothing was saved.", "tool_calls": []}
        return {
            "answer": "The PIN replacement fee is Rs. 200.",
            "sources": [{"title": "Tariff", "publisher": "People's Bank", "page": 1,
                         "section": None, "url": "https://example.org/t.pdf"}],
            "tool_calls": [{"name": "document_search", "status": "ok",
                            "summary": "5 passages found"}],
            "pending_action": None,
        }


def client_with(fake=None):
    fake = fake or FakeAssistant()
    return TestClient(create_app(answer_function=fake.ask)), fake


def test_health_ok():
    client, _ = client_with()
    with client:
        assert client.get("/health").json() == {"status": "ok"}


def test_chat_returns_the_contract_shape():
    client, _ = client_with()
    with client:
        data = client.post("/api/chat", json={"message": "PIN fee?"}).json()
    assert data["answer"].startswith("The PIN")
    assert data["conversation_id"]
    assert data["sources"][0]["page"] == 1
    assert data["tool_calls"][0]["name"] == "document_search"
    assert data["pending_action"] is None


def test_history_is_kept_per_conversation():
    client, fake = client_with()
    with client:
        first = client.post("/api/chat", json={"message": "PIN fee?"}).json()
        client.post("/api/chat", json={"message": "Same for gold?",
                                       "conversation_id": first["conversation_id"]})
        client.post("/api/chat", json={"message": "New chat"})
    assert fake.calls[1]["history"][0] == {"role": "user", "content": "PIN fee?"}
    assert fake.calls[2]["history"] == []


def test_action_is_passed_through():
    client, fake = client_with()
    with client:
        client.post("/api/chat", json={"action": {"id": "abc", "decision": "cancel"}})
    assert fake.calls[0]["action"] == {"id": "abc", "decision": "cancel"}


def test_bad_requests_are_refused():
    client, _ = client_with()
    with client:
        assert client.post("/api/chat", json={"message": "  "}).status_code == 422
        bad_action = {"action": {"id": "abc", "decision": "delete"}}
        assert client.post("/api/chat", json=bad_action).status_code == 422
        assert client.post("/api/chat", json={"message": "x" * 2001}).status_code == 422


def test_not_ready_gives_503_with_a_clear_message():
    def broken_loader():
        raise FileNotFoundError("chroma_db not found")

    with TestClient(create_app(loader=broken_loader)) as client:
        assert client.get("/health").status_code == 503
        reply = client.post("/api/chat", json={"message": "hi"})
    assert reply.status_code == 503
    assert "build_index" in reply.json()["detail"]


def test_assistant_error_hides_details():
    class Broken:
        def ask(self, *args, **kwargs):
            raise RuntimeError("secret key gsk_123 failed")

    client, _ = client_with(Broken())
    with client:
        reply = client.post("/api/chat", json={"message": "hi"})
    assert reply.status_code == 502
    assert "gsk_" not in reply.text


def test_checkpoint1_version_uses_search_and_agent(monkeypatch):
    from serendib_assistant import api
    from serendib_assistant.agent import AgentServices

    evidence = {"evidence": [{"id": "c1", "text": "Fee Rs. 200", "source": "s",
                              "page": 1, "title": "Tariff"}],
                "citations": [{"id": "k1", "evidence_id": "c1", "source": "s",
                               "page": 1, "title": "Tariff"}]}
    answer = {"answer": "The fee is Rs. 200.",
              "claims": [{"text": "The fee is Rs. 200.", "evidence_ids": ["c1"],
                          "citation_ids": ["k1"]}]}

    def fake_services(document_search, knowledge_graph_query, record_complaint):
        return AgentServices(
            select_tools=lambda q: ["document_search"],
            document_search=document_search,
            knowledge_graph_query=knowledge_graph_query,
            generate_answer=lambda *args: answer,
            correct_answer=lambda *args: answer,
            record_complaint=record_complaint,
        )

    monkeypatch.setattr("serendib_assistant.retrieval.service.create_document_search",
                        lambda: (lambda q: evidence))
    monkeypatch.setattr("serendib_assistant.llm.create_groq_services", fake_services)
    reply = api.simple_answer_function()("What is the fee?")
    assert reply["answer"] == "The fee is Rs. 200."
    assert reply["sources"][0]["title"] == "Tariff"


def test_checkpoint1_follow_up_gets_the_previous_question():
    from serendib_assistant.api import with_previous_question

    history = [{"role": "user", "content": "PIN replacement fee for a credit card?"},
               {"role": "assistant", "content": "Rs. 200."}]
    follow_up = with_previous_question("Is it the same for all card types?", history)
    assert "PIN replacement fee" in follow_up
    assert "all card types" in follow_up
    new_question = "What is the interest rate for a personal loan?"
    assert with_previous_question(new_question, history) == new_question
    assert with_previous_question("Is it free?", []) == "Is it free?"


def test_answer_about_another_product_or_bank_is_refused():
    from serendib_assistant.api import unsupported_topic

    card = ["People's Bank Credit Card Tariff. Interest rate 28% per annum."]
    loan_question = "What is Serendib Bank's interest rate for a 5-year personal loan?"
    assert unsupported_topic(loan_question, card) is not None
    pin_question = "What is the PIN replacement fee for a People's Bank credit card?"
    assert unsupported_topic(pin_question, card) is None
    assert unsupported_topic("Is it the same for all card types?", card) is None
    assert unsupported_topic("What is the DFCC savings rate?", card) is not None


def test_checkpoint1_version_refuses_an_answer_about_another_product(monkeypatch):
    from serendib_assistant import api
    from serendib_assistant.agent import AgentServices

    evidence = {"evidence": [{"id": "c1", "text": "Credit card interest 28% p.a.",
                              "source": "s", "page": 1, "title": "Card tariff"}],
                "citations": [{"id": "k1", "evidence_id": "c1", "source": "s",
                               "page": 1, "title": "Card tariff"}]}
    answer = {"answer": "The interest rate is 28% p.a.",
              "claims": [{"text": "The interest rate is 28% p.a.",
                          "evidence_ids": ["c1"], "citation_ids": ["k1"]}]}

    def fake_services(document_search, knowledge_graph_query, record_complaint):
        return AgentServices(
            select_tools=lambda q: ["document_search"],
            document_search=document_search,
            knowledge_graph_query=knowledge_graph_query,
            generate_answer=lambda *args: answer,
            correct_answer=lambda *args: answer,
            record_complaint=record_complaint,
        )

    monkeypatch.setattr("serendib_assistant.retrieval.service.create_document_search",
                        lambda: (lambda q: evidence))
    monkeypatch.setattr("serendib_assistant.llm.create_groq_services", fake_services)
    reply = api.simple_answer_function()("What is the rate for a personal loan?")
    assert reply["answer"] == "I could not find this in the documents"
    assert reply["sources"] == []


def test_greeting_serendib_is_not_refused():
    from serendib_assistant.api import unsupported_topic

    jana_jaya = ["People's Bank JANA JAYA Savings Product. Minimum balance Rs. 500."]
    greeting = "Hi Serendib! What is the minimum balance for a Jana Jaya savings?"
    assert unsupported_topic(greeting, jana_jaya) is None
    loan = "What is Serendib Bank's interest rate for a 5-year personal loan?"
    assert unsupported_topic(loan, jana_jaya) is not None
