"""Tests for the FastAPI backend with a fake assistant (no models, no Groq)."""

import sys
import types

import pytest
from fastapi.testclient import TestClient

from serendib_assistant import api
from serendib_assistant.agent import AgentServices
from serendib_assistant.api import (
    bank_patterns,
    create_app,
    is_follow_up,
    unsupported_topic,
    with_previous_question,
)

REFUSAL = "I could not find this in the documents"


class FakeAssistant:
    def __init__(self):
        self.calls = []

    def ask(self, message, history=None, action=None):
        self.calls.append({"message": message, "history": history, "action": action})
        if action:
            return {"answer": "Cancelled. Nothing was saved.", "tool_calls": []}
        return {
            "answer": "The PIN replacement fee is Rs. 200.",
            "sources": [
                {
                    "title": "Tariff",
                    "publisher": "People's Bank",
                    "page": 1,
                    "section": None,
                    "url": "https://example.org/t.pdf",
                }
            ],
            "tool_calls": [
                {
                    "name": "document_search",
                    "status": "ok",
                    "summary": "5 passages found",
                }
            ],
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
        client.post(
            "/api/chat",
            json={
                "message": "Same for gold?",
                "conversation_id": first["conversation_id"],
            },
        )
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


# ------------------------------------------------- the HTTP layer (extra) ----
def test_bad_request_reply_does_not_repeat_the_input():
    client, _ = client_with()
    with client:
        reply = client.post("/api/chat", json={"message": "secret " * 400})
    assert reply.status_code == 422
    assert isinstance(reply.json()["detail"], str)
    assert "secret" not in reply.text


def test_missing_groq_key_gives_a_key_hint_not_build_index():
    def no_key():
        raise ValueError("GROQ_API_KEY is missing. Add it to your local .env file.")

    with TestClient(create_app(loader=no_key)) as client:
        detail = client.post("/api/chat", json={"message": "hi"}).json()["detail"]
    assert "GROQ_API_KEY" in detail
    assert "build_index" not in detail


def test_action_only_turn_is_not_stored_in_history():
    client, fake = client_with()
    with client:
        first = client.post("/api/chat", json={"message": "PIN fee?"}).json()
        cid = first["conversation_id"]
        cancel = {"id": "abc", "decision": "cancel"}
        client.post("/api/chat", json={"action": cancel, "conversation_id": cid})
        client.post("/api/chat", json={"message": "Next", "conversation_id": cid})
    assert [m["role"] for m in fake.calls[2]["history"]] == ["user", "assistant"]


def test_only_the_newest_conversations_are_kept(monkeypatch):
    monkeypatch.setattr(api, "MAX_CONVERSATIONS", 3)
    client, fake = client_with()
    with client:
        for number in range(5):
            client.post(
                "/api/chat", json={"message": "Hi", "conversation_id": f"c{number}"}
            )
        client.post("/api/chat", json={"message": "Again", "conversation_id": "c0"})
        client.post("/api/chat", json={"message": "Again", "conversation_id": "c4"})
    assert fake.calls[5]["history"] == []  # c0 was forgotten
    assert len(fake.calls[6]["history"]) == 2  # c4 was kept


# ------------------------------------------------------------- start-up ----
def test_missing_assistant_module_falls_back_to_checkpoint1(monkeypatch):
    monkeypatch.setattr(api, "simple_answer_function", lambda: "checkpoint 1")
    assert api.default_answer_function() == "checkpoint 1"


def test_error_inside_a_merged_assistant_is_not_hidden(monkeypatch):
    broken = types.ModuleType("serendib_assistant.assistant")  # no build_assistant
    monkeypatch.setitem(sys.modules, "serendib_assistant.assistant", broken)
    monkeypatch.setattr(api, "simple_answer_function", lambda: "checkpoint 1")
    with pytest.raises(ImportError):
        api.default_answer_function()


# ----------------------------------------------------------- follow-ups ----
HISTORY = [
    {"role": "user", "content": "PIN replacement fee for a People's Bank credit card?"},
    {"role": "assistant", "content": "Rs. 200."},
]


def test_follow_up_gets_the_earlier_question_after_it():
    joined = with_previous_question("Is it the same for all card types?", HISTORY)
    assert joined.startswith("Is it the same for all card types?")
    assert "PIN replacement fee" in joined
    assert with_previous_question("Is it free?", []) == "Is it free?"


def test_follow_ups_chain_back_to_the_first_question():
    history = HISTORY + [
        {"role": "user", "content": "Is it the same for all card types?"},
        {"role": "assistant", "content": "Yes."},
    ]
    joined = with_previous_question(
        "Does it also apply to supplementary cards?", history
    )
    assert "PIN replacement fee" in joined


@pytest.mark.parametrize(
    "message",
    [
        "What about gold cards?",
        "And for the Platinum card?",
        "How about DFCC?",
        "Is it the same for all card types?",
    ],
)
def test_short_questions_that_point_back_are_follow_ups(message):
    assert is_follow_up(message)


@pytest.mark.parametrize(
    "message",
    [
        "How do I report that my card was stolen?",
        "What is this Jana Jaya account?",
        "What is the interest rate for a personal loan?",
        "Can you tell me whether it is possible to close my savings account early "
        "without paying a fee?",
    ],
)
def test_new_questions_are_not_follow_ups(message):
    assert not is_follow_up(message)


def test_rewrite_py_is_used_when_it_is_merged(monkeypatch):
    models = []

    def make_question_rewriter(chat_model):
        models.append(chat_model)
        return lambda question, history: f"rewritten: {question}"

    rewrite = types.ModuleType("serendib_assistant.rewrite")
    rewrite.make_question_rewriter = make_question_rewriter
    monkeypatch.setitem(sys.modules, "serendib_assistant.rewrite", rewrite)
    monkeypatch.setattr(
        "serendib_assistant.llm.create_chat_model", lambda: "groq", raising=False
    )
    assert api.load_rewriter()("Same for gold?", []) == "rewritten: Same for gold?"
    assert models == ["groq"]


def test_without_rewrite_py_the_checkpoint1_rewriter_is_used(monkeypatch):
    monkeypatch.setitem(sys.modules, "serendib_assistant.rewrite", None)
    assert api.load_rewriter() is with_previous_question


# ----------------------------------------------------------- scope check ----
CARD = [
    "People's Bank Credit Card Tariff. Interest rate 28% per annum. "
    "Cash advance fee Rs. 500."
]


def test_answer_about_another_product_or_bank_is_refused():
    loan_question = "What is Serendib Bank's interest rate for a 5-year personal loan?"
    assert unsupported_topic(loan_question, CARD) is not None
    pin_question = "What is the PIN replacement fee for a People's Bank credit card?"
    assert unsupported_topic(pin_question, CARD) is None
    assert unsupported_topic("Is it the same for all card types?", CARD) is None
    assert unsupported_topic("What is the DFCC savings rate?", CARD) is not None
    assert unsupported_topic("Commercial Bank credit card PIN fee?", CARD) is not None


def test_serendib_alone_is_not_a_bank_name():
    jana_jaya = ["People's Bank JANA JAYA Savings Product. Minimum balance Rs. 500."]
    greeting = "Hi Serendib! What is the minimum balance for a Jana Jaya savings?"
    assert unsupported_topic(greeting, jana_jaya) is None


def test_product_synonyms():
    assert unsupported_topic("Can I get a loan?", ["Advances against deposits"]) is None
    assert unsupported_topic("Can I get a loan?", CARD) == "loan"  # cash advance
    assert unsupported_topic("Gold loan rates?", ["Pawning advances"]) is None
    assert unsupported_topic("Term deposit rates?", ["Fixed deposit rates"]) is None
    assert unsupported_topic("Tips for saving money?", CARD) is None  # verb


def test_bank_is_checked_in_all_passages_and_product_in_cited_ones():
    question = "Can People's Bank charge a credit card late fee under the CBSL rules?"
    cited = ["Central Bank of Sri Lanka guideline on credit card operations"]
    retrieved = cited + CARD
    assert unsupported_topic(question, cited, bank_texts=retrieved) is None
    assert unsupported_topic(question, cited) == "People's Bank"


def test_banks_are_added_from_the_chunk_institutions():
    banks = bank_patterns(["People's Bank", "Sample Bank North"])
    assert "Sample Bank North" in banks
    assert list(banks).count("People's Bank") == 1  # already known
    question = "Sample Bank North savings fee?"
    assert unsupported_topic(question, ["savings"], banks=banks) == "Sample Bank North"


# --------------------------------------------- Checkpoint 1 answer function ----
def fail_if_called(*args, **kwargs):
    raise AssertionError("The language model should not be called.")


def checkpoint1(monkeypatch, evidence, answer, tools=("document_search",)):
    """simple_answer_function() with a fake search and a fake model."""
    calls = []

    def search(question):
        calls.append(question)
        return evidence

    def fake_services(document_search, knowledge_graph_query, record_complaint):
        return AgentServices(
            select_tools=lambda q: list(tools),
            document_search=document_search,
            knowledge_graph_query=knowledge_graph_query,
            generate_answer=lambda *args: answer,
            correct_answer=lambda *args: answer,
            record_complaint=record_complaint,
        )

    monkeypatch.setattr(
        "serendib_assistant.retrieval.service.create_document_search", lambda: search
    )
    monkeypatch.setattr("serendib_assistant.llm.create_groq_services", fake_services)
    monkeypatch.setattr(api, "_institutions_in_chunks", lambda: [])
    # No Groq in tests, also when rewrite.py (#40) is merged.
    monkeypatch.setattr(api, "load_rewriter", lambda: with_previous_question)
    return api.simple_answer_function(), calls


FEE = {
    "evidence": [
        {"id": "c1", "text": "Fee Rs. 200", "source": "s", "page": 1, "title": "Tariff"}
    ],
    "citations": [
        {"id": "k1", "evidence_id": "c1", "source": "s", "page": 1, "title": "Tariff"}
    ],
}
FEE_ANSWER = {
    "answer": "The fee is Rs. 200.",
    "claims": [
        {"text": "The fee is Rs. 200.", "evidence_ids": ["c1"], "citation_ids": ["k1"]}
    ],
}


def test_checkpoint1_version_uses_search_and_agent(monkeypatch):
    ask, calls = checkpoint1(monkeypatch, FEE, FEE_ANSWER)
    reply = ask("What is the fee?")
    assert reply["answer"] == "The fee is Rs. 200."
    assert reply["sources"][0]["title"] == "Tariff"
    assert calls == ["What is the fee?"]  # searched once, not twice
    assert reply["tool_calls"][0] == {
        "name": "document_search",
        "status": "ok",
        "summary": "1 passages",
    }
    assert reply["tool_calls"][-1]["name"] == "evidence_validation"


def test_checkpoint1_version_refuses_before_calling_the_model(monkeypatch):
    card = {
        "evidence": [
            {
                "id": "c1",
                "text": "Credit card interest 28% p.a.",
                "source": "s",
                "page": 1,
                "title": "Card tariff",
            }
        ],
        "citations": [
            {
                "id": "k1",
                "evidence_id": "c1",
                "source": "s",
                "page": 1,
                "title": "Card tariff",
            }
        ],
    }
    ask, _ = checkpoint1(monkeypatch, card, FEE_ANSWER)
    monkeypatch.setattr("serendib_assistant.agent.run_agent", fail_if_called)
    reply = ask("What is the rate for a personal loan?")
    assert reply["answer"] == REFUSAL
    assert reply["sources"] == []
    assert reply["tool_calls"][0]["name"] == "document_search"


def test_checkpoint1_complaint_is_not_blocked_by_the_scope_check(monkeypatch):
    ask, _ = checkpoint1(monkeypatch, FEE, FEE_ANSWER, tools=("complaint_record",))
    reply = ask("I want to complain to Serendib Bank about my card")
    assert reply["answer"] == "Recording complaints is not connected yet."
    assert reply["tool_calls"][0]["status"] == "not connected"
