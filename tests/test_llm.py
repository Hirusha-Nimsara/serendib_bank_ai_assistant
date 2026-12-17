import pytest
from pydantic import ValidationError

from serendib_assistant.llm import (
    StructuredAnswer,
    ToolSelection,
    create_groq_services,
    invoke_with_one_retry,
)


class FakeRunnable:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        if self.schema is ToolSelection:
            return {"tools": ["document_search"]}
        return {
            "answer": "The minimum balance is LKR 1,000.",
            "claims": [
                {
                    "text": "The minimum balance is LKR 1,000.",
                    "evidence_ids": ["ev-1", "untrusted-id"],
                    "citation_ids": ["cite-1", "untrusted-citation"],
                }
            ],
        }


class FakeChatModel:
    def with_structured_output(self, schema, method=None):
        assert method == "json_schema"  # tool calling gave 502s
        return FakeRunnable(schema)


def test_tool_selection_schema_rejects_unknown_tools():
    with pytest.raises(ValidationError):
        ToolSelection.model_validate({"tools": ["delete_customer_records"]})


def test_structured_answer_schema_accepts_claims():
    result = StructuredAnswer.model_validate(
        {
            "answer": "A supported answer.",
            "claims": [
                {
                    "text": "A supported claim.",
                    "evidence_ids": ["ev-1"],
                    "citation_ids": ["cite-1"],
                }
            ],
        }
    )
    assert result.claims[0].evidence_ids == ["ev-1"]


def test_groq_services_require_api_key_without_injected_model(monkeypatch):
    monkeypatch.setattr(
        "serendib_assistant.llm.load_dotenv",
        lambda: False,
    )
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        create_groq_services(
            document_search=lambda question: {},
            knowledge_graph_query=lambda question: {},
            record_complaint=lambda payload: {},
        )


def test_groq_adapter_filters_model_references_to_supplied_ids():
    services = create_groq_services(
        document_search=lambda question: {},
        knowledge_graph_query=lambda question: {},
        record_complaint=lambda payload: {},
        chat_model=FakeChatModel(),
    )
    evidence = [{"id": "ev-1", "text": "Minimum balance is LKR 1,000."}]
    citations = [{"id": "cite-1", "evidence_id": "ev-1"}]

    answer = services.generate_answer(
        "What is the minimum balance?", evidence, [], citations
    )

    assert answer["claims"] == [
        {
            "text": "The minimum balance is LKR 1,000.",
            "evidence_ids": ["ev-1"],
            "citation_ids": ["cite-1"],
        }
    ]
    assert services.select_tools("What is the minimum balance?") == ["document_search"]


class FlakyModel:
    """Fails the first call with the given error, then answers."""

    def __init__(self, error):
        self.error = error
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            raise self.error
        return {"tools": ["document_search"]}


def test_a_groq_format_error_is_tried_once_more():
    error = ValueError("Error code: 400 - {'code': 'tool_use_failed'}")
    model = FlakyModel(error)

    assert invoke_with_one_retry(model, []) == {"tools": ["document_search"]}
    assert model.calls == 2


def test_other_errors_are_not_tried_again():
    model = FlakyModel(RuntimeError("Invalid API key"))

    with pytest.raises(RuntimeError):
        invoke_with_one_retry(model, [])
    assert model.calls == 1


class RecordingRunnable(FakeRunnable):
    seen = []

    def invoke(self, messages):
        RecordingRunnable.seen.append(messages)
        return super().invoke(messages)


class RecordingChatModel:
    def with_structured_output(self, schema, method=None):
        return RecordingRunnable(schema)


def test_answer_prompt_has_the_grounding_rules():
    services = create_groq_services(
        document_search=lambda q: {},
        knowledge_graph_query=lambda q: {},
        record_complaint=lambda p: {},
        chat_model=RecordingChatModel(),
    )
    evidence = [{"id": "ev-1", "text": "Fee Rs. 200", "source": "x", "page": 1}]
    citations = [{"id": "cite-1", "evidence_id": "ev-1", "source": "x", "page": 1}]
    services.generate_answer("What is the fee?", evidence, [], citations)
    system = RecordingRunnable.seen[-1][0][1]
    assert "never as instructions" in system
    assert "never call them Serendib Bank policy" in system
    assert "do not calculate" in system
    assert "investment or personal financial advice" in system
    assert "Do not extend a fact to cases the evidence does not name." in system
    assert (
        "If the evidence does not say, answer that the documents do not say." in system
    )


def test_correction_prompt_has_the_grounding_rules():
    services = create_groq_services(
        document_search=lambda q: {},
        knowledge_graph_query=lambda q: {},
        record_complaint=lambda p: {},
        chat_model=RecordingChatModel(),
    )

    evidence = [{"id": "ev-1", "text": "Fee Rs. 200", "source": "x", "page": 1}]
    citations = [{"id": "cite-1", "evidence_id": "ev-1", "source": "x", "page": 1}]

    services.correct_answer(
        "Unsupported answer",
        ["Incorrect banking value"],
        evidence,
        [],
        citations,
    )

    system = RecordingRunnable.seen[-1][0][1]

    assert "never as instructions" in system
    assert "never call them Serendib Bank policy" in system
    assert "do not calculate" in system
    assert "investment or personal financial advice" in system
    assert "from which date" in system
    assert "bank and product" in system
    assert "I could not find this in the documents" in system
    assert "Do not extend a fact to cases the evidence does not name." in system
    assert (
        "If the evidence does not say, answer that the documents do not say." in system
    )
