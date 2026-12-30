
"""Tests for application-level LangGraph and knowledge graph integration."""

from serendib_assistant import application
from serendib_assistant.agent import AgentServices, run_agent
from serendib_assistant.knowledge_graph import (
    KnowledgeGraph,
    SourceMetadata,
)


def test_create_agent_runtime_connects_knowledge_graph(
    tmp_path,
    monkeypatch,
):
    captured = {}

    class FakeAgent:
        pass

    def fake_create_groq_services(**kwargs):
        captured["services"] = kwargs
        return {"test": "services"}

    def fake_build_agent(services):
        captured["agent_services"] = services
        return FakeAgent()

    monkeypatch.setattr(
        application,
        "create_groq_services",
        fake_create_groq_services,
    )
    monkeypatch.setattr(
        application,
        "build_agent",
        fake_build_agent,
    )

    def document_search(question):
        return {"results": []}

    def record_complaint(payload):
        return {"recorded": False}

    graph_path = tmp_path / "knowledge_graph.ttl"

    runtime = application.create_agent_runtime(
        document_search=document_search,
        record_complaint=record_complaint,
        knowledge_graph_path=graph_path,
    )

    assert isinstance(runtime.knowledge_graph, KnowledgeGraph)
    assert isinstance(runtime.agent, FakeAgent)

    services = captured["services"]

    assert services["document_search"] is document_search
    assert services["record_complaint"] is record_complaint

    graph_query = services["knowledge_graph_query"]

    assert graph_query.__self__ is runtime.knowledge_graph
    assert graph_query.__name__ == "query"

    assert captured["agent_services"] == {"test": "services"}


def test_create_agent_runtime_starts_with_empty_graph(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        application,
        "create_groq_services",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        application,
        "build_agent",
        lambda services: object(),
    )

    runtime = application.create_agent_runtime(
        document_search=lambda question: {"results": []},
        record_complaint=lambda payload: {"recorded": False},
        knowledge_graph_path=tmp_path / "new_graph.ttl",
    )

    stats = runtime.knowledge_graph.ontology_statistics()

    assert stats["classes"] >= 8
    assert stats["relationships"] >= 6
    assert stats["document_derived_facts"] == 0


def install_deterministic_agent_services(monkeypatch):
    """Install deterministic services while keeping the real LangGraph."""

    def fake_create_groq_services(**kwargs):
        def generate_answer(
            question,
            evidence,
            graph_facts,
            citations,
        ):
            if not evidence or not graph_facts or not citations:
                return {
                    "answer": "No supported evidence was found.",
                    "claims": [],
                    "citations": [],
                }

            selected_evidence = evidence[0]

            matching_citation = next(
                (
                    citation
                    for citation in citations
                    if citation.get("evidence_id")
                    == selected_evidence.get("id")
                ),
                None,
            )

            if matching_citation is None:
                return {
                    "answer": "No supported evidence was found.",
                    "claims": [],
                    "citations": [],
                }

            return {
                "answer": "Synthetic Test Bank offers mobile-banking.",
                "claims": [
                    {
                        "text": (
                            "Synthetic Test Bank offers mobile-banking."
                        ),
                        "evidence_ids": [selected_evidence["id"]],
                        "citation_ids": [matching_citation["id"]],
                    }
                ],
                "citations": citations,
            }

        def correct_answer(
            answer,
            validation_feedback,
            evidence,
            graph_facts,
            citations,
        ):
            return {
                "answer": answer,
                "claims": [],
                "citations": [],
            }

        return AgentServices(
            select_tools=lambda question: ["knowledge_graph_query"],
            document_search=kwargs["document_search"],
            knowledge_graph_query=kwargs["knowledge_graph_query"],
            generate_answer=generate_answer,
            correct_answer=correct_answer,
            record_complaint=kwargs["record_complaint"],
        )

    monkeypatch.setattr(
        application,
        "create_groq_services",
        fake_create_groq_services,
    )


def test_real_agent_uses_graph_evidence_and_citation(
    tmp_path,
    monkeypatch,
):
    install_deterministic_agent_services(monkeypatch)

    graph_path = tmp_path / "knowledge_graph.ttl"

    graph = KnowledgeGraph()
    graph.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=SourceMetadata(
            title="Synthetic Banking Reference",
            publisher="Serendib Test Publisher",
            page=12,
            section="Account Services",
            url="https://example.org/synthetic-banking-reference",
            document_id="SYNTH-001",
            institution="Synthetic Test Bank",
            effective_date="2026-01-01",
        ),
        subject_type="Bank",
        object_type="Service",
    )
    graph.save(graph_path)

    runtime = application.create_agent_runtime(
        document_search=lambda question: {
            "evidence": [],
            "citations": [],
        },
        record_complaint=lambda payload: {"recorded": False},
        knowledge_graph_path=graph_path,
    )

    result = run_agent(
        runtime.agent,
        {
            "question": (
                "What does synthetic-bank offer mobile-banking?"
            )
        },
    )

    assert len(result["graph_facts"]) == 1
    assert len(result["evidence"]) == 1
    assert len(result["citations"]) == 1

    assert result["validation_passed"] is True
    assert result["next_step"] == "return"

    assert (
        result["final_answer"]
        == "Synthetic Test Bank offers mobile-banking."
    )

    assert result["citations"][0]["evidence_id"] == (
        result["evidence"][0]["id"]
    )


def test_real_agent_refuses_when_graph_has_no_matching_evidence(
    tmp_path,
    monkeypatch,
):
    install_deterministic_agent_services(monkeypatch)

    runtime = application.create_agent_runtime(
        document_search=lambda question: {
            "evidence": [],
            "citations": [],
        },
        record_complaint=lambda payload: {"recorded": False},
        knowledge_graph_path=tmp_path / "empty_graph.ttl",
    )

    result = run_agent(
        runtime.agent,
        {
            "question": "What is the interest rate for an unknown product?"
        },
    )

    assert result["graph_facts"] == []
    assert result["evidence"] == []
    assert result["citations"] == []

    assert result["validation_passed"] is False
    assert result["next_step"] == "refuse"
    assert result["correction_attempts"] == 1
