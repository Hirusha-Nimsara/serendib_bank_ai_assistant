
"""Application factory for the Serendib banking assistant agent."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serendib_assistant.agent import build_agent
from serendib_assistant.knowledge_graph import (
    KnowledgeGraph,
    create_knowledge_graph,
)
from serendib_assistant.llm import create_groq_services


@dataclass(frozen=True)
class AgentRuntime:
    """Holds the initialized agent and its knowledge graph."""

    agent: Any
    knowledge_graph: KnowledgeGraph


def create_agent_runtime(
    *,
    document_search: Callable[..., dict[str, Any]],
    record_complaint: Callable[..., dict[str, Any]],
    knowledge_graph_path: str | Path = (
        "data/processed/knowledge_graph.ttl"
    ),
    model: str | None = None,
    api_key: str | None = None,
    chat_model: Any | None = None,
) -> AgentRuntime:
    """Create the knowledge graph and connect it to the LangGraph agent.

    The document search and complaint-recording services are supplied by
    the application. The knowledge graph query method is injected directly
    into the existing Groq services factory.
    """
    knowledge_graph = create_knowledge_graph(knowledge_graph_path)

    services = create_groq_services(
        document_search=document_search,
        knowledge_graph_query=knowledge_graph.query,
        record_complaint=record_complaint,
        model=model,
        api_key=api_key,
        chat_model=chat_model,
    )

    agent = build_agent(services)

    return AgentRuntime(
        agent=agent,
        knowledge_graph=knowledge_graph,
    )
