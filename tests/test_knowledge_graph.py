
"""Tests for the RDFLib knowledge graph service."""

import pytest
from rdflib import RDF, Graph, Literal, URIRef

from serendib_assistant.knowledge_graph import (
    ALLOWED_RELATIONSHIPS,
    ONTOLOGY_CLASSES,
    PROVENANCE,
    RDFS,
    RELATIONSHIPS,
    SERENDIB,
    KnowledgeGraph,
    KnowledgeGraphError,
    SourceMetadata,
)


@pytest.fixture
def source():
    return SourceMetadata(
        title="Synthetic Banking Reference",
        publisher="Serendib Test Publisher",
        page=12,
        section="Account Services",
        url="https://example.org/synthetic-banking-reference",
        document_id="SYNTH-001",
        institution="Synthetic Test Bank",
        effective_date="2026-01-01",
    )


@pytest.fixture
def knowledge_graph():
    return KnowledgeGraph()


def test_ontology_has_at_least_eight_classes(knowledge_graph):
    stats = knowledge_graph.ontology_statistics()

    assert stats["classes"] >= 8
    assert len(ONTOLOGY_CLASSES) >= 8


def test_ontology_has_at_least_six_relationships(knowledge_graph):
    stats = knowledge_graph.ontology_statistics()

    assert stats["relationships"] >= 6
    assert len(RELATIONSHIPS) >= 6
    assert len(ALLOWED_RELATIONSHIPS) >= 6


def test_empty_graph_has_no_document_derived_facts(knowledge_graph):
    stats = knowledge_graph.ontology_statistics()

    assert stats["document_derived_facts"] == 0
    assert stats["total_triples"] > 0


def test_add_entity_creates_typed_entity(knowledge_graph):
    entity = knowledge_graph.add_entity(
        identifier="synthetic-bank",
        entity_type="Bank",
        label="Synthetic Test Bank",
    )

    assert (entity, RDF.type, SERENDIB.Bank) in knowledge_graph.graph
    assert (
        entity,
        RDFS.label,
        Literal("Synthetic Test Bank"),
    ) in knowledge_graph.graph


def test_add_fact_creates_document_derived_statement(
    knowledge_graph,
    source,
):
    statement = knowledge_graph.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    assert (
        statement,
        RDF.type,
        RDF.Statement,
    ) in knowledge_graph.graph

    assert knowledge_graph.ontology_statistics()[
        "document_derived_facts"
    ] == 1


def test_fact_contains_required_provenance(knowledge_graph, source):
    statement = knowledge_graph.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    assert knowledge_graph.graph.value(statement, RDF.subject) is not None
    assert knowledge_graph.graph.value(
        statement, RDF.predicate
    ) == SERENDIB.OFFERS
    assert knowledge_graph.graph.value(statement, RDF.object) is not None
    assert str(
        knowledge_graph.graph.value(statement, PROVENANCE.page)
    ) == "12"
    assert str(
        knowledge_graph.graph.value(statement, PROVENANCE.section)
    ) == "Account Services"
    assert str(
        knowledge_graph.graph.value(statement, PROVENANCE.document_id)
    ) == "SYNTH-001"
    assert str(
        knowledge_graph.graph.value(statement, PROVENANCE.effective_date)
    ) == "2026-01-01"


def test_add_fact_rejects_unsupported_relationship(
    knowledge_graph,
    source,
):
    with pytest.raises(KnowledgeGraphError, match="Unsupported relationship"):
        knowledge_graph.add_fact(
            subject="synthetic-bank",
            predicate="INVENTED_RELATIONSHIP",
            object_value="mobile-banking",
            source=source,
        )


def test_add_fact_rejects_missing_source_title(knowledge_graph):
    invalid_source = SourceMetadata(
        title=" ",
        publisher="Test Publisher",
        page=1,
    )

    with pytest.raises(KnowledgeGraphError, match="Source title"):
        knowledge_graph.add_fact(
            subject="synthetic-bank",
            predicate="OFFERS",
            object_value="mobile-banking",
            source=invalid_source,
        )


def test_add_fact_rejects_missing_publisher(knowledge_graph):
    invalid_source = SourceMetadata(
        title="Test Document",
        publisher=" ",
        page=1,
    )

    with pytest.raises(KnowledgeGraphError, match="publisher"):
        knowledge_graph.add_fact(
            subject="synthetic-bank",
            predicate="OFFERS",
            object_value="mobile-banking",
            source=invalid_source,
        )


def test_add_fact_rejects_invalid_page_number(knowledge_graph):
    invalid_source = SourceMetadata(
        title="Test Document",
        publisher="Test Publisher",
        page=0,
    )

    with pytest.raises(KnowledgeGraphError, match="page"):
        knowledge_graph.add_fact(
            subject="synthetic-bank",
            predicate="OFFERS",
            object_value="mobile-banking",
            source=invalid_source,
        )


def test_add_fact_rejects_invalid_effective_date(knowledge_graph):
    invalid_source = SourceMetadata(
        title="Test Document",
        publisher="Test Publisher",
        page=1,
        effective_date="not-a-date",
    )

    with pytest.raises(KnowledgeGraphError, match="Effective date"):
        knowledge_graph.add_fact(
            subject="synthetic-bank",
            predicate="OFFERS",
            object_value="mobile-banking",
            source=invalid_source,
        )


def test_add_entity_rejects_unknown_type(knowledge_graph):
    with pytest.raises(KnowledgeGraphError, match="Unsupported entity type"):
        knowledge_graph.add_entity(
            identifier="unknown",
            entity_type="UnknownClass",
            label="Unknown",
        )


def test_sparql_query_returns_matching_fact_and_citation(
    knowledge_graph,
    source,
):
    knowledge_graph.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    result = knowledge_graph.query("synthetic-bank mobile-banking")

    assert len(result["facts"]) == 1
    assert len(result["evidence"]) == 1
    assert len(result["citations"]) == 1

    evidence = result["evidence"][0]
    citation = result["citations"][0]

    assert evidence["source"] == source.title
    assert evidence["publisher"] == source.publisher
    assert evidence["page"] == 12
    assert evidence["section"] == "Account Services"
    assert evidence["document_id"] == "SYNTH-001"
    assert evidence["effective_date"] == "2026-01-01"

    assert citation["evidence_id"] == evidence["id"]
    assert citation["page"] == evidence["page"]


def test_sparql_query_returns_no_facts_for_unmatched_question(
    knowledge_graph,
    source,
):
    knowledge_graph.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    result = knowledge_graph.query("unrelated investment question")

    assert result == {
        "facts": [],
        "evidence": [],
        "citations": [],
    }


def test_query_rejects_invalid_limit(knowledge_graph):
    with pytest.raises(KnowledgeGraphError, match="Query limit"):
        knowledge_graph.query("bank", limit=100)


def test_query_returns_empty_result_for_blank_question(knowledge_graph):
    assert knowledge_graph.query(" ") == {
        "facts": [],
        "evidence": [],
        "citations": [],
    }


def test_save_and_load_preserves_graph(tmp_path, source):
    original = KnowledgeGraph()
    original.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    path = tmp_path / "knowledge_graph.ttl"
    original.save(path)

    loaded = KnowledgeGraph.load(path)

    assert loaded.ontology_statistics() == original.ontology_statistics()

    result = loaded.query("synthetic-bank mobile-banking")
    assert len(result["evidence"]) == 1
    assert result["evidence"][0]["document_id"] == "SYNTH-001"


def test_load_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        KnowledgeGraph.load(tmp_path / "missing.ttl")


def test_load_rejects_fact_without_provenance(tmp_path):
    graph = Graph()
    statement = URIRef("https://example.org/statement/1")

    graph.add((statement, RDF.type, RDF.Statement))
    graph.add(
        (
            statement,
            RDF.subject,
            URIRef("https://example.org/bank"),
        )
    )
    graph.add((statement, RDF.predicate, SERENDIB.OFFERS))
    graph.add(
        (
            statement,
            RDF.object,
            URIRef("https://example.org/service"),
        )
    )

    path = tmp_path / "invalid_graph.ttl"
    graph.serialize(destination=str(path), format="turtle")

    with pytest.raises(KnowledgeGraphError, match="without complete provenance"):
        KnowledgeGraph.load(path)


def test_load_rejects_unsupported_relationship(tmp_path, source):
    graph_service = KnowledgeGraph()
    statement = graph_service.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    graph_service.graph.remove(
        (statement, RDF.predicate, SERENDIB.OFFERS)
    )
    graph_service.graph.add(
        (
            statement,
            RDF.predicate,
            URIRef("https://example.org/UNSUPPORTED"),
        )
    )

    path = tmp_path / "unsupported_graph.ttl"
    graph_service.save(path)

    with pytest.raises(
        KnowledgeGraphError,
        match="unsupported relationship",
    ):
        KnowledgeGraph.load(path)


def test_create_knowledge_graph_loads_existing_file(tmp_path, source):
    original = KnowledgeGraph()
    original.add_fact(
        subject="synthetic-bank",
        predicate="OFFERS",
        object_value="mobile-banking",
        source=source,
        subject_type="Bank",
        object_type="Service",
    )

    path = tmp_path / "graph.ttl"
    original.save(path)

    loaded = __import__(
        "serendib_assistant.knowledge_graph",
        fromlist=["create_knowledge_graph"],
    ).create_knowledge_graph(path)

    assert loaded.ontology_statistics() == original.ontology_statistics()
