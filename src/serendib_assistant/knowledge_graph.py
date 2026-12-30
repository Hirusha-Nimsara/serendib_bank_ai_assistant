
"""RDFLib knowledge graph service for the Serendib Bank AI Assistant.

The module defines the project ontology and stores document-derived facts with
explicit provenance. Ontology declarations are not counted as banking facts.

Only facts added through add_fact() are returned as evidence.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, XSD

SERENDIB = Namespace("https://serendib-assistant.example/ontology#")
RESOURCE = Namespace("https://serendib-assistant.example/resource/")
PROVENANCE = Namespace("https://serendib-assistant.example/provenance#")

ONTOLOGY_CLASSES = {
    "Bank": "A banking institution.",
    "BankProduct": "A product offered by a banking institution.",
    "AccountType": "A type of bank account.",
    "Service": "A banking service.",
    "Fee": "A fee or charge associated with a product or service.",
    "Policy": "A banking policy or rule.",
    "EligibilityRequirement": "A condition required for eligibility.",
    "Document": "A source document containing banking information.",
}

RELATIONSHIPS = {
    "OFFERS": "A bank offers a product or service.",
    "HAS_ACCOUNT_TYPE": "A product or bank has an account type.",
    "HAS_FEE": "A product or service has an associated fee.",
    "GOVERNED_BY": "A product or service is governed by a policy.",
    "REQUIRES": "A product or service requires an eligibility condition.",
    "SUPPORTED_BY": "A fact or resource is supported by a document.",
    "HAS_SOURCE": "A fact identifies its originating source.",
    "VALID_DURING": "A fact has an associated validity period.",
}

ALLOWED_RELATIONSHIPS = {
    SERENDIB[name] for name in RELATIONSHIPS
}

TYPE_NAMES = set(ONTOLOGY_CLASSES)


class KnowledgeGraphError(ValueError):
    """Raised when graph data or provenance is invalid."""


@dataclass(frozen=True)
class SourceMetadata:
    """Provenance information for a document-derived fact."""

    title: str
    publisher: str
    page: int
    section: str = ""
    url: str = ""
    document_id: str = ""
    institution: str = ""
    effective_date: str = ""

    def validate(self) -> None:
        if not self.title.strip():
            raise KnowledgeGraphError("Source title is required.")
        if not self.publisher.strip():
            raise KnowledgeGraphError("Source publisher is required.")
        if self.page < 1:
            raise KnowledgeGraphError("Source page must be at least 1.")
        if self.effective_date:
            try:
                from datetime import date

                date.fromisoformat(self.effective_date)
            except ValueError as exc:
                raise KnowledgeGraphError(
                    "Effective date must use YYYY-MM-DD format."
                ) from exc


def _safe_identifier(value: str) -> str:
    """Convert a human-readable identifier into a stable URI component."""
    cleaned = value.strip()
    if not cleaned:
        raise KnowledgeGraphError("Entity identifiers cannot be empty.")
    return quote(cleaned, safe="-_.~")


def _normalise_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


class KnowledgeGraph:
    """Ontology-backed RDF graph with provenance-aware fact retrieval."""

    def __init__(self, graph: Graph | None = None) -> None:
        self.graph = graph if graph is not None else Graph()
        self.graph.bind("serendib", SERENDIB)
        self.graph.bind("resource", RESOURCE)
        self.graph.bind("provenance", PROVENANCE)
        self.graph.bind("dcterms", DCTERMS)

        if len(self.graph) == 0:
            self._install_ontology()

    def _install_ontology(self) -> None:
        """Install schema declarations, not fabricated banking information."""
        for name, description in ONTOLOGY_CLASSES.items():
            class_uri = SERENDIB[name]
            self.graph.add((class_uri, RDF.type, RDFS.Class))
            self.graph.add((class_uri, RDFS.label, Literal(name)))
            self.graph.add((class_uri, RDFS.comment, Literal(description)))

        for name, description in RELATIONSHIPS.items():
            property_uri = SERENDIB[name]
            self.graph.add((property_uri, RDF.type, RDF.Property))
            self.graph.add((property_uri, RDFS.label, Literal(name)))
            self.graph.add((property_uri, RDFS.comment, Literal(description)))

    @property
    def triple_count(self) -> int:
        """Return the number of RDF triples, including ontology declarations."""
        return len(self.graph)

    def ontology_statistics(self) -> dict[str, int]:
        """Return ontology and document-derived fact statistics separately."""
        class_count = sum(
            1
            for class_uri in (SERENDIB[name] for name in ONTOLOGY_CLASSES)
            if (class_uri, RDF.type, RDFS.Class) in self.graph
        )
        relationship_count = sum(
            1
            for property_uri in ALLOWED_RELATIONSHIPS
            if (property_uri, RDF.type, RDF.Property) in self.graph
        )
        fact_count = sum(
            1 for _ in self.graph.subjects(RDF.type, RDF.Statement)
        )
        return {
            "classes": class_count,
            "relationships": relationship_count,
            "document_derived_facts": fact_count,
            "total_triples": len(self.graph),
        }

    def add_entity(
        self,
        identifier: str,
        entity_type: str,
        label: str,
    ) -> URIRef:
        """Add a typed entity and its human-readable label."""
        if entity_type not in TYPE_NAMES:
            raise KnowledgeGraphError(
                f"Unsupported entity type: {entity_type}"
            )
        if not label.strip():
            raise KnowledgeGraphError("Entity label is required.")

        entity_uri = RESOURCE[_safe_identifier(identifier)]
        self.graph.add((entity_uri, RDF.type, SERENDIB[entity_type]))
        self.graph.add((entity_uri, RDFS.label, Literal(_normalise_text(label))))
        return entity_uri

    def add_fact(
        self,
        *,
        subject: str,
        predicate: str,
        object_value: str,
        source: SourceMetadata,
        subject_type: str | None = None,
        object_type: str | None = None,
    ) -> URIRef:
        """Add one fact and attach its source, page and document provenance.

        ``subject`` and ``object_value`` are entity identifiers when their
        corresponding type is supplied. Otherwise, the object is a literal.
        """
        if predicate not in RELATIONSHIPS:
            raise KnowledgeGraphError(
                f"Unsupported relationship: {predicate}"
            )
        if not subject.strip() or not object_value.strip():
            raise KnowledgeGraphError("Fact subject and object are required.")

        source.validate()

        if subject_type is not None and subject_type not in TYPE_NAMES:
            raise KnowledgeGraphError(
                f"Unsupported subject type: {subject_type}"
            )
        if object_type is not None and object_type not in TYPE_NAMES:
            raise KnowledgeGraphError(
                f"Unsupported object type: {object_type}"
            )

        subject_uri = RESOURCE[_safe_identifier(subject)]
        predicate_uri = SERENDIB[predicate]

        if subject_type:
            self.graph.add(
                (subject_uri, RDF.type, SERENDIB[subject_type])
            )
            self.graph.add(
                (subject_uri, RDFS.label, Literal(_normalise_text(subject)))
            )

        if object_type:
            object_node = RESOURCE[_safe_identifier(object_value)]
            self.graph.add((object_node, RDF.type, SERENDIB[object_type]))
            self.graph.add(
                (
                    object_node,
                    RDFS.label,
                    Literal(_normalise_text(object_value)),
                )
            )
        else:
            object_node = Literal(_normalise_text(object_value))

        self.graph.add((subject_uri, predicate_uri, object_node))

        identity = "|".join(
            (
                str(subject_uri),
                str(predicate_uri),
                str(object_node),
                source.title,
                source.publisher,
                str(source.page),
                source.section,
                source.url,
                source.document_id,
            )
        )
        statement_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        statement_uri = PROVENANCE[f"statement-{statement_id}"]

        self.graph.add((statement_uri, RDF.type, RDF.Statement))
        self.graph.add((statement_uri, RDF.subject, subject_uri))
        self.graph.add((statement_uri, RDF.predicate, predicate_uri))
        self.graph.add((statement_uri, RDF.object, object_node))
        self.graph.add((statement_uri, DCTERMS.title, Literal(source.title)))
        self.graph.add(
            (statement_uri, DCTERMS.publisher, Literal(source.publisher))
        )
        self.graph.add(
            (
                statement_uri,
                PROVENANCE.page,
                Literal(source.page, datatype=XSD.integer),
            )
        )

        if source.section:
            self.graph.add(
                (statement_uri, PROVENANCE.section, Literal(source.section))
            )
        if source.url:
            self.graph.add(
                (statement_uri, PROVENANCE.url, Literal(source.url))
            )
        if source.document_id:
            self.graph.add(
                (
                    statement_uri,
                    PROVENANCE.document_id,
                    Literal(source.document_id),
                )
            )
        if source.institution:
            self.graph.add(
                (
                    statement_uri,
                    PROVENANCE.institution,
                    Literal(source.institution),
                )
            )
        if source.effective_date:
            self.graph.add(
                (
                    statement_uri,
                    PROVENANCE.effective_date,
                    Literal(source.effective_date, datatype=XSD.date),
                )
            )

        return statement_uri

    def query(self, question: str, limit: int = 5) -> dict[str, Any]:
        """Find relevant facts using SPARQL and return agent-compatible evidence."""
        if not question.strip():
            return {"facts": [], "evidence": [], "citations": []}
        if limit < 1 or limit > 50:
            raise KnowledgeGraphError("Query limit must be between 1 and 50.")

        # SPARQL retrieves only reified statements with explicit provenance.
        sparql = """
            SELECT ?statement ?subject ?predicate ?object
                   ?title ?publisher ?page ?section ?url
                   ?document_id ?institution ?effective_date
            WHERE {
                ?statement a rdf:Statement ;
                           rdf:subject ?subject ;
                           rdf:predicate ?predicate ;
                           rdf:object ?object ;
                           dcterms:title ?title ;
                           dcterms:publisher ?publisher ;
                           provenance:page ?page .
                OPTIONAL { ?statement provenance:section ?section . }
                OPTIONAL { ?statement provenance:url ?url . }
                OPTIONAL { ?statement provenance:document_id ?document_id . }
                OPTIONAL { ?statement provenance:institution ?institution . }
                OPTIONAL { ?statement provenance:effective_date ?effective_date . }
            }
        """

        rows = self.graph.query(
            sparql,
            initNs={
                "rdf": RDF,
                "dcterms": DCTERMS,
                "provenance": PROVENANCE,
            },
        )

        terms = {
            token.casefold()
            for token in re.findall(r"[a-zA-Z0-9]{2,}", question)
        }
        candidates: list[dict[str, Any]] = []

        for row in rows:
            subject_label = self._label(row.subject)
            predicate_label = str(row.predicate).rsplit("#", 1)[-1]
            object_label = self._label(row.object)
            searchable = " ".join(
                (
                    subject_label,
                    predicate_label,
                    object_label,
                    str(row.title),
                    str(row.section or ""),
                )
            ).casefold()

            matched_terms = sum(1 for term in terms if term in searchable)
            if not matched_terms:
                continue

            fact_text = (
                f"{subject_label} {predicate_label.replace('_', ' ').lower()} "
                f"{object_label}."
            )
            candidates.append(
                {
                    "statement": str(row.statement),
                    "text": fact_text,
                    "source": str(row.title),
                    "publisher": str(row.publisher),
                    "page": int(row.page),
                    "section": str(row.section or ""),
                    "url": str(row.url or ""),
                    "document_id": str(row.document_id or ""),
                    "institution": str(row.institution or ""),
                    "effective_date": str(row.effective_date or ""),
                    "score": matched_terms,
                }
            )

        candidates.sort(
            key=lambda item: (-item["score"], item["source"], item["page"])
        )
        selected = candidates[:limit]

        evidence: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        facts: list[dict[str, Any]] = []

        for index, item in enumerate(selected, start=1):
            evidence_id = f"kg-evidence-{index}"
            citation_id = f"kg-cite-{index}"

            evidence.append(
                {
                    "id": evidence_id,
                    "text": item["text"],
                    "source": item["source"],
                    "page": item["page"],
                    "section": item["section"],
                    "title": item["source"],
                    "publisher": item["publisher"],
                    "url": item["url"],
                    "document_id": item["document_id"],
                    "institution": item["institution"],
                    "effective_date": item["effective_date"],
                }
            )
            citations.append(
                {
                    "id": citation_id,
                    "evidence_id": evidence_id,
                    "source": item["source"],
                    "page": item["page"],
                    "section": item["section"],
                    "title": item["source"],
                    "publisher": item["publisher"],
                    "url": item["url"],
                }
            )
            facts.append(
                {
                    "text": item["text"],
                    "evidence_id": evidence_id,
                    "citation_id": citation_id,
                }
            )

        return {
            "facts": facts,
            "evidence": evidence,
            "citations": citations,
        }

    def _label(self, node: Any) -> str:
        """Resolve an RDF node to its label or literal value."""
        if isinstance(node, Literal):
            return str(node)
        label = self.graph.value(node, RDFS.label)
        if label is not None:
            return str(label)
        return str(node).rsplit("/", 1)[-1].rsplit("#", 1)[-1]

    def save(self, path: str | Path) -> None:
        """Save the graph as Turtle."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(destination=str(destination), format="turtle")

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeGraph:
        """Load an existing Turtle graph."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Knowledge graph file not found: {source}")

        graph = Graph()
        graph.parse(source=str(source), format="turtle")
        instance = cls(graph=graph)
        instance._validate_loaded_graph()
        return instance

    def _validate_loaded_graph(self) -> None:
        """Reject loaded fact statements that lack mandatory provenance."""
        for statement in self.graph.subjects(RDF.type, RDF.Statement):
            required = (
                RDF.subject,
                RDF.predicate,
                RDF.object,
                DCTERMS.title,
                DCTERMS.publisher,
                PROVENANCE.page,
            )
            if any(self.graph.value(statement, predicate) is None
                   for predicate in required):
                raise KnowledgeGraphError(
                    "Loaded graph contains a fact without complete provenance."
                )

            predicate = self.graph.value(statement, RDF.predicate)
            if predicate not in ALLOWED_RELATIONSHIPS:
                raise KnowledgeGraphError(
                    "Loaded graph contains an unsupported relationship."
                )


def create_knowledge_graph(
    path: str | Path | None = None,
) -> KnowledgeGraph:
    """Create a graph or load a previously saved Turtle graph."""
    if path is not None and Path(path).is_file():
        return KnowledgeGraph.load(path)
    return KnowledgeGraph()
