"""NetworkX-based scientific graph builder."""

from __future__ import annotations

import networkx as nx

from papermind.graph import schema
from papermind.processing.entities import extract_entities
from papermind.processing.schema import PaperRecord


class PaperGraphBuilder:
    """Build a lightweight paper graph that can grow with corpus richness."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_paper(self, record: PaperRecord) -> None:
        self.graph.add_node(
            record.paper_id,
            node_type=schema.NODE_PAPER,
            title=record.title,
            abstract=record.abstract,
            year=record.year,
            categories="|".join(record.categories),
        )

        for author in record.authors:
            author_id = f"author::{author}"
            self.graph.add_node(author_id, node_type=schema.NODE_AUTHOR, name=author)
            self.graph.add_edge(author_id, record.paper_id, relation=schema.REL_AUTHOR_WROTE_PAPER)

        for cited_paper in record.citations:
            node_type = schema.NODE_PAPER if cited_paper in self.graph else schema.NODE_CITED_PAPER
            self.graph.add_node(cited_paper, node_type=node_type)
            self.graph.add_edge(record.paper_id, cited_paper, relation=schema.REL_PAPER_CITES_PAPER)

        for category in record.categories:
            concept_id = f"concept::{category}"
            self.graph.add_node(concept_id, node_type=schema.NODE_CONCEPT, name=category)
            self.graph.add_edge(record.paper_id, concept_id, relation=schema.REL_PAPER_MENTIONS_CONCEPT)
            self.graph.add_edge(concept_id, record.paper_id, relation=schema.REL_PAPER_MENTIONS_CONCEPT)

        entities = extract_entities(record)
        for concept in entities.get("concepts", []):
            concept_id = f"concept::{concept}"
            self.graph.add_node(concept_id, node_type=schema.NODE_CONCEPT, name=concept)
            self.graph.add_edge(record.paper_id, concept_id, relation=schema.REL_PAPER_MENTIONS_CONCEPT)
            self.graph.add_edge(concept_id, record.paper_id, relation=schema.REL_PAPER_MENTIONS_CONCEPT)

        for method in entities.get("methods", []):
            method_id = f"method::{method}"
            self.graph.add_node(method_id, node_type=schema.NODE_METHOD, name=method)
            self.graph.add_edge(record.paper_id, method_id, relation=schema.REL_PAPER_USES_METHOD)
            self.graph.add_edge(method_id, record.paper_id, relation=schema.REL_PAPER_USES_METHOD)

        for dataset in entities.get("datasets", []):
            dataset_id = f"dataset::{dataset}"
            self.graph.add_node(dataset_id, node_type=schema.NODE_DATASET, name=dataset)
            self.graph.add_edge(record.paper_id, dataset_id, relation=schema.REL_PAPER_EVALUATES_ON_DATASET)
            self.graph.add_edge(dataset_id, record.paper_id, relation=schema.REL_PAPER_EVALUATES_ON_DATASET)

        for cited_id in record.cited_arxiv_ids:
            if cited_id == record.paper_id:
                continue
            self.graph.add_node(cited_id, node_type=schema.NODE_CITED_PAPER)
            self.graph.add_edge(record.paper_id, cited_id, relation=schema.REL_PAPER_CITES_PAPER)

    def build(self, records: list[PaperRecord]) -> nx.MultiDiGraph:
        for record in records:
            self.add_paper(record)
        return self.graph
