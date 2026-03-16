"""Weakly supervised retrieval benchmark construction."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from papermind.processing.entities import extract_entities
from papermind.processing.schema import PaperRecord
from papermind.utils.jsonl import read_jsonl
from papermind.utils.jsonl import write_jsonl


@dataclass
class RetrievalBenchmarkBuilder:
    """Create weakly supervised retrieval queries with multiple difficulty types."""

    corpus_path: str
    queries_path: str
    qrels_path: str
    metadata_path: str
    seed: int = 42
    max_lexical_queries: int = 40
    max_author_queries: int = 40
    max_method_queries: int = 40
    max_concept_queries: int = 80
    max_method_concept_queries: int = 80
    max_category_queries: int = 40

    def build(self) -> dict[str, int]:
        rng = random.Random(self.seed)
        records = [PaperRecord.from_dict(row) for row in read_jsonl(self.corpus_path)]
        entities_by_paper = {record.paper_id: extract_entities(record) for record in records}

        queries: list[dict] = []
        qrels: list[dict] = []
        metadata = {"seed": self.seed, "query_types": {}, "corpus_size": len(records)}

        query_groups = [
            ("lexical_seed", _build_lexical_queries(records, entities_by_paper, self.max_lexical_queries, rng)),
            ("author", _build_author_queries(records, self.max_author_queries, rng)),
            ("method", _build_method_queries(records, entities_by_paper, self.max_method_queries, rng)),
            ("concept", _build_concept_queries(records, entities_by_paper, self.max_concept_queries, rng)),
            (
                "method_concept",
                _build_method_concept_queries(records, entities_by_paper, self.max_method_concept_queries, rng),
            ),
            ("category", _build_category_queries(records, self.max_category_queries, rng)),
        ]

        for query_type, items in query_groups:
            metadata["query_types"][query_type] = {
                "num_queries": len(items),
                "avg_relevant_docs": round(
                    sum(len(item["qrels"]) for item in items) / len(items),
                    2,
                )
                if items
                else 0.0,
            }
            for item in items:
                queries.append(item["query"])
                qrels.extend(item["qrels"])

        write_jsonl(self.queries_path, queries)
        write_jsonl(self.qrels_path, qrels)
        metadata_resolved = Path(self.metadata_path)
        metadata_resolved.parent.mkdir(parents=True, exist_ok=True)
        metadata_resolved.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return {
            "num_records": len(records),
            "num_queries": len(queries),
            "num_qrels": len(qrels),
            "num_lexical_queries": metadata["query_types"]["lexical_seed"]["num_queries"],
            "num_author_queries": metadata["query_types"]["author"]["num_queries"],
            "num_method_queries": metadata["query_types"]["method"]["num_queries"],
            "num_concept_queries": metadata["query_types"]["concept"]["num_queries"],
            "num_method_concept_queries": metadata["query_types"]["method_concept"]["num_queries"],
            "num_category_queries": metadata["query_types"]["category"]["num_queries"],
        }


def _build_lexical_queries(
    records: list[PaperRecord],
    entities_by_paper: dict[str, dict[str, list[str]]],
    max_queries: int,
    rng: random.Random,
) -> list[dict]:
    shuffled = records.copy()
    rng.shuffle(shuffled)
    built: list[dict] = []
    for record in shuffled:
        entities = entities_by_paper.get(record.paper_id, {})
        query_text = _seed_query_text(record, entities)
        if not query_text:
            continue
        query_id = f"lexical_{len(built) + 1}"
        built.append(
            {
                "query": {
                    "query_id": query_id,
                    "query": query_text,
                    "benchmark_type": "lexical_seed",
                    "source_paper_id": record.paper_id,
                },
                "qrels": [{"query_id": query_id, "paper_id": record.paper_id, "relevance": 1}],
            }
        )
        if len(built) >= max_queries:
            break
    return built


def _build_author_queries(records: list[PaperRecord], max_queries: int, rng: random.Random) -> list[dict]:
    author_to_papers: dict[str, set[str]] = defaultdict(set)
    for record in records:
        for author in record.authors:
            if author.strip():
                author_to_papers[author.strip()].add(record.paper_id)

    candidates = [
        (author, sorted(paper_ids))
        for author, paper_ids in author_to_papers.items()
        if 2 <= len(paper_ids) <= 12
    ]
    rng.shuffle(candidates)

    built: list[dict] = []
    for author, paper_ids in candidates:
        query_id = f"author_{len(built) + 1}"
        built.append(
            {
                "query": {
                    "query_id": query_id,
                    "query": f"papers by {author}",
                    "benchmark_type": "author",
                    "facet_value": author,
                },
                "qrels": [{"query_id": query_id, "paper_id": paper_id, "relevance": 1} for paper_id in paper_ids],
            }
        )
        if len(built) >= max_queries:
            break
    return built


def _build_method_queries(
    records: list[PaperRecord],
    entities_by_paper: dict[str, dict[str, list[str]]],
    max_queries: int,
    rng: random.Random,
) -> list[dict]:
    method_to_papers = _index_entity_membership(records, entities_by_paper, "methods")
    candidates = [
        (method, sorted(paper_ids))
        for method, paper_ids in method_to_papers.items()
        if 2 <= len(paper_ids) <= 60
    ]
    rng.shuffle(candidates)

    built: list[dict] = []
    for method, paper_ids in candidates:
        query_id = f"method_{len(built) + 1}"
        built.append(
            {
                "query": {
                    "query_id": query_id,
                    "query": f"papers using {method}",
                    "benchmark_type": "method",
                    "facet_value": method,
                },
                "qrels": [{"query_id": query_id, "paper_id": paper_id, "relevance": 1} for paper_id in paper_ids],
            }
        )
        if len(built) >= max_queries:
            break
    return built


def _build_concept_queries(
    records: list[PaperRecord],
    entities_by_paper: dict[str, dict[str, list[str]]],
    max_queries: int,
    rng: random.Random,
) -> list[dict]:
    concept_to_papers = _index_entity_membership(records, entities_by_paper, "concepts")
    candidates = [
        (concept, sorted(paper_ids))
        for concept, paper_ids in concept_to_papers.items()
        if 2 <= len(paper_ids) <= 60
    ]
    rng.shuffle(candidates)

    built: list[dict] = []
    for concept, paper_ids in candidates:
        query_id = f"concept_{len(built) + 1}"
        built.append(
            {
                "query": {
                    "query_id": query_id,
                    "query": f"research on {concept}",
                    "benchmark_type": "concept",
                    "facet_value": concept,
                },
                "qrels": [{"query_id": query_id, "paper_id": paper_id, "relevance": 1} for paper_id in paper_ids],
            }
        )
        if len(built) >= max_queries:
            break
    return built


def _build_method_concept_queries(
    records: list[PaperRecord],
    entities_by_paper: dict[str, dict[str, list[str]]],
    max_queries: int,
    rng: random.Random,
) -> list[dict]:
    pair_to_papers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in records:
        entities = entities_by_paper.get(record.paper_id, {})
        methods = entities.get("methods", [])[:3]
        concepts = entities.get("concepts", [])[:4]
        for method in methods:
            for concept in concepts:
                pair_to_papers[(method, concept)].add(record.paper_id)

    candidates = [
        ((method, concept), sorted(paper_ids))
        for (method, concept), paper_ids in pair_to_papers.items()
        if 2 <= len(paper_ids) <= 24
    ]
    rng.shuffle(candidates)

    built: list[dict] = []
    for (method, concept), paper_ids in candidates:
        query_id = f"method_concept_{len(built) + 1}"
        built.append(
            {
                "query": {
                    "query_id": query_id,
                    "query": f"papers using {method} for {concept}",
                    "benchmark_type": "method_concept",
                    "facet_value": f"{method}::{concept}",
                },
                "qrels": [{"query_id": query_id, "paper_id": paper_id, "relevance": 1} for paper_id in paper_ids],
            }
        )
        if len(built) >= max_queries:
            break
    return built


def _build_category_queries(records: list[PaperRecord], max_queries: int, rng: random.Random) -> list[dict]:
    category_to_papers: dict[str, set[str]] = defaultdict(set)
    for record in records:
        for category in record.categories:
            category_to_papers[category].add(record.paper_id)

    max_docs = max(2, int(0.35 * len(records)))
    candidates = [
        (category, sorted(paper_ids))
        for category, paper_ids in category_to_papers.items()
        if 2 <= len(paper_ids) <= max_docs
    ]
    rng.shuffle(candidates)

    built: list[dict] = []
    for category, paper_ids in candidates:
        query_id = f"category_{len(built) + 1}"
        built.append(
            {
                "query": {
                    "query_id": query_id,
                    "query": f"papers in {category}",
                    "benchmark_type": "category",
                    "facet_value": category,
                },
                "qrels": [{"query_id": query_id, "paper_id": paper_id, "relevance": 1} for paper_id in paper_ids],
            }
        )
        if len(built) >= max_queries:
            break
    return built


def _index_entity_membership(
    records: list[PaperRecord],
    entities_by_paper: dict[str, dict[str, list[str]]],
    field: str,
) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for record in records:
        entities = entities_by_paper.get(record.paper_id, {})
        for value in entities.get(field, [])[:6]:
            if value:
                grouped[value].add(record.paper_id)
    return grouped


def _seed_query_text(record: PaperRecord, entities: dict[str, list[str]]) -> str:
    methods = entities.get("methods", [])
    concepts = entities.get("concepts", [])
    categories = [category for category in record.categories if category not in {"cs.AI", "cs.CL", "cs.LG"}]

    if methods and concepts:
        return f"research on {concepts[0]} using {methods[0]}"
    if concepts:
        return f"papers about {concepts[0]}"
    if methods:
        return f"papers using {methods[0]}"
    if categories:
        return f"papers in {categories[0]}"
    if record.primary_category:
        return f"papers in {record.primary_category}"
    return ""
