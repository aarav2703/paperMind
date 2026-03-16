"""Dataset preparation helpers for reranker fine-tuning."""

from __future__ import annotations

from papermind.retrieval.registry import build_retrievers_from_config
from papermind.retrieval.workspace import get_retrieval_workspace
from papermind.utils.jsonl import read_jsonl, write_jsonl


def build_reranker_examples(
    corpus_path: str,
    queries_path: str,
    qrels_path: str,
    negatives_per_query: int = 2,
    bm25_index_path: str | None = None,
    config: dict | None = None,
    hard_negative_sources: list[str] | None = None,
) -> list[dict]:
    """Create query-document training pairs for relevance modeling."""
    workspace = get_retrieval_workspace(
        {
            **dict(config or {}),
            "corpus": {"processed_path": corpus_path},
            "retrieval": {
                **dict((config or {}).get("retrieval", {})),
                "bm25": {
                    **dict((config or {}).get("retrieval", {}).get("bm25", {})),
                    "index_path": bm25_index_path or "data/indices/reranker_bm25.pkl",
                },
            },
        }
    )
    corpus_rows = workspace.get_documents()
    queries = read_jsonl(queries_path)
    qrels = read_jsonl(qrels_path)
    doc_lookup = {row["paper_id"]: row for row in corpus_rows}
    relevant_by_query: dict[str, set[str]] = {}
    for row in qrels:
        if int(row.get("relevance", 0)) > 0:
            relevant_by_query.setdefault(row["query_id"], set()).add(row["paper_id"])

    retriever_config = dict(config or {})
    retriever_config.setdefault("corpus", {"processed_path": corpus_path})
    retrieval_section = retriever_config.setdefault("retrieval", {})
    retrieval_section.setdefault("bm25", {"index_path": bm25_index_path or "data/indices/reranker_bm25.pkl"})
    sources = hard_negative_sources or ["bm25", "dense", "graph"]
    retrieval_section["modes"] = sources
    retrievers = build_retrievers_from_config(retriever_config, workspace=workspace)
    for retriever in retrievers.values():
        retriever.build_index()

    examples: list[dict] = []
    for query_record in queries:
        query_id = query_record["query_id"]
        query_text = query_record["query"]
        positives = relevant_by_query.get(query_id, set())

        for paper_id in positives:
            document = doc_lookup.get(paper_id)
            if not document:
                continue
            examples.append(_example_from_document(query_id, query_text, document, label=1))

        negatives = _mine_hard_negatives(
            query_text=query_text,
            positives=positives,
            retrievers=retrievers,
            negatives_per_query=negatives_per_query,
        )
        for paper_id, source in negatives:
            document = doc_lookup.get(paper_id)
            if not document:
                continue
            example = _example_from_document(query_id, query_text, document, label=0)
            example["negative_source"] = source
            examples.append(example)

    return examples


def write_reranker_examples(path: str, examples: list[dict]) -> None:
    """Persist reranker training examples to JSONL."""
    write_jsonl(path, examples)


def _example_from_document(query_id: str, query_text: str, document: dict, label: int) -> dict:
    return {
        "query_id": query_id,
        "query": query_text,
        "paper_id": document["paper_id"],
        "title": document.get("title", ""),
        "abstract": document.get("abstract", ""),
        "text": f'{document.get("title", "")} {document.get("abstract", "")}'.strip(),
        "label": int(label),
    }


def _mine_hard_negatives(
    query_text: str,
    positives: set[str],
    retrievers: dict[str, object],
    negatives_per_query: int,
) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    per_source_budget = max(3, negatives_per_query * 2)
    for source, retriever in retrievers.items():
        for result in retriever.retrieve(query_text, top_k=per_source_budget):
            if result.paper_id in positives or result.paper_id in seen:
                continue
            seen.add(result.paper_id)
            candidates.append((result.paper_id, source))
    return candidates[:negatives_per_query]
