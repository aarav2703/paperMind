"""BM25 sparse retrieval baseline."""

from __future__ import annotations

import re
from pathlib import Path

from papermind.processing.schema import RetrievalResult
from papermind.retrieval.base import BaseRetriever
from papermind.retrieval.workspace import RetrievalWorkspace
from papermind.retrieval.workspace import _bm25_score
from papermind.retrieval.workspace import _inverse_document_frequency
from papermind.retrieval.workspace import _term_frequencies

TOKEN_PATTERN = re.compile(r"\b\w+\b")


class BM25Retriever(BaseRetriever):
    """Keyword-first retrieval baseline over normalized text fields."""

    mode_name = "bm25"

    def __init__(self, config: dict, workspace: RetrievalWorkspace | None = None) -> None:
        super().__init__(config, workspace=workspace)
        retrieval_config = config.get("retrieval", {})
        self.index_path = Path(retrieval_config.get("bm25", {}).get("index_path", "data/indices/bm25.pkl"))

    def build_index(self) -> None:
        self.workspace.build_bm25_index()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        if not query.strip():
            return []
        documents = self.workspace.get_documents()
        ranked = self.workspace.bm25_search(query, top_k=top_k)
        results: list[RetrievalResult] = []
        for index, score in ranked:
            document = documents[index]
            results.append(
                RetrievalResult(
                    paper_id=document["paper_id"],
                    score=float(score),
                    metadata={"title": document.get("title", ""), "year": document.get("year")},
                )
            )
        return results


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 indexing."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]
