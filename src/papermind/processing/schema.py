"""Shared data structures used across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from dataclasses import asdict
from typing import Any


@dataclass
class PaperRecord:
    """Normalized scientific paper record for v1 metadata-first experiments."""

    paper_id: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    categories: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    published_date: str | None = None
    updated_date: str | None = None
    primary_category: str | None = None
    pdf_url: str | None = None
    arxiv_url: str | None = None
    cited_arxiv_ids: list[str] = field(default_factory=list)
    chunked_text: list[str] = field(default_factory=list)
    graph_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record for JSONL persistence."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PaperRecord":
        """Create a record from a serialized mapping."""
        return cls(
            paper_id=payload["paper_id"],
            title=payload.get("title", ""),
            abstract=payload.get("abstract", ""),
            authors=list(payload.get("authors", [])),
            year=payload.get("year"),
            categories=list(payload.get("categories", [])),
            citations=list(payload.get("citations", [])),
            published_date=payload.get("published_date") or payload.get("graph_metadata", {}).get("published_date"),
            updated_date=payload.get("updated_date") or payload.get("graph_metadata", {}).get("updated_date"),
            primary_category=payload.get("primary_category") or payload.get("graph_metadata", {}).get("primary_category"),
            pdf_url=payload.get("pdf_url") or payload.get("graph_metadata", {}).get("pdf_url"),
            arxiv_url=payload.get("arxiv_url") or payload.get("graph_metadata", {}).get("arxiv_url"),
            cited_arxiv_ids=list(payload.get("cited_arxiv_ids", [])),
            chunked_text=list(payload.get("chunked_text", [])),
            graph_metadata=dict(payload.get("graph_metadata", {})),
        )


@dataclass
class RetrievalResult:
    """A scored retrieval result."""

    paper_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
