"""Lightweight arXiv API client for metadata ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ARXIV_API_BASE_URL = "http://export.arxiv.org/api/query"
ARXIV_MAX_PAGE_SIZE = 2000
ARXIV_MAX_RESULTS = 30000
ARXIV_REQUEST_DELAY_SECONDS = 3.0


@dataclass
class ArxivClient:
    """Minimal arXiv API client with pagination and rate limiting."""

    base_url: str = ARXIV_API_BASE_URL
    request_delay_seconds: float = ARXIV_REQUEST_DELAY_SECONDS
    user_agent: str = "PaperMind/0.1.0"

    def build_url(
        self,
        search_query: str,
        start: int = 0,
        max_results: int = 100,
        sort_by: str = "relevance",
        sort_order: str = "descending",
    ) -> str:
        """Build a query URL for the arXiv API."""
        params = {
            "search_query": search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        return f"{self.base_url}?{urlencode(params)}"

    def search(
        self,
        search_query: str,
        max_results: int = 100,
        start: int = 0,
        page_size: int = 100,
        sort_by: str = "relevance",
        sort_order: str = "descending",
    ) -> list[dict[str, Any]]:
        """Fetch arXiv metadata records with paging and rate limiting."""
        if max_results <= 0:
            return []
        if max_results > ARXIV_MAX_RESULTS:
            raise ValueError(f"arXiv max_results must be <= {ARXIV_MAX_RESULTS}")
        if page_size <= 0 or page_size > ARXIV_MAX_PAGE_SIZE:
            raise ValueError(f"arXiv page_size must be between 1 and {ARXIV_MAX_PAGE_SIZE}")

        collected: list[dict[str, Any]] = []
        next_start = start
        remaining = max_results

        while remaining > 0:
            current_page_size = min(page_size, remaining)
            feed = self.fetch_page(
                search_query=search_query,
                start=next_start,
                max_results=current_page_size,
                sort_by=sort_by,
                sort_order=sort_order,
            )
            entries = parse_arxiv_feed(feed)
            if not entries:
                break

            collected.extend(entries)
            next_start += len(entries)
            remaining -= len(entries)

            if len(entries) < current_page_size or remaining <= 0:
                break
            time.sleep(self.request_delay_seconds)

        return collected

    def fetch_page(
        self,
        search_query: str,
        start: int = 0,
        max_results: int = 100,
        sort_by: str = "relevance",
        sort_order: str = "descending",
    ) -> str:
        """Fetch a single Atom feed page from arXiv."""
        request = self.build_url(
            search_query=search_query,
            start=start,
            max_results=max_results,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        http_request = Request(request, headers={"User-Agent": self.user_agent})
        time.sleep(3)
        with urlopen(http_request) as response:  # noqa: S310
            return response.read().decode("utf-8")


def parse_arxiv_feed(feed_xml: str) -> list[dict[str, Any]]:
    """Parse an arXiv Atom feed into normalized metadata rows."""
    feedparser = _import_feedparser()
    feed = feedparser.parse(feed_xml)
    records: list[dict[str, Any]] = []

    for entry in feed.entries:
        records.append(
            {
                "paper_id": _extract_paper_id(entry),
                "title": _clean_text(getattr(entry, "title", "")),
                "abstract": _clean_text(getattr(entry, "summary", "")),
                "authors": [author.name for author in getattr(entry, "authors", []) if getattr(author, "name", "")],
                "published_date": getattr(entry, "published", None),
                "updated_date": getattr(entry, "updated", None),
                "primary_category": _extract_primary_category(entry),
                "categories": _extract_categories(entry),
                "pdf_url": _extract_pdf_url(entry),
                "arxiv_url": getattr(entry, "id", None),
            }
        )

    return records


def build_search_query(*clauses: str, operator: str = "AND") -> str:
    """Join one or more arXiv query clauses with a boolean operator."""
    filtered = [clause.strip() for clause in clauses if clause.strip()]
    if not filtered:
        raise ValueError("At least one non-empty arXiv query clause is required")
    if len(filtered) == 1:
        return filtered[0]
    return f" {operator} ".join(filtered)


def save_arxiv_metadata_parquet(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Persist normalized arXiv metadata rows to Parquet."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path, index=False)
    return path


def _extract_paper_id(entry: Any) -> str:
    entry_id = getattr(entry, "id", "")
    if not entry_id:
        return ""
    return entry_id.rstrip("/").split("/")[-1]


def _extract_primary_category(entry: Any) -> str | None:
    primary = getattr(entry, "arxiv_primary_category", None)
    if isinstance(primary, dict):
        return primary.get("term")
    if hasattr(primary, "term"):
        return primary.term
    tags = getattr(entry, "tags", []) or []
    return tags[0].get("term") if tags else None


def _extract_categories(entry: Any) -> list[str]:
    tags = getattr(entry, "tags", []) or []
    return [tag.get("term") for tag in tags if tag.get("term")]


def _extract_pdf_url(entry: Any) -> str | None:
    links = getattr(entry, "links", []) or []
    for link in links:
        href = getattr(link, "href", None) or link.get("href")
        title = getattr(link, "title", None) or link.get("title")
        rel = getattr(link, "rel", None) or link.get("rel")
        if title == "pdf" or (href and rel == "related" and href.endswith(".pdf")):
            return href
    for link in links:
        href = getattr(link, "href", None) or link.get("href")
        if href and href.endswith(".pdf"):
            return href
    return None


def _clean_text(text: str) -> str:
    return " ".join((text or "").split())


def _import_feedparser() -> Any:
    try:
        import feedparser  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise ImportError("feedparser is required for arXiv API parsing. Install dependencies from requirements.txt.") from exc
    return feedparser
