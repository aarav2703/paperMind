"""arXiv-specific ingestion helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from tqdm.auto import tqdm

from papermind.processing.chunking import chunk_text
from papermind.processing.schema import PaperRecord
from papermind.utils.jsonl import read_jsonl, write_jsonl
from papermind.utils.jsonl import append_jsonl
from papermind.ingestion.arxiv_client import ArxivClient, build_search_query, save_arxiv_metadata_parquet
from papermind.ingestion.arxiv_client import parse_arxiv_feed
from papermind.utils.monitoring import StateWriter

ARXIV_ID_PATTERN = re.compile(r"(?:arXiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)


def load_arxiv_records(source_path: str, chunk_size: int = 512, chunk_overlap: int = 64) -> Iterable[PaperRecord]:
    """Yield normalized paper records from a local arXiv export.

    The v1 loader expects JSONL rows containing metadata and abstracts.
    """
    if not Path(source_path).exists():
        raise FileNotFoundError(f"arXiv source file not found: {source_path}")

    for row in read_jsonl(source_path):
        abstract = (row.get("abstract") or "").strip()
        yield PaperRecord(
            paper_id=str(row["paper_id"]),
            title=(row.get("title") or "").strip(),
            abstract=abstract,
            authors=[str(author) for author in row.get("authors", [])],
            year=_coerce_year(row.get("year")),
            categories=[str(category) for category in row.get("categories", [])],
            citations=[str(citation) for citation in row.get("citations", [])],
            published_date=row.get("published_date") or row.get("graph_metadata", {}).get("published_date"),
            updated_date=row.get("updated_date") or row.get("graph_metadata", {}).get("updated_date"),
            primary_category=row.get("primary_category") or row.get("graph_metadata", {}).get("primary_category"),
            pdf_url=row.get("pdf_url") or row.get("graph_metadata", {}).get("pdf_url"),
            arxiv_url=row.get("arxiv_url") or row.get("graph_metadata", {}).get("arxiv_url"),
            cited_arxiv_ids=list(row.get("cited_arxiv_ids", [])),
            chunked_text=chunk_text(abstract, chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            graph_metadata=dict(row.get("graph_metadata", {})),
        )


def _coerce_year(value: object) -> int | None:
    """Normalize year values while tolerating missing data."""
    if value in (None, ""):
        return None
    return int(value)


def fetch_arxiv_api_records(
    search_query: str,
    max_results: int = 100,
    start: int = 0,
    sort_by: str = "relevance",
    sort_order: str = "descending",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    page_size: int = 100,
) -> list[PaperRecord]:
    """Fetch paper metadata from the public arXiv API and normalize it."""
    client = ArxivClient()
    metadata_rows = client.search(
        search_query=search_query,
        max_results=max_results,
        start=start,
        page_size=page_size,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    return [paper_record_from_metadata(row, chunk_size=chunk_size, chunk_overlap=chunk_overlap) for row in metadata_rows]


def fetch_arxiv_api_records_resumable(
    search_query: str,
    raw_path: str,
    raw_parquet_path: str,
    state_path: str,
    max_results: int = 100,
    start: int = 0,
    sort_by: str = "relevance",
    sort_order: str = "descending",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    page_size: int = 100,
    resume: bool = True,
    logger: object | None = None,
) -> list[PaperRecord]:
    """Fetch arXiv API pages with per-page checkpointing and deduped resume support."""
    client = ArxivClient()
    raw_resolved = Path(raw_path)
    state = StateWriter(state_path)
    existing_rows = read_jsonl(raw_resolved) if resume and raw_resolved.exists() else []
    seen_ids = {row["paper_id"] for row in existing_rows}
    metadata_rows = list(existing_rows)
    fetched_count = len(metadata_rows)
    next_start = start + fetched_count
    progress = tqdm(total=max_results, initial=min(fetched_count, max_results), desc="Fetching arXiv metadata")

    while fetched_count < max_results:
        current_page_size = min(page_size, max_results - fetched_count)
        feed = client.fetch_page(
            search_query=search_query,
            start=next_start,
            max_results=current_page_size,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        page_rows = parse_arxiv_feed(feed)
        if not page_rows:
            break

        new_rows = [row for row in page_rows if row["paper_id"] not in seen_ids]
        for row in new_rows:
            seen_ids.add(row["paper_id"])
        if new_rows:
            append_jsonl(raw_resolved, new_rows)
            metadata_rows.extend(new_rows)
            save_arxiv_metadata_parquet(metadata_rows, raw_parquet_path)

        fetched_count = len(metadata_rows)
        next_start += len(page_rows)
        progress.update(len(new_rows))
        state.update(
            search_query=search_query,
            raw_path=str(raw_resolved),
            raw_parquet_path=raw_parquet_path,
            fetched_count=fetched_count,
            next_start=next_start,
            max_results=max_results,
            last_page_size=len(page_rows),
        )
        if logger is not None and hasattr(logger, "info"):
            logger.info("Fetched %s total records (%s new this page); next_start=%s", fetched_count, len(new_rows), next_start)

        if len(page_rows) < current_page_size:
            break

    progress.close()
    records = [paper_record_from_metadata(row, chunk_size=chunk_size, chunk_overlap=chunk_overlap) for row in metadata_rows[:max_results]]
    return normalize_record_deduplicated(records)


def save_records_as_jsonl(records: list[PaperRecord], path: str | Path) -> None:
    """Persist normalized arXiv records to JSONL."""
    write_jsonl(path, (record.to_dict() for record in records))


def save_records_as_parquet(records: list[PaperRecord], path: str | Path) -> Path:
    """Persist normalized metadata rows to Parquet."""
    return save_arxiv_metadata_parquet([record.to_dict() for record in records], path)


def paper_record_from_metadata(row: dict, chunk_size: int = 512, chunk_overlap: int = 64) -> PaperRecord:
    """Convert normalized arXiv metadata into the shared PaperRecord schema."""
    abstract = (row.get("abstract") or "").strip()
    published_date = row.get("published_date")
    cited_arxiv_ids = sorted(set(_extract_cited_arxiv_ids(f"{row.get('title', '')}\n{abstract}")))
    return PaperRecord(
        paper_id=str(row["paper_id"]),
        title=(row.get("title") or "").strip(),
        abstract=abstract,
        authors=[str(author) for author in row.get("authors", [])],
        year=int(str(published_date)[:4]) if str(published_date)[:4].isdigit() else None,
        categories=[str(category) for category in row.get("categories", [])],
        citations=[str(citation) for citation in row.get("citations", [])] or cited_arxiv_ids,
        published_date=row.get("published_date"),
        updated_date=row.get("updated_date"),
        primary_category=row.get("primary_category"),
        pdf_url=row.get("pdf_url"),
        arxiv_url=row.get("arxiv_url"),
        cited_arxiv_ids=cited_arxiv_ids,
        chunked_text=chunk_text(abstract, chunk_size=chunk_size, chunk_overlap=chunk_overlap),
        graph_metadata={
            "source": row.get("source", "arxiv"),
            "published_date": row.get("published_date"),
            "updated_date": row.get("updated_date"),
            "primary_category": row.get("primary_category"),
            "pdf_url": row.get("pdf_url"),
            "arxiv_url": row.get("arxiv_url"),
            "cited_arxiv_ids": cited_arxiv_ids,
        },
    )


def normalize_record_deduplicated(records: Iterable[PaperRecord]) -> list[PaperRecord]:
    """Deduplicate records by paper id while preserving latest metadata-rich record."""
    deduped: dict[str, PaperRecord] = {}
    for record in records:
        existing = deduped.get(record.paper_id)
        if existing is None or _record_richness(record) >= _record_richness(existing):
            deduped[record.paper_id] = record
    return list(deduped.values())


def _record_richness(record: PaperRecord) -> int:
    return sum(
        bool(value)
        for value in [
            record.abstract,
            record.authors,
            record.categories,
            record.chunked_text,
            record.citations,
            record.cited_arxiv_ids,
            record.pdf_url,
        ]
    )


def _extract_cited_arxiv_ids(text: str) -> list[str]:
    return [match.group(1) for match in ARXIV_ID_PATTERN.finditer(text or "")]
