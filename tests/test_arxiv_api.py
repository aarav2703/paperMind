import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from papermind.ingestion.arxiv import paper_record_from_metadata
from papermind.ingestion.arxiv_client import (
    ARXIV_MAX_PAGE_SIZE,
    ArxivClient,
    build_search_query,
    parse_arxiv_feed,
)
from papermind.ingestion.corpus import CorpusBuilder
from papermind.utils.jsonl import read_jsonl


def test_parse_arxiv_feed_normalizes_entry() -> None:
    parser = SimpleNamespace(
        parse=lambda _: SimpleNamespace(
            entries=[
                SimpleNamespace(
                    id="http://arxiv.org/abs/2401.12345v1",
                    title=" Retrieval for Scientific QA ",
                    summary=" We study retrieval for scientific question answering. ",
                    authors=[SimpleNamespace(name="Alice Smith"), SimpleNamespace(name="Bob Jones")],
                    published="2024-01-18T00:00:00Z",
                    updated="2024-01-20T00:00:00Z",
                    arxiv_primary_category={"term": "cs.CL"},
                    tags=[{"term": "cs.CL"}, {"term": "cs.IR"}],
                    links=[
                        {"href": "http://arxiv.org/abs/2401.12345v1", "rel": "alternate"},
                        {"href": "http://arxiv.org/pdf/2401.12345v1.pdf", "title": "pdf", "rel": "related"},
                    ],
                )
            ]
        )
    )

    with patch("papermind.ingestion.arxiv_client._import_feedparser", return_value=parser):
        records = parse_arxiv_feed("<feed />")

    assert len(records) == 1
    record = records[0]
    assert record["paper_id"] == "2401.12345v1"
    assert record["title"] == "Retrieval for Scientific QA"
    assert record["authors"] == ["Alice Smith", "Bob Jones"]
    assert record["primary_category"] == "cs.CL"
    assert record["categories"] == ["cs.CL", "cs.IR"]
    assert record["pdf_url"] == "http://arxiv.org/pdf/2401.12345v1.pdf"


def test_paper_record_from_metadata_maps_expected_fields() -> None:
    record = paper_record_from_metadata(
        {
            "paper_id": "2401.12345v1",
            "title": "Retrieval for Scientific QA",
            "abstract": "We study retrieval for scientific question answering.",
            "authors": ["Alice Smith", "Bob Jones"],
            "published_date": "2024-01-18T00:00:00Z",
            "updated_date": "2024-01-20T00:00:00Z",
            "primary_category": "cs.CL",
            "categories": ["cs.CL", "cs.IR"],
            "pdf_url": "http://arxiv.org/pdf/2401.12345v1.pdf",
            "arxiv_url": "http://arxiv.org/abs/2401.12345v1",
            "source": "arxiv_api",
        },
        chunk_size=64,
        chunk_overlap=8,
    )

    assert record.paper_id == "2401.12345v1"
    assert record.year == 2024
    assert record.graph_metadata["pdf_url"] == "http://arxiv.org/pdf/2401.12345v1.pdf"


def test_build_search_query_joins_clauses() -> None:
    query = build_search_query("cat:cs.CL", 'all:"retrieval"', operator="AND")
    assert query == 'cat:cs.CL AND all:"retrieval"'


def test_client_build_url_encodes_query() -> None:
    url = ArxivClient().build_url('cat:cs.CL AND all:"retrieval"', max_results=10, start=5)
    assert "search_query=cat%3Acs.CL+AND+all%3A%22retrieval%22" in url
    assert "max_results=10" in url
    assert "start=5" in url


def test_client_search_uses_paging_and_respects_page_size_limit() -> None:
    client = ArxivClient(request_delay_seconds=0.0)
    pages = {
        0: [{"paper_id": "p1"}, {"paper_id": "p2"}],
        2: [{"paper_id": "p3"}],
    }

    with patch.object(client, "fetch_page", side_effect=["page-1", "page-2"]):
        with patch("papermind.ingestion.arxiv_client.parse_arxiv_feed", side_effect=lambda payload: pages[0] if payload == "page-1" else pages[2]):
            records = client.search("all:test", max_results=3, page_size=2)

    assert [record["paper_id"] for record in records] == ["p1", "p2", "p3"]

    try:
        client.search("all:test", max_results=1, page_size=ARXIV_MAX_PAGE_SIZE + 1)
    except ValueError as exc:
        assert "page_size" in str(exc)
    else:
        raise AssertionError("Expected ValueError for oversized page_size")


def test_corpus_builder_can_use_arxiv_api_source() -> None:
    test_dir = _make_test_dir("arxiv-api")
    raw_path = test_dir / "raw.jsonl"
    raw_parquet_path = test_dir / "arxiv_metadata.parquet"
    processed_path = test_dir / "processed.jsonl"
    config = {
        "corpus": {
            "source_type": "arxiv_api",
            "raw_path": str(raw_path),
            "raw_parquet_path": str(raw_parquet_path),
            "processed_path": str(processed_path),
            "chunk_size": 64,
            "chunk_overlap": 8,
            "arxiv_api": {
                "search_query": "cat:cs.CL",
                "max_results": 1,
                "start": 0,
                "page_size": 1,
                "sort_by": "relevance",
                "sort_order": "descending",
            },
        }
    }
    records = [
        paper_record_from_metadata(
            {
                "paper_id": "2401.12345v1",
                "title": "Retrieval for Scientific QA",
                "abstract": "We study retrieval for scientific question answering.",
                "authors": ["Alice Smith"],
                "published_date": "2024-01-18T00:00:00Z",
                "updated_date": "2024-01-20T00:00:00Z",
                "primary_category": "cs.CL",
                "categories": ["cs.CL"],
                "pdf_url": "http://arxiv.org/pdf/2401.12345v1.pdf",
                "arxiv_url": "http://arxiv.org/abs/2401.12345v1",
                "source": "arxiv_api",
            }
        )
    ]

    try:
        with patch("papermind.ingestion.corpus.fetch_arxiv_api_records", return_value=records):
            CorpusBuilder.from_config(config).build()

        raw_records = read_jsonl(raw_path)
        processed_records = read_jsonl(processed_path)
        parquet_frame = pd.read_parquet(raw_parquet_path)
        assert len(raw_records) == 1
        assert len(processed_records) == 1
        assert len(parquet_frame) == 1
        assert processed_records[0]["paper_id"] == "2401.12345v1"
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def _make_test_dir(prefix: str) -> Path:
    root = Path("tests") / "_tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path
