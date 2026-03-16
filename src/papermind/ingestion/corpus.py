"""Corpus construction for metadata-first scientific retrieval experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

from papermind.ingestion.arxiv import (
    build_search_query,
    fetch_arxiv_api_records,
    fetch_arxiv_api_records_resumable,
    load_arxiv_records,
    normalize_record_deduplicated,
    save_records_as_jsonl,
    save_records_as_parquet,
)
from papermind.utils.monitoring import StateWriter
from papermind.utils.monitoring import ensure_dir
from papermind.utils.monitoring import get_job_logger
from papermind.utils.jsonl import write_jsonl


@dataclass
class CorpusBuilder:
    """Build a normalized corpus suitable for indexing and evaluation."""

    config: dict

    @classmethod
    def from_config(cls, config: dict) -> "CorpusBuilder":
        return cls(config=config)

    def build(self) -> None:
        """Create processed corpus artifacts from raw inputs."""
        corpus_config = self.config.get("corpus", {})
        raw_path = corpus_config["raw_path"]
        processed_path = corpus_config["processed_path"]
        chunk_size = corpus_config.get("chunk_size", 512)
        chunk_overlap = corpus_config.get("chunk_overlap", 64)
        source_type = corpus_config.get("source_type", "local_jsonl")
        logs_dir = ensure_dir(corpus_config.get("logs_dir", "logs"))
        log_path = Path(logs_dir) / "build_corpus.log"
        state_path = Path(corpus_config.get("state_path", "data/intermediate/build_corpus.state.json"))
        logger = get_job_logger("papermind.build_corpus", log_path)
        state = StateWriter(state_path)

        if source_type == "arxiv_api":
            api_config = corpus_config.get("arxiv_api", {})
            search_query = api_config.get("search_query")
            if not search_query:
                search_query = build_search_query(*api_config.get("query_clauses", ["all:transformer"]))
            logger.info("Fetching arXiv records for query=%s max_results=%s", search_query, api_config.get("max_results", 100))
            raw_parquet_path = corpus_config.get("raw_parquet_path", "data/raw/arxiv_metadata.parquet")
            if api_config.get("resume", False):
                records = fetch_arxiv_api_records_resumable(
                    search_query=search_query,
                    raw_path=raw_path,
                    raw_parquet_path=raw_parquet_path,
                    state_path=str(state_path),
                    max_results=api_config.get("max_results", 100),
                    start=api_config.get("start", 0),
                    page_size=api_config.get("page_size", 100),
                    sort_by=api_config.get("sort_by", "relevance"),
                    sort_order=api_config.get("sort_order", "descending"),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    resume=bool(api_config.get("resume", False)),
                    logger=logger,
                )
            else:
                records = fetch_arxiv_api_records(
                    search_query=search_query,
                    max_results=api_config.get("max_results", 100),
                    start=api_config.get("start", 0),
                    page_size=api_config.get("page_size", 100),
                    sort_by=api_config.get("sort_by", "relevance"),
                    sort_order=api_config.get("sort_order", "descending"),
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                records = normalize_record_deduplicated(records)
                save_records_as_parquet(records, raw_parquet_path)
                save_records_as_jsonl(records, raw_path)
        else:
            logger.info("Loading local records from %s", raw_path)
            records = normalize_record_deduplicated(
                list(
                    load_arxiv_records(
                        raw_path,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                )
            )

        state.update(total_records=len(records), raw_path=raw_path, processed_path=processed_path, source_type=source_type)
        write_jsonl(processed_path, (record.to_dict() for record in tqdm(records, desc="Writing processed corpus")))
        logger.info("Wrote %s processed papers to %s", len(records), processed_path)
        print(f"Wrote {len(records)} processed papers to {processed_path}")
