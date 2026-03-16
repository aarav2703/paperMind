"""Rebuild chunked text for the processed corpus."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from tqdm.auto import tqdm

from papermind.processing.chunking import chunk_text
from papermind.processing.schema import PaperRecord
from papermind.utils.config import load_yaml_config
from papermind.utils.jsonl import read_jsonl, write_jsonl
from papermind.utils.monitoring import StateWriter
from papermind.utils.monitoring import build_run_paths
from papermind.utils.monitoring import get_job_logger
from papermind.utils.monitoring import print_stage_banner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    corpus_config = config.get("corpus", {})
    processed_path = corpus_config.get("processed_path", "data/processed/papers.jsonl")
    chunk_size = int(corpus_config.get("chunk_size", 512))
    chunk_overlap = int(corpus_config.get("chunk_overlap", 64))
    log_path, state_path = build_run_paths("build_chunks")
    logger = get_job_logger("papermind.build_chunks", log_path)
    state = StateWriter(state_path)

    print_stage_banner(
        "Rebuilding chunked_text for the processed corpus",
        files_changed=["scripts/build_chunks.py"],
        commands=[
            "python scripts/build_chunks.py",
            f"Get-Content {log_path} -Tail 20",
            f"Get-Content {state_path}",
        ],
    )

    rows = read_jsonl(processed_path)
    updated_rows: list[dict] = []
    for index, row in enumerate(tqdm(rows, desc="Chunking papers"), start=1):
        record = PaperRecord.from_dict(row)
        record.chunked_text = chunk_text(record.abstract, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        updated_rows.append(record.to_dict())
        if index % 100 == 0:
            state.update(processed_path=processed_path, processed_records=index, total_records=len(rows))

    write_jsonl(processed_path, updated_rows)
    state.update(processed_path=processed_path, processed_records=len(rows), total_records=len(rows), done=True)
    logger.info("Updated chunked_text for %s records at %s", len(rows), processed_path)


if __name__ == "__main__":
    main()
