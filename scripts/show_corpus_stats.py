"""Show quick corpus artifact statistics for CLI monitoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from papermind.utils.config import load_yaml_config
from papermind.utils.jsonl import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    corpus = config.get("corpus", {})
    raw_path = Path(corpus.get("raw_path", "data/raw/arxiv_sample.jsonl"))
    raw_parquet_path = Path(corpus.get("raw_parquet_path", "data/raw/arxiv_metadata.parquet"))
    processed_path = Path(corpus.get("processed_path", "data/processed/papers.jsonl"))

    print("[PaperMind] Corpus stats")
    if raw_path.exists():
        print(f"raw_jsonl_rows={len(read_jsonl(raw_path))}")
    else:
        print("raw_jsonl_rows=missing")
    if raw_parquet_path.exists():
        print(f"raw_parquet_rows={len(pd.read_parquet(raw_parquet_path))}")
    else:
        print("raw_parquet_rows=missing")
    if processed_path.exists():
        rows = read_jsonl(processed_path)
        print(f"processed_rows={len(rows)}")
        print(f"papers_with_chunks={sum(bool(row.get('chunked_text')) for row in rows)}")
        print(f"papers_with_citations={sum(bool(row.get('citations')) for row in rows)}")
    else:
        print("processed_rows=missing")


if __name__ == "__main__":
    main()
