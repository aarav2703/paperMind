"""Build a reproducible starter corpus from raw scientific metadata."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from papermind.ingestion.corpus import CorpusBuilder
from papermind.utils.config import load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--max-papers", type=int, default=10000)
    parser.add_argument("--page-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-existing-raw", action="store_true")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    corpus_config = config.setdefault("corpus", {})
    if args.use_existing_raw:
        corpus_config["source_type"] = "local_jsonl"
    if args.categories:
        corpus_config["source_type"] = "arxiv_api"
        corpus_config.setdefault("arxiv_api", {})
        corpus_config["arxiv_api"]["query_clauses"] = [f"cat:{category}" for category in args.categories]
        corpus_config["arxiv_api"]["search_query"] = " OR ".join(corpus_config["arxiv_api"]["query_clauses"])
        safe_name = "_".join(category.replace(".", "_") for category in args.categories)
        corpus_config["raw_path"] = f"data/raw/arxiv_{safe_name}_{args.max_papers or corpus_config['arxiv_api'].get('max_results', 100)}.jsonl"
        corpus_config["raw_parquet_path"] = f"data/raw/arxiv_{safe_name}_{args.max_papers or corpus_config['arxiv_api'].get('max_results', 100)}.parquet"
    if args.max_papers is not None:
        corpus_config.setdefault("arxiv_api", {})
        corpus_config["arxiv_api"]["max_results"] = args.max_papers
    if args.page_size is not None:
        corpus_config.setdefault("arxiv_api", {})
        corpus_config["arxiv_api"]["page_size"] = args.page_size
    if args.resume:
        corpus_config.setdefault("arxiv_api", {})
        corpus_config["arxiv_api"]["resume"] = True

    print("[PaperMind] Building corpus")
    print("[PaperMind] Manual monitoring commands:")
    print("  > Get-Content logs\\build_corpus.log -Tail 20")
    print("  > Get-Content data\\intermediate\\build_corpus.state.json")
    print("  > python scripts/show_corpus_stats.py")
    builder = CorpusBuilder.from_config(config)
    builder.build()


if __name__ == "__main__":
    main()
