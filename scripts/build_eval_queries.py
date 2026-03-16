"""Build weakly supervised retrieval benchmark queries and qrels."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from papermind.evaluation.query_builder import RetrievalBenchmarkBuilder
from papermind.utils.config import load_yaml_config
from papermind.utils.monitoring import StateWriter
from papermind.utils.monitoring import build_run_paths
from papermind.utils.monitoring import get_job_logger
from papermind.utils.monitoring import print_stage_banner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    log_path, state_path = build_run_paths("build_eval_queries")
    logger = get_job_logger("papermind.build_eval_queries", log_path)
    state = StateWriter(state_path)

    print_stage_banner(
        "Building weakly supervised retrieval benchmarks",
        files_changed=["scripts/build_eval_queries.py", "src/papermind/evaluation/query_builder.py"],
        commands=[
            "python scripts/build_eval_queries.py",
            f"Get-Content {log_path} -Tail 20",
            "python scripts/show_eval_stats.py",
        ],
    )

    query_builder_config = config.get("evaluation", {}).get("query_builder", {})
    builder = RetrievalBenchmarkBuilder(
        corpus_path=config.get("corpus", {}).get("processed_path", "data/processed/papers.jsonl"),
        queries_path=config.get("evaluation", {}).get("queries_path", "eval/queries/retrieval_queries.jsonl"),
        qrels_path=config.get("evaluation", {}).get("qrels_path", "eval/qrels/retrieval_qrels.jsonl"),
        metadata_path=config.get("evaluation", {}).get("benchmark_metadata_path", "eval/outputs/retrieval_benchmark_metadata.json"),
        seed=int(config.get("project", {}).get("seed", 42)),
        max_lexical_queries=int(
            query_builder_config.get(
                "max_lexical_queries",
                query_builder_config.get("max_self_queries", 3000),
            )
        ),
        max_author_queries=int(query_builder_config.get("max_author_queries", 0)),
        max_method_queries=int(query_builder_config.get("max_method_queries", 0)),
        max_concept_queries=int(
            query_builder_config.get(
                "max_concept_queries",
                query_builder_config.get("max_semantic_queries", 3000),
            )
        ),
        max_method_concept_queries=int(query_builder_config.get("max_method_concept_queries", 0)),
        max_category_queries=int(query_builder_config.get("max_category_queries", 0)),
    )
    summary = builder.build()
    from shutil import copyfile

    copyfile(
        config.get("evaluation", {}).get("queries_path", "eval/queries/retrieval_queries.jsonl"),
        config.get("evaluation", {}).get("reranker_queries_path", "eval/queries/reranker_queries.jsonl"),
    )
    copyfile(
        config.get("evaluation", {}).get("qrels_path", "eval/qrels/retrieval_qrels.jsonl"),
        config.get("evaluation", {}).get("reranker_qrels_path", "eval/qrels/reranker_qrels.jsonl"),
    )
    state.update(**summary, done=True)
    logger.info("Built retrieval benchmark data: %s", summary)
    print(summary)


if __name__ == "__main__":
    main()
