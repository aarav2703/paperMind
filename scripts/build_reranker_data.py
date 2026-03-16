"""Build hard-negative reranker training data."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from papermind.reranking.dataset import build_reranker_examples
from papermind.reranking.dataset import write_reranker_examples
from papermind.training.reranker import _stratified_split_examples
from papermind.utils.config import load_yaml_config
from papermind.utils.monitoring import StateWriter
from papermind.utils.monitoring import build_run_paths
from papermind.utils.monitoring import get_job_logger
from papermind.utils.monitoring import print_stage_banner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    reranker_config = config.get("reranker", {})
    data_config = reranker_config.get("data", {})
    log_path, state_path = build_run_paths("build_reranker_data")
    logger = get_job_logger("papermind.build_reranker_data", log_path)
    state = StateWriter(state_path)

    print_stage_banner(
        "Building hard-negative reranker data",
        files_changed=["scripts/build_reranker_data.py", "src/papermind/reranking/dataset.py"],
        commands=[
            "python scripts/build_reranker_data.py",
            f"Get-Content {log_path} -Tail 20",
            "python scripts/run_finetuning.py --config configs/training.yaml",
        ],
    )

    examples = build_reranker_examples(
        corpus_path=data_config.get("corpus_path", "data/processed/papers.jsonl"),
        queries_path=data_config.get("queries_path", "eval/queries/reranker_queries.jsonl"),
        qrels_path=data_config.get("qrels_path", "eval/qrels/reranker_qrels.jsonl"),
        negatives_per_query=int(data_config.get("negatives_per_query", 4)),
        bm25_index_path=data_config.get("bm25_index_path", "data/indices/reranker_bm25.pkl"),
        config=config,
        hard_negative_sources=list(data_config.get("hard_negative_sources", ["bm25", "dense", "graph"])),
    )
    train_examples, eval_examples = _stratified_split_examples(examples)
    write_reranker_examples(reranker_config["train_path"], train_examples)
    write_reranker_examples(reranker_config["eval_path"], eval_examples)
    summary = {
        "num_examples": len(examples),
        "num_train_examples": len(train_examples),
        "num_eval_examples": len(eval_examples),
    }
    state.update(**summary, done=True)
    logger.info("Built reranker dataset: %s", summary)
    print(summary)


if __name__ == "__main__":
    main()
