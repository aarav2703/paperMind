"""Helpers for reproducible local performance audits."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from papermind.utils.jsonl import read_jsonl, write_jsonl


def count_jsonl_rows(path: str | Path) -> int:
    """Return the number of JSONL rows in a file if it exists."""
    resolved = Path(path)
    if not resolved.exists():
        return 0
    return len(read_jsonl(resolved))


def write_yaml_config(path: str | Path, config: dict[str, Any]) -> Path:
    """Persist a YAML config for profiling or benchmarking runs."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return resolved


def prepare_retrieval_config(
    base_config: dict[str, Any],
    run_root: str | Path,
    *,
    corpus_limit: int | None = None,
    query_limit: int | None = None,
    modes: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Clone a retrieval config into an isolated workspace under ``run_root``."""
    config = deepcopy(base_config)
    root = Path(run_root)
    data_dir = root / "data"
    index_dir = root / "indices"
    graph_dir = root / "graphs"
    eval_dir = root / "eval"
    stats: dict[str, int] = {}

    corpus_config = config.setdefault("corpus", {})
    source_type = corpus_config.get("source_type", "local_jsonl")
    raw_source = Path(corpus_config.get("raw_path", "data/raw/arxiv_sample.jsonl"))
    raw_target = data_dir / raw_source.name
    if source_type == "local_jsonl" and raw_source.exists():
        raw_rows = read_jsonl(raw_source)
        if corpus_limit is not None:
            raw_rows = raw_rows[:corpus_limit]
        write_jsonl(raw_target, raw_rows)
        corpus_config["raw_path"] = str(raw_target)
        stats["raw_rows"] = len(raw_rows)

    processed_source = Path(corpus_config.get("processed_path", "data/processed/papers.jsonl"))
    processed_target = data_dir / processed_source.name
    valid_paper_ids: set[str] | None = None
    if processed_source.exists():
        processed_rows = read_jsonl(processed_source)
        if corpus_limit is not None:
            processed_rows = processed_rows[:corpus_limit]
        write_jsonl(processed_target, processed_rows)
        corpus_config["processed_path"] = str(processed_target)
        valid_paper_ids = {str(row["paper_id"]) for row in processed_rows}
        stats["processed_rows"] = len(processed_rows)
    else:
        corpus_config["processed_path"] = str(processed_target)

    retrieval_config = config.setdefault("retrieval", {})
    if modes:
        retrieval_config["modes"] = list(modes)
    dense_config = retrieval_config.setdefault("dense", {})
    dense_config["index_path"] = str(index_dir / "dense.index")
    dense_config["metadata_path"] = str(index_dir / "dense_meta.pkl")
    bm25_config = retrieval_config.setdefault("bm25", {})
    bm25_config["index_path"] = str(index_dir / "bm25.pkl")
    graph_config = retrieval_config.setdefault("graph", {})
    graph_config["graph_path"] = str(graph_dir / "paper_graph.pkl")

    evaluation_config = config.setdefault("evaluation", {})
    selected_query_ids: set[str] | None = None
    queries_source = Path(evaluation_config.get("queries_path", "eval/queries/retrieval_queries.jsonl"))
    if queries_source.exists():
        queries_rows = read_jsonl(queries_source)
        if query_limit is not None:
            queries_rows = queries_rows[:query_limit]
        queries_target = eval_dir / queries_source.name
        write_jsonl(queries_target, queries_rows)
        evaluation_config["queries_path"] = str(queries_target)
        selected_query_ids = {str(row["query_id"]) for row in queries_rows}
        stats["queries"] = len(queries_rows)

    qrels_source = Path(evaluation_config.get("qrels_path", "eval/qrels/retrieval_qrels.jsonl"))
    if qrels_source.exists():
        qrels_rows = read_jsonl(qrels_source)
        if selected_query_ids is not None:
            qrels_rows = [row for row in qrels_rows if str(row.get("query_id")) in selected_query_ids]
        if valid_paper_ids is not None:
            qrels_rows = [row for row in qrels_rows if str(row.get("paper_id")) in valid_paper_ids]
        qrels_target = eval_dir / qrels_source.name
        write_jsonl(qrels_target, qrels_rows)
        evaluation_config["qrels_path"] = str(qrels_target)
        stats["qrels"] = len(qrels_rows)

    reranker_queries_source = Path(
        evaluation_config.get("reranker_queries_path", evaluation_config.get("queries_path", "eval/queries/reranker_queries.jsonl"))
    )
    if reranker_queries_source.exists():
        reranker_query_rows = read_jsonl(reranker_queries_source)
        if query_limit is not None:
            reranker_query_rows = reranker_query_rows[:query_limit]
        reranker_queries_target = eval_dir / reranker_queries_source.name
        write_jsonl(reranker_queries_target, reranker_query_rows)
        evaluation_config["reranker_queries_path"] = str(reranker_queries_target)
    else:
        evaluation_config["reranker_queries_path"] = evaluation_config.get("queries_path")

    reranker_qrels_source = Path(
        evaluation_config.get("reranker_qrels_path", evaluation_config.get("qrels_path", "eval/qrels/reranker_qrels.jsonl"))
    )
    if reranker_qrels_source.exists():
        reranker_qrels_rows = read_jsonl(reranker_qrels_source)
        reranker_query_ids = {
            str(row["query_id"])
            for row in read_jsonl(evaluation_config["reranker_queries_path"])
        }
        reranker_qrels_rows = [row for row in reranker_qrels_rows if str(row.get("query_id")) in reranker_query_ids]
        if valid_paper_ids is not None:
            reranker_qrels_rows = [row for row in reranker_qrels_rows if str(row.get("paper_id")) in valid_paper_ids]
        reranker_qrels_target = eval_dir / reranker_qrels_source.name
        write_jsonl(reranker_qrels_target, reranker_qrels_rows)
        evaluation_config["reranker_qrels_path"] = str(reranker_qrels_target)
    else:
        evaluation_config["reranker_qrels_path"] = evaluation_config.get("qrels_path")

    evaluation_config["benchmark_metadata_path"] = str(eval_dir / "retrieval_benchmark_metadata.json")
    evaluation_config["output_csv"] = str(eval_dir / "retrieval_metrics.csv")
    return config, stats


def prepare_training_config(
    base_config: dict[str, Any],
    retrieval_config: dict[str, Any],
    run_root: str | Path,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Clone training config so audit runs do not clobber project artifacts."""
    config = deepcopy(base_config)
    root = Path(run_root)
    data_dir = root / "data"
    train_out_dir = root / "training_outputs"

    config.setdefault("corpus", {})
    config["corpus"]["processed_path"] = retrieval_config.get("corpus", {}).get("processed_path")
    config["retrieval"] = deepcopy(retrieval_config.get("retrieval", {}))

    training_config = config.setdefault("training", {})
    training_config["output_dir"] = str(train_out_dir)

    reranker_config = config.setdefault("reranker", {})
    reranker_config["train_path"] = str(data_dir / "reranker_train.jsonl")
    reranker_config["eval_path"] = str(data_dir / "reranker_eval.jsonl")
    reranker_data = reranker_config.setdefault("data", {})
    reranker_data["corpus_path"] = retrieval_config.get("corpus", {}).get("processed_path")
    reranker_data["queries_path"] = retrieval_config.get("evaluation", {}).get(
        "reranker_queries_path",
        retrieval_config.get("evaluation", {}).get("queries_path"),
    )
    reranker_data["qrels_path"] = retrieval_config.get("evaluation", {}).get(
        "reranker_qrels_path",
        retrieval_config.get("evaluation", {}).get("qrels_path"),
    )
    reranker_data["bm25_index_path"] = str(root / "indices" / "reranker_bm25.pkl")

    generation_config = config.setdefault("generation", {})
    generation_config["train_path"] = str(data_dir / "grounded_qa_train.jsonl")
    generation_config["eval_path"] = str(data_dir / "grounded_qa_eval.jsonl")
    generation_data = generation_config.setdefault("data", {})
    generation_data["corpus_path"] = retrieval_config.get("corpus", {}).get("processed_path")

    stats = {
        "reranker_queries": count_jsonl_rows(reranker_data["queries_path"]),
        "reranker_qrels": count_jsonl_rows(reranker_data["qrels_path"]),
    }
    return config, stats


def prepare_generation_config(
    base_config: dict[str, Any],
    retrieval_config_path: str | Path,
    run_root: str | Path,
    *,
    query_limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Clone generation config into an isolated workspace under ``run_root``."""
    config = deepcopy(base_config)
    root = Path(run_root)
    eval_dir = root / "eval"
    stats: dict[str, int] = {}

    generation_config = config.setdefault("generation", {})
    generation_config["retrieval_config_path"] = str(retrieval_config_path)

    evaluation_config = config.setdefault("evaluation", {})
    inputs_source = Path(evaluation_config.get("inputs_path", "eval/queries/generation_queries_smoke.jsonl"))
    if inputs_source.exists():
        inputs_rows = read_jsonl(inputs_source)
        if query_limit is not None:
            inputs_rows = inputs_rows[:query_limit]
        inputs_target = eval_dir / inputs_source.name
        write_jsonl(inputs_target, inputs_rows)
        evaluation_config["inputs_path"] = str(inputs_target)
        stats["generation_queries"] = len(inputs_rows)

    evaluation_config["outputs_path"] = str(eval_dir / "generation_predictions.jsonl")
    evaluation_config["metrics_csv"] = str(eval_dir / "generation_metrics.csv")
    return config, stats
