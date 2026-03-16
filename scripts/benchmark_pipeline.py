"""Lightweight benchmarks for major PaperMind pipeline operations."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

import _bootstrap  # noqa: F401

from papermind.ingestion.corpus import CorpusBuilder
from papermind.reranking.cross_encoder import CrossEncoderReranker
from papermind.retrieval.bm25 import BM25Retriever
from papermind.retrieval.dense import DenseRetriever
from papermind.retrieval.dense import _document_text
from papermind.retrieval.dense import _load_sentence_transformer_backend
from papermind.retrieval.registry import build_retrievers_from_config
from papermind.utils.config import load_yaml_config
from papermind.utils.jsonl import read_jsonl
from papermind.utils.perf_audit import prepare_generation_config
from papermind.utils.perf_audit import prepare_retrieval_config
from papermind.utils.perf_audit import prepare_training_config
from papermind.utils.perf_audit import write_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-config", default="configs/retrieval_dev_1000.yaml")
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--generation-config", default="configs/generation_base_hf_smoke.yaml")
    parser.add_argument("--output-dir", default="profiling")
    parser.add_argument("--corpus-limit", type=int, default=None)
    parser.add_argument("--query-limit", type=int, default=25)
    parser.add_argument("--embedding-docs", type=int, default=1000)
    parser.add_argument("--retrieval-mode", default="graph_hybrid")
    parser.add_argument("--reranker-candidates", type=int, default=20)
    return parser.parse_args()


def measure_corpus_build(config: dict) -> tuple[float, int]:
    started = perf_counter()
    CorpusBuilder.from_config(config).build()
    elapsed = perf_counter() - started
    docs = len(read_jsonl(config["corpus"]["processed_path"]))
    return elapsed, docs


def measure_embedding_time(config: dict, docs_to_encode: int) -> tuple[float | None, int, str]:
    retriever = DenseRetriever(config)
    documents = read_jsonl(config["corpus"]["processed_path"])
    texts = [_document_text(document) for document in documents[:docs_to_encode]]
    backend = _load_sentence_transformer_backend(
        retriever.encoder_name,
        device=retriever.device,
        batch_size=retriever.batch_size,
        local_files_only=retriever.local_files_only,
    )
    if backend is None:
        return None, len(texts), "dense backend unavailable"
    started = perf_counter()
    backend.encode(texts, show_progress=False)
    elapsed = perf_counter() - started
    return elapsed, len(texts), f"encoder={retriever.encoder_name}"


def measure_retrieval_latency(config: dict, mode: str, query_limit: int) -> tuple[float, int, str]:
    config = dict(config)
    config.setdefault("retrieval", {})
    config["retrieval"]["modes"] = [mode]
    retriever = build_retrievers_from_config(config)[mode]
    retriever.build_index()
    queries = read_jsonl(config["evaluation"]["queries_path"])[:query_limit]
    durations: list[float] = []
    for row in queries:
        started = perf_counter()
        retriever.retrieve(row["query"], top_k=int(config.get("retrieval", {}).get("top_k", 10)))
        durations.append(perf_counter() - started)
    return mean(durations) if durations else 0.0, len(queries), f"mode={mode}"


def measure_reranker_latency(training_config: dict, retrieval_config: dict, query_limit: int, candidate_count: int) -> tuple[float, int, str]:
    retrieval_reranker = retrieval_config.get("retrieval", {}).get("reranker", {})
    reranker = CrossEncoderReranker(
        model_name=retrieval_reranker.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        backend=retrieval_reranker.get("backend", "auto"),
        model_path=retrieval_reranker.get("model_path"),
    )
    seed_retriever = BM25Retriever(retrieval_config)
    seed_retriever.build_index()
    queries = read_jsonl(retrieval_config["evaluation"]["queries_path"])[:query_limit]
    pair_count = 0
    durations: list[float] = []
    for row in queries:
        candidates = seed_retriever.retrieve(row["query"], top_k=candidate_count)
        started = perf_counter()
        reranker.rerank(row["query"], candidates)
        durations.append(perf_counter() - started)
        pair_count += len(candidates)
    return mean(durations) if durations else 0.0, pair_count, "reranker_inference"


def render_table(rows: list[tuple[str, float, str]]) -> str:
    header = "Stage | Time | Throughput"
    separator = "--- | ---: | ---:"
    body = [f"{stage} | {elapsed:.4f}s | {throughput}" for stage, elapsed, throughput in rows]
    return "\n".join([header, separator, *body])


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"benchmark_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    retrieval_config, _ = prepare_retrieval_config(
        load_yaml_config(args.retrieval_config),
        output_dir / "retrieval_workspace",
        corpus_limit=args.corpus_limit,
        query_limit=args.query_limit,
    )
    retrieval_config_path = write_yaml_config(output_dir / "retrieval_benchmark.yaml", retrieval_config)
    training_config, _ = prepare_training_config(
        load_yaml_config(args.training_config),
        retrieval_config,
        output_dir / "training_workspace",
    )
    write_yaml_config(output_dir / "training_benchmark.yaml", training_config)
    generation_config, _ = prepare_generation_config(
        load_yaml_config(args.generation_config),
        retrieval_config_path,
        output_dir / "generation_workspace",
        query_limit=args.query_limit,
    )
    write_yaml_config(output_dir / "generation_benchmark.yaml", generation_config)

    rows: list[tuple[str, float, str]] = []

    corpus_time, corpus_docs = measure_corpus_build(retrieval_config)
    corpus_rate = (corpus_docs / corpus_time) if corpus_time > 0 else 0.0
    rows.append(("corpus_build", corpus_time, f"{corpus_rate:.2f} docs/s"))

    embedding_time, embedding_docs, embedding_note = measure_embedding_time(retrieval_config, args.embedding_docs)
    if embedding_time is None:
        rows.append(("embedding_per_1000_docs", 0.0, embedding_note))
    else:
        embedding_rate = (embedding_docs / embedding_time) if embedding_time > 0 else 0.0
        rows.append(("embedding_per_1000_docs", embedding_time, f"{embedding_rate:.2f} docs/s ({embedding_note})"))

    retrieval_latency, query_count, retrieval_note = measure_retrieval_latency(
        retrieval_config,
        args.retrieval_mode,
        args.query_limit,
    )
    retrieval_rate = (1.0 / retrieval_latency) if retrieval_latency > 0 else 0.0
    rows.append(("retrieval_latency", retrieval_latency, f"{retrieval_rate:.2f} queries/s ({retrieval_note}, n={query_count})"))

    reranker_latency, pair_count, reranker_note = measure_reranker_latency(
        training_config,
        retrieval_config,
        args.query_limit,
        args.reranker_candidates,
    )
    reranker_rate = (pair_count / (reranker_latency * max(args.query_limit, 1))) if reranker_latency > 0 else 0.0
    rows.append(("reranker_inference_latency", reranker_latency, f"{reranker_rate:.2f} pairs/s ({reranker_note})"))

    table = render_table(rows)
    print(table)
    (output_dir / "benchmark.md").write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
