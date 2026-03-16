"""Profile major PaperMind pipeline stages without changing their behavior."""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import sys
import traceback
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import _bootstrap  # noqa: F401

from papermind.evaluation.runners import run_generation_benchmark
from papermind.evaluation.runners import run_retrieval_benchmark
from papermind.graph.builder import PaperGraphBuilder
from papermind.graph.traversal import multi_hop_paper_distances
from papermind.ingestion.arxiv import fetch_arxiv_api_records_resumable
from papermind.ingestion.corpus import CorpusBuilder
from papermind.llm.generator import GroundedGenerator
from papermind.processing.entities import extract_entities
from papermind.reranking.cross_encoder import CrossEncoderReranker
from papermind.reranking.dataset import build_reranker_examples
from papermind.retrieval.bm25 import BM25Retriever
from papermind.retrieval.bm25 import _bm25_score
from papermind.retrieval.dense import DenseRetriever
from papermind.retrieval.dense import _search_faiss
from papermind.retrieval.dense import _search_numpy_embeddings
from papermind.retrieval.graph_retrieval import GraphRetriever
from papermind.retrieval.graph_retrieval import _shared_structure_bonus
from papermind.retrieval.hybrid import HybridRetriever
from papermind.retrieval.registry import build_retrievers_from_config
from papermind.training.lora import GenerationFineTuner
from papermind.training.reranker import RerankerFineTuner
from papermind.training.reranker import _stratified_split_examples
from papermind.utils.config import load_yaml_config
from papermind.utils.perf_audit import count_jsonl_rows
from papermind.utils.perf_audit import prepare_generation_config
from papermind.utils.perf_audit import prepare_retrieval_config
from papermind.utils.perf_audit import prepare_training_config
from papermind.utils.perf_audit import write_yaml_config


try:
    from memory_profiler import memory_usage
except Exception:  # pragma: no cover - depends on local env
    memory_usage = None

try:
    from line_profiler import LineProfiler
except Exception:  # pragma: no cover - depends on local env
    LineProfiler = None


@dataclass
class StageResult:
    """Serializable summary for one profiled stage."""

    stage: str
    runtime_seconds: float
    peak_memory_mb: float | None
    memory_backend: str
    runtime_report_path: str
    calls_report_path: str
    line_profile_path: str | None
    line_profile_enabled: bool
    status: str
    notes: list[str]
    metadata: dict[str, Any]
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-config", default="configs/retrieval_dev_1000.yaml")
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--generation-config", default="configs/generation_base_hf_smoke.yaml")
    parser.add_argument(
        "--stages",
        nargs="*",
        default=[
            "build_corpus",
            "build_indices",
            "run_retrieval_eval",
            "build_reranker_data",
            "run_finetuning",
            "run_generation_eval",
        ],
    )
    parser.add_argument("--corpus-limit", type=int, default=None)
    parser.add_argument("--query-limit", type=int, default=50)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--output-dir", default="profiling")
    return parser.parse_args()


def build_pipeline_map() -> str:
    """Return a call-graph level overview of the current pipeline."""
    return """\
ingestion
  scripts/build_corpus.py
  -> papermind.ingestion.corpus.CorpusBuilder.build
  -> papermind.ingestion.arxiv.load_arxiv_records | fetch_arxiv_api_records[_resumable]
  -> papermind.processing.chunking.chunk_text
  -> papermind.utils.jsonl.write_jsonl

index construction
  scripts/build_index.py
  -> papermind.retrieval.registry.build_retrievers_from_config
  -> DenseRetriever.build_index
  -> BM25Retriever.build_index
  -> HybridRetriever.build_index
    -> DenseRetriever.build_index
    -> BM25Retriever.build_index
  -> GraphRetriever.build_index
    -> BM25Retriever.build_index
    -> PaperGraphBuilder.build
  -> GraphHybridFusionRetriever.build_index
    -> GraphRetriever.build_index
    -> HybridRetriever.build_index

benchmark generation
  scripts/build_eval_queries.py
  -> RetrievalBenchmarkBuilder.build
  -> _build_self_queries / _build_citation_queries / _build_semantic_queries
  -> papermind.processing.entities.extract_entities

retrieval evaluation
  scripts/run_retrieval_eval.py
  -> papermind.evaluation.runners.run_retrieval_benchmark
  -> build_retrievers_from_config
  -> retriever.build_index
  -> retriever.retrieve
  -> retrieval_metrics.{recall_at_k,mrr,ndcg_at_k}

reranker dataset mining
  scripts/build_reranker_data.py
  -> papermind.reranking.dataset.build_reranker_examples
  -> build_retrievers_from_config
  -> retriever.build_index
  -> _mine_hard_negatives
  -> _stratified_split_examples

reranker training
  scripts/run_finetuning.py
  -> papermind.training.reranker.RerankerFineTuner.train
  -> _prepare_datasets (optional)
  -> build_reranker_examples
  -> _train_local_model | _train_transformer_model

SFT data generation
  scripts/build_sft_data.py
  -> papermind.training.generation_data.build_instruction_sft_examples
  -> _single_paper_examples
  -> _compare_examples

LoRA / QLoRA training
  scripts/run_finetuning.py
  -> papermind.training.lora.GenerationFineTuner.train
  -> _prepare_datasets
  -> build_instruction_sft_examples | build_grounded_qa_examples
  -> _load_model_and_tokenizer
  -> _tokenize_examples
  -> _apply_peft
  -> _build_trainer

generation evaluation
  scripts/run_generation_eval.py
  -> papermind.evaluation.runners.run_generation_benchmark
  -> load_yaml_config(retrieval_config_path)
  -> build_retrievers_from_config
  -> retriever.build_index
  -> GroundedGenerator.generate
"""


def collect_complexity_estimates() -> list[dict[str, str]]:
    """Return hand-audited asymptotic estimates for major stages."""
    return [
        {"stage": "corpus building", "complexity": "O(N)", "reason": "single pass over raw records plus chunking and JSONL serialization"},
        {"stage": "embedding generation", "complexity": "O(N * E)", "reason": "encoder forward pass over all documents; E is model inference cost per batch"},
        {"stage": "BM25 indexing", "complexity": "O(N * L)", "reason": "tokenization and term-frequency accumulation over each document length L"},
        {"stage": "graph construction", "complexity": "O(N * H)", "reason": "single pass over records with heuristic entity extraction H per record"},
        {"stage": "retrieval evaluation", "complexity": "O(Q * N log N)", "reason": "BM25 does full-corpus Python scoring and full sorts per query; dense path also adds per-query model/index reloads"},
        {"stage": "dataset mining", "complexity": "O(Q * R)", "reason": "hard negatives call multiple retrievers per query; current R includes repeated dense/graph costs"},
        {"stage": "generation SFT compare mining", "complexity": "O(N^2)", "reason": "pairwise nested scan in _compare_examples over the corpus"},
        {"stage": "graph retrieval expansion", "complexity": "O(Q * (V + E + C*S))", "reason": "to_undirected plus repeated neighbor-set intersections for candidates C and seeds S per query"},
    ]


def collect_static_findings() -> list[dict[str, Any]]:
    """Return deterministic bottleneck checks based on current source patterns."""
    return [
        {
            "check": "Repeated model loading",
            "status": "resolved",
            "severity": "info",
            "evidence": [
                "src/papermind/retrieval/workspace.py:get_dense_backend caches SentenceTransformer on the shared workspace",
                "src/papermind/retrieval/workspace.py:dense_search_batch reuses the cached backend for all queries in the run",
            ],
            "impact": "Embedding models now load once per process instead of once per query.",
        },
        {
            "check": "Non-batched embedding calls",
            "status": "resolved_for_dense_eval",
            "severity": "info",
            "evidence": [
                "src/papermind/retrieval/workspace.py:_SentenceTransformerBackend.encode batches corpus texts",
                "src/papermind/evaluation/runners.py:run_retrieval_benchmark calls retriever.retrieve_batch where available",
            ],
            "impact": "Dense query encoding is now batched during retrieval evaluation for dense-aware retrievers.",
        },
        {
            "check": "Graph traversal inefficiency",
            "status": "partially_resolved",
            "severity": "moderate",
            "evidence": [
                "src/papermind/retrieval/workspace.py:get_undirected_graph caches a shared undirected view",
                "src/papermind/retrieval/workspace.py:get_neighbor_map precomputes adjacency sets once",
                "src/papermind/retrieval/graph_retrieval.py:_shared_structure_bonus now consumes the cached neighbor map",
            ],
            "impact": "The main graph-copy overhead is gone, but shortest-path traversal still runs per query.",
        },
        {
            "check": "Slow BM25 tokenization / scoring",
            "status": "still_detected",
            "severity": "high",
            "evidence": [
                "src/papermind/retrieval/workspace.py:bm25_search still scores every document in Python and sorts per query",
            ],
            "impact": "Tokenization is cached, but query-time scoring remains a Python full-corpus scan and becomes expensive at 6k queries.",
        },
        {
            "check": "Repeated disk IO",
            "status": "partially_resolved",
            "severity": "moderate",
            "evidence": [
                "src/papermind/retrieval/workspace.py:get_dense_payload loads the FAISS index once",
                "src/papermind/ingestion/arxiv.py:fetch_arxiv_api_records_resumable rewrites the full parquet snapshot on every fetched page",
            ],
            "impact": "Dense query-time disk reads are eliminated, but resumable ingestion still rewrites parquet snapshots per page.",
        },
        {
            "check": "Inefficient pandas operations",
            "status": "not_detected",
            "severity": "info",
            "evidence": [
                "No row-wise pandas apply/iterrows hotspot found in the main pipeline modules",
            ],
            "impact": "Pandas itself is not the primary bottleneck in the current codebase.",
        },
        {
            "check": "Excessive Python loops",
            "status": "still_detected",
            "severity": "high",
            "evidence": [
                "src/papermind/retrieval/workspace.py:bm25_search loops over the full document set for every query",
                "src/papermind/training/generation_data.py:_compare_examples uses a nested pairwise scan over records",
            ],
            "impact": "Large corpus-level loops stay in Python and do not use vectorized or library-optimized retrieval primitives.",
        },
        {
            "check": "FAISS misuse",
            "status": "resolved",
            "severity": "info",
            "evidence": [
                "src/papermind/retrieval/workspace.py:get_dense_payload loads FAISS once and caches it",
                "build_index calls are now artifact checks that reuse persisted assets if they match the corpus",
            ],
            "impact": "FAISS is now used as a once-loaded in-memory index during each run.",
        },
        {
            "check": "Duplicate corpus passes",
            "status": "largely_resolved",
            "severity": "moderate",
            "evidence": [
                "src/papermind/retrieval/workspace.py:get_documents caches the corpus per process",
                "src/papermind/retrieval/registry.py passes one shared workspace to all retrievers",
                "src/papermind/reranking/dataset.py reuses the shared workspace for corpus and retrieval assets",
            ],
            "impact": "Retrieval, reranker mining, and generation evaluation now share the same in-process corpus and asset cache.",
        },
        {
            "check": "Graph construction complexity",
            "status": "reduced",
            "severity": "info",
            "evidence": [
                "Graph artifacts are reused after the first build and validated against corpus metadata",
            ],
            "impact": "Graph building remains roughly linear when needed, but repeated rebuilds are eliminated for matching artifacts.",
        },
    ]


def stage_targets() -> dict[str, list[Any]]:
    """Map stages to optional line_profiler targets."""
    return {
        "build_corpus": [CorpusBuilder.build, fetch_arxiv_api_records_resumable],
        "build_indices": [
            DenseRetriever.build_index,
            BM25Retriever.build_index,
            HybridRetriever.build_index,
            GraphRetriever.build_index,
            PaperGraphBuilder.add_paper,
            extract_entities,
        ],
        "run_retrieval_eval": [
            run_retrieval_benchmark,
            DenseRetriever.retrieve,
            BM25Retriever.retrieve,
            GraphRetriever.retrieve,
            multi_hop_paper_distances,
            _shared_structure_bonus,
            _search_faiss,
            _search_numpy_embeddings,
            _bm25_score,
        ],
        "build_reranker_data": [
            build_reranker_examples,
            DenseRetriever.retrieve,
            BM25Retriever.retrieve,
            GraphRetriever.retrieve,
            multi_hop_paper_distances,
            _shared_structure_bonus,
        ],
        "run_finetuning": [
            RerankerFineTuner.train,
            GenerationFineTuner.train,
            build_reranker_examples,
            _stratified_split_examples,
        ],
        "run_generation_eval": [
            run_generation_benchmark,
            GroundedGenerator.generate,
            DenseRetriever.retrieve,
            BM25Retriever.retrieve,
            GraphRetriever.retrieve,
            CrossEncoderReranker.rerank,
        ],
    }


def build_stage_functions(
    retrieval_config: dict[str, Any],
    training_config: dict[str, Any],
    generation_config: dict[str, Any],
) -> dict[str, Any]:
    """Return zero-argument callables for each high-level stage."""

    def build_corpus_stage() -> dict[str, Any]:
        builder = CorpusBuilder.from_config(retrieval_config)
        builder.build()
        return {
            "processed_rows": count_jsonl_rows(retrieval_config["corpus"]["processed_path"]),
            "processed_path": retrieval_config["corpus"]["processed_path"],
        }

    def build_indices_stage() -> dict[str, Any]:
        retrievers = build_retrievers_from_config(retrieval_config)
        built_modes: list[str] = []
        for mode, retriever in retrievers.items():
            retriever.build_index()
            built_modes.append(mode)
        return {"modes": built_modes, "num_modes": len(built_modes)}

    def run_retrieval_eval_stage() -> dict[str, Any]:
        run_retrieval_benchmark(retrieval_config)
        return {
            "output_csv": retrieval_config["evaluation"]["output_csv"],
            "queries": count_jsonl_rows(retrieval_config["evaluation"]["queries_path"]),
        }

    def build_reranker_data_stage() -> dict[str, Any]:
        reranker_config = training_config.get("reranker", {})
        data_config = reranker_config.get("data", {})
        examples = build_reranker_examples(
            corpus_path=data_config.get("corpus_path", training_config.get("corpus", {}).get("processed_path")),
            queries_path=data_config.get("queries_path"),
            qrels_path=data_config.get("qrels_path"),
            negatives_per_query=int(data_config.get("negatives_per_query", 4)),
            bm25_index_path=data_config.get("bm25_index_path"),
            config=training_config,
            hard_negative_sources=list(data_config.get("hard_negative_sources", ["bm25", "dense", "graph"])),
        )
        train_examples, eval_examples = _stratified_split_examples(examples)
        from papermind.reranking.dataset import write_reranker_examples

        write_reranker_examples(reranker_config["train_path"], train_examples)
        write_reranker_examples(reranker_config["eval_path"], eval_examples)
        return {
            "examples": len(examples),
            "train_examples": len(train_examples),
            "eval_examples": len(eval_examples),
        }

    def run_finetuning_stage() -> dict[str, Any]:
        mode = training_config.get("training", {}).get("mode", "reranker")
        if mode == "reranker":
            trainer = RerankerFineTuner(training_config)
        else:
            trainer = GenerationFineTuner(training_config)
        trainer.train()
        return {
            "mode": mode,
            "output_dir": training_config.get("training", {}).get("output_dir"),
        }

    def run_generation_eval_stage() -> dict[str, Any]:
        run_generation_benchmark(generation_config)
        return {
            "metrics_csv": generation_config["evaluation"]["metrics_csv"],
            "inputs": count_jsonl_rows(generation_config["evaluation"]["inputs_path"]),
        }

    return {
        "build_corpus": build_corpus_stage,
        "build_indices": build_indices_stage,
        "run_retrieval_eval": run_retrieval_eval_stage,
        "build_reranker_data": build_reranker_data_stage,
        "run_finetuning": run_finetuning_stage,
        "run_generation_eval": run_generation_eval_stage,
    }


def format_stats(profiler: cProfile.Profile, sort_key: str, limit: int) -> str:
    """Render a stats report for one sorting key."""
    buffer = io.StringIO()
    stats = pstats.Stats(profiler, stream=buffer)
    stats.strip_dirs()
    stats.sort_stats(sort_key)
    stats.print_stats(limit)
    return buffer.getvalue()


def profile_stage(stage: str, func: Any, output_dir: Path, targets: list[Any]) -> StageResult:
    """Profile one stage and persist cProfile / line_profiler artifacts."""
    notes: list[str] = []
    runtime_path = output_dir / f"{stage}_top_runtime.txt"
    calls_path = output_dir / f"{stage}_top_calls.txt"
    line_path: Path | None = output_dir / f"{stage}_line_profile.txt"

    line_profiler = None
    profiled_callable = func
    if LineProfiler is not None and targets:
        line_profiler = LineProfiler()
        for target in targets:
            try:
                line_profiler.add_function(target)
            except Exception:
                continue
        profiled_callable = line_profiler(func)
    else:
        notes.append("line_profiler unavailable; install line_profiler to enable per-line output")
        line_path = None

    def runner() -> dict[str, Any]:
        profiler = cProfile.Profile()
        started = perf_counter()
        profiler.enable()
        try:
            metadata = profiled_callable()
        finally:
            profiler.disable()
        elapsed = perf_counter() - started
        return {
            "metadata": metadata,
            "elapsed": elapsed,
            "profiler": profiler,
        }

    result_payload: dict[str, Any]
    peak_memory_mb: float | None = None
    memory_backend = "tracemalloc_unavailable"

    if memory_usage is not None:
        memory_backend = "memory_profiler"
        mem_samples, result_payload = memory_usage(  # type: ignore[misc]
            (runner, (), {}),
            include_children=True,
            interval=0.1,
            retval=True,
        )
        if mem_samples:
            peak_memory_mb = float(max(mem_samples))
    else:
        result_payload = runner()
        notes.append("memory_profiler unavailable; install memory_profiler to capture sampled RSS")

    profiler = result_payload["profiler"]
    runtime_path.write_text(format_stats(profiler, sort_key="cumulative", limit=30), encoding="utf-8")
    calls_path.write_text(format_stats(profiler, sort_key="calls", limit=30), encoding="utf-8")

    if line_profiler is not None and line_path is not None:
        buffer = io.StringIO()
        line_profiler.print_stats(stream=buffer)
        line_path.write_text(buffer.getvalue(), encoding="utf-8")

    return StageResult(
        stage=stage,
        runtime_seconds=float(result_payload["elapsed"]),
        peak_memory_mb=peak_memory_mb,
        memory_backend=memory_backend,
        runtime_report_path=str(runtime_path),
        calls_report_path=str(calls_path),
        line_profile_path=str(line_path) if line_path is not None else None,
        line_profile_enabled=line_profiler is not None,
        status="ok",
        notes=notes,
        metadata=dict(result_payload["metadata"]),
    )


def run_stage(stage: str, func: Any, output_dir: Path, targets: list[Any]) -> StageResult:
    """Profile a stage and convert failures into structured results."""
    try:
        return profile_stage(stage, func, output_dir, targets)
    except Exception as exc:  # pragma: no cover - exercised in real runs
        error_path = output_dir / f"{stage}_error.txt"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        return StageResult(
            stage=stage,
            runtime_seconds=0.0,
            peak_memory_mb=None,
            memory_backend="error",
            runtime_report_path="",
            calls_report_path="",
            line_profile_path=None,
            line_profile_enabled=False,
            status="error",
            notes=[f"stack trace written to {error_path}"],
            metadata={},
            error=f"{type(exc).__name__}: {exc}",
        )


def write_summary(
    output_dir: Path,
    stage_results: list[StageResult],
    retrieval_stats: dict[str, int],
    training_stats: dict[str, int],
    generation_stats: dict[str, int],
) -> None:
    """Persist the overall profiling summary and supporting audit metadata."""
    total_runtime = sum(result.runtime_seconds for result in stage_results if result.status == "ok")
    stage_breakdown = []
    for result in stage_results:
        percent_total = (100.0 * result.runtime_seconds / total_runtime) if total_runtime > 0 and result.status == "ok" else 0.0
        stage_breakdown.append(
            {
                "stage": result.stage,
                "runtime_seconds": result.runtime_seconds,
                "percent_total": round(percent_total, 2),
                "peak_memory_mb": result.peak_memory_mb,
                "status": result.status,
                "notes": result.notes,
                "metadata": result.metadata,
                "error": result.error,
            }
        )

    summary = {
        "generated_at": datetime.now().isoformat(),
        "python": sys.version,
        "pipeline_map": build_pipeline_map(),
        "complexity_estimates": collect_complexity_estimates(),
        "static_findings": collect_static_findings(),
        "input_sizes": {
            "retrieval": retrieval_stats,
            "training": training_stats,
            "generation": generation_stats,
        },
        "stage_breakdown": stage_breakdown,
    }
    (output_dir / "pipeline_map.md").write_text(build_pipeline_map(), encoding="utf-8")
    (output_dir / "complexity_estimates.json").write_text(json.dumps(collect_complexity_estimates(), indent=2), encoding="utf-8")
    (output_dir / "static_findings.json").write_text(json.dumps(collect_static_findings(), indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    retrieval_config, retrieval_stats = prepare_retrieval_config(
        load_yaml_config(args.retrieval_config),
        output_dir / "retrieval_workspace",
        corpus_limit=args.corpus_limit,
        query_limit=args.query_limit,
        modes=args.modes,
    )
    retrieval_config_path = write_yaml_config(output_dir / "retrieval_profile.yaml", retrieval_config)

    training_config, training_stats = prepare_training_config(
        load_yaml_config(args.training_config),
        retrieval_config,
        output_dir / "training_workspace",
    )
    training_config_path = write_yaml_config(output_dir / "training_profile.yaml", training_config)

    generation_config, generation_stats = prepare_generation_config(
        load_yaml_config(args.generation_config),
        retrieval_config_path,
        output_dir / "generation_workspace",
        query_limit=args.query_limit,
    )
    generation_config_path = write_yaml_config(output_dir / "generation_profile.yaml", generation_config)

    stage_functions = build_stage_functions(retrieval_config, training_config, generation_config)
    targets_by_stage = stage_targets()

    print(f"[PaperMind] Profiling outputs will be written to {output_dir}")
    print(f"[PaperMind] retrieval_config={retrieval_config_path}")
    print(f"[PaperMind] training_config={training_config_path}")
    print(f"[PaperMind] generation_config={generation_config_path}")

    stage_results: list[StageResult] = []
    for stage in args.stages:
        if stage not in stage_functions:
            print(f"[PaperMind] Skipping unknown stage={stage}")
            continue
        print(f"[PaperMind] Profiling stage={stage}")
        result = run_stage(stage, stage_functions[stage], output_dir, targets_by_stage.get(stage, []))
        stage_results.append(result)
        if result.status == "ok":
            peak = f"{result.peak_memory_mb:.2f} MB" if result.peak_memory_mb is not None else "n/a"
            print(f"[PaperMind] stage={stage} runtime={result.runtime_seconds:.2f}s peak_memory={peak}")
        else:
            print(f"[PaperMind] stage={stage} failed: {result.error}")

    write_summary(output_dir, stage_results, retrieval_stats, training_stats, generation_stats)
    (output_dir / "stage_results.json").write_text(
        json.dumps([asdict(result) for result in stage_results], indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
