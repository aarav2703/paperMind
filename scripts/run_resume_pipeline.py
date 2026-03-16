"""Run the resume-grade PaperMind benchmark pipeline in one command."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import _bootstrap  # noqa: F401

from papermind.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["baseline", "smoke"], default="baseline")
    parser.add_argument("--output-root", default="stage_runs")
    parser.add_argument("--with-generation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    stage_root = repo_root / args.output_root / args.preset
    timings: list[dict[str, Any]] = []

    prepare_args = [
        sys.executable,
        str(repo_root / "scripts" / "prepare_staged_run.py"),
        "--preset",
        args.preset,
        "--output-root",
        args.output_root,
    ]
    timings.append(_run_step("Prepare staged workspace", prepare_args, repo_root))

    stage_summary = json.loads((stage_root / "stage_summary.json").read_text(encoding="utf-8"))
    retrieval_config_path = repo_root / Path(stage_summary["configs"]["retrieval"])
    training_config_path = repo_root / Path(stage_summary["configs"]["training"])
    generation_config_path = repo_root / Path(stage_summary["configs"]["generation"])

    retrieval_config = load_yaml_config(str(retrieval_config_path))
    base_modes = list(retrieval_config.get("retrieval", {}).get("modes", []))
    reranked_modes = list(stage_summary["preset"].get("reranked_eval_modes", []))

    pipeline_steps = [
        (
            "Build corpus",
            [sys.executable, str(repo_root / "scripts" / "build_corpus.py"), "--config", str(retrieval_config_path)],
        ),
        (
            "Build evaluation queries",
            [
                sys.executable,
                str(repo_root / "scripts" / "build_eval_queries.py"),
                "--config",
                str(retrieval_config_path),
            ],
        ),
        (
            "Build retrieval indices",
            [sys.executable, str(repo_root / "scripts" / "build_index.py"), "--config", str(retrieval_config_path)],
        ),
        (
            "Run base retrieval leaderboard",
            [
                sys.executable,
                str(repo_root / "scripts" / "run_retrieval_leaderboard.py"),
                "--config",
                str(retrieval_config_path),
                "--modes",
                *base_modes,
            ],
        ),
        (
            "Build reranker training data",
            [
                sys.executable,
                str(repo_root / "scripts" / "build_reranker_data.py"),
                "--config",
                str(training_config_path),
            ],
        ),
        (
            "Train local reranker",
            [sys.executable, str(repo_root / "scripts" / "run_finetuning.py"), "--config", str(training_config_path)],
        ),
        (
            "Run reranked retrieval leaderboard",
            [
                sys.executable,
                str(repo_root / "scripts" / "run_retrieval_leaderboard.py"),
                "--config",
                str(retrieval_config_path),
                "--modes",
                *reranked_modes,
            ],
        ),
    ]

    if args.with_generation:
        pipeline_steps.append(
            (
                "Run local generation evaluation",
                [
                    sys.executable,
                    str(repo_root / "scripts" / "run_generation_eval.py"),
                    "--config",
                    str(generation_config_path),
                ],
            )
        )

    for stage_name, command in pipeline_steps:
        timings.append(_run_step(stage_name, command, repo_root))

    summary = _build_summary(stage_root, args.with_generation, timings)
    _write_summary_files(stage_root, summary)

    print("")
    print("[PaperMind] Resume pipeline complete")
    print(f"[PaperMind] Summary markdown: {stage_root / 'RESUME_RUN_SUMMARY.md'}")
    print(f"[PaperMind] Summary json:     {stage_root / 'resume_run_summary.json'}")


def _run_step(stage_name: str, command: list[str], workdir: Path) -> dict[str, Any]:
    print(f"[PaperMind] >>> {stage_name}")
    print(f"[PaperMind]     {' '.join(command)}")
    started_at = perf_counter()
    subprocess.run(command, cwd=workdir, check=True)
    duration_seconds = perf_counter() - started_at
    print(f"[PaperMind] <<< {stage_name} ({duration_seconds:.1f}s)")
    return {
        "stage": stage_name,
        "command": command,
        "duration_seconds": round(duration_seconds, 2),
    }


def _build_summary(stage_root: Path, with_generation: bool, timings: list[dict[str, Any]]) -> dict[str, Any]:
    eval_dir = stage_root / "eval"
    training_dir = stage_root / "training_outputs"
    leaderboard_rows = _read_csv_rows(eval_dir / "retrieval_leaderboard.csv")
    benchmark_metadata = json.loads((eval_dir / "retrieval_benchmark_metadata.json").read_text(encoding="utf-8"))
    qrels_path = next(eval_dir.glob("retrieval_qrels_*.jsonl"))
    reranker_metrics_path = training_dir / "reranker_metrics.json"
    reranker_metrics = (
        json.loads(reranker_metrics_path.read_text(encoding="utf-8"))
        if reranker_metrics_path.exists()
        else None
    )

    total_queries = sum(item["num_queries"] for item in benchmark_metadata["query_types"].values())
    total_qrels = _count_lines(qrels_path)
    best_at_10 = _best_overall_row(leaderboard_rows, k=10)
    best_base_at_10 = _best_overall_row(
        [row for row in leaderboard_rows if not row["mode"].endswith("_reranked")],
        k=10,
    )

    summary: dict[str, Any] = {
        "stage_root": str(stage_root),
        "benchmark": {
            "corpus_size": benchmark_metadata["corpus_size"],
            "query_count": total_queries,
            "qrel_count": total_qrels,
            "query_types": benchmark_metadata["query_types"],
        },
        "best_base_at_10": best_base_at_10,
        "best_overall_at_10": best_at_10,
        "reranker_metrics": reranker_metrics,
        "timings": timings,
        "artifacts": {
            "leaderboard_markdown": str(eval_dir / "retrieval_leaderboard.md"),
            "leaderboard_csv": str(eval_dir / "retrieval_leaderboard.csv"),
            "leaderboard_by_type_csv": str(eval_dir / "retrieval_leaderboard_by_type.csv"),
        },
    }

    if with_generation:
        generation_metrics_path = eval_dir / "generation_metrics.csv"
        if generation_metrics_path.exists():
            summary["generation_metrics"] = _read_csv_rows(generation_metrics_path)

    return summary


def _write_summary_files(stage_root: Path, summary: dict[str, Any]) -> None:
    summary_json_path = stage_root / "resume_run_summary.json"
    summary_md_path = stage_root / "RESUME_RUN_SUMMARY.md"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary_md_path.write_text(_render_summary_markdown(summary), encoding="utf-8")


def _render_summary_markdown(summary: dict[str, Any]) -> str:
    benchmark = summary["benchmark"]
    best_base = summary["best_base_at_10"]
    best_overall = summary["best_overall_at_10"]
    reranker_metrics = summary.get("reranker_metrics")

    lines = [
        "# Resume Run Summary",
        "",
        "## Benchmark Shape",
        "",
        f"- Corpus size: `{benchmark['corpus_size']}` papers",
        f"- Query count: `{benchmark['query_count']}`",
        f"- Qrel count: `{benchmark['qrel_count']}`",
        f"- Query families: {', '.join(sorted(benchmark['query_types']))}",
        "",
        "## Best Results @10",
        "",
        (
            f"- Best base retriever: `{best_base['mode']}` "
            f"(Recall@10 `{best_base['recall_at_k']:.4f}`, "
            f"MRR `{best_base['mrr']:.4f}`, nDCG@10 `{best_base['ndcg_at_k']:.4f}`)"
        ),
        (
            f"- Best overall system: `{best_overall['mode']}` "
            f"(Recall@10 `{best_overall['recall_at_k']:.4f}`, "
            f"MRR `{best_overall['mrr']:.4f}`, nDCG@10 `{best_overall['ndcg_at_k']:.4f}`)"
        ),
        "",
    ]

    if reranker_metrics:
        lines.extend(
            [
                "## Reranker Snapshot",
                "",
                f"- Eval examples: `{reranker_metrics['num_eval_examples']}`",
                f"- Accuracy: `{reranker_metrics['accuracy']:.4f}`",
                f"- Average precision: `{reranker_metrics['average_precision']:.4f}`",
                "",
            ]
        )

    lines.extend(["## Stage Timings", ""])
    for item in summary["timings"]:
        lines.append(f"- `{item['stage']}`: `{item['duration_seconds']:.2f}s`")

    lines.extend(
        [
            "",
            "## Artifact Paths",
            "",
            f"- Leaderboard: `{summary['artifacts']['leaderboard_markdown']}`",
            f"- Leaderboard CSV: `{summary['artifacts']['leaderboard_csv']}`",
            f"- By-type CSV: `{summary['artifacts']['leaderboard_by_type_csv']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, Any]] = []
        for row in reader:
            converted: dict[str, Any] = {}
            for key, value in row.items():
                if key in {"k"}:
                    converted[key] = int(value)
                elif key in {"recall_at_k", "mrr", "ndcg_at_k"}:
                    converted[key] = float(value)
                else:
                    converted[key] = value
            rows.append(converted)
    return rows


def _best_overall_row(rows: list[dict[str, Any]], *, k: int) -> dict[str, Any]:
    candidates = [row for row in rows if row["k"] == k]
    if not candidates:
        raise ValueError(f"No leaderboard rows found for k={k}")
    return max(candidates, key=lambda row: (row["mrr"], row["ndcg_at_k"], row["recall_at_k"]))


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


if __name__ == "__main__":
    main()
