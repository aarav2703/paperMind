"""Aggregate per-mode retrieval outputs into leaderboard tables and markdown."""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--pattern", default="retrieval_metrics_*.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_dir = Path(args.eval_dir)
    csv_paths = sorted(
        path
        for path in eval_dir.glob(args.pattern)
        if path.name != "retrieval_metrics.csv"
        and not path.name.startswith("retrieval_leaderboard")
    )
    if not csv_paths:
        raise FileNotFoundError(f"No retrieval metric CSVs found in {eval_dir} matching {args.pattern}")

    frames = [pd.read_csv(path) for path in csv_paths]
    combined = pd.concat(frames, ignore_index=True)

    overall = (
        combined.groupby(["mode", "k"])[["recall_at_k", "mrr", "ndcg_at_k"]]
        .mean()
        .reset_index()
        .sort_values(["k", "mrr", "recall_at_k"], ascending=[True, False, False])
    )
    by_type = (
        combined.groupby(["benchmark_type", "mode", "k"])[["recall_at_k", "mrr", "ndcg_at_k"]]
        .mean()
        .reset_index()
        .sort_values(["benchmark_type", "k", "mrr", "recall_at_k"], ascending=[True, True, False, False])
    )

    overall_path = eval_dir / "retrieval_leaderboard.csv"
    by_type_path = eval_dir / "retrieval_leaderboard_by_type.csv"
    markdown_path = eval_dir / "retrieval_leaderboard.md"

    overall.to_csv(overall_path, index=False)
    by_type.to_csv(by_type_path, index=False)
    markdown_path.write_text(render_markdown(overall, by_type), encoding="utf-8")

    print(f"Wrote overall leaderboard to {overall_path}")
    print(f"Wrote by-type leaderboard to {by_type_path}")
    print(f"Wrote markdown leaderboard to {markdown_path}")


def render_markdown(overall: pd.DataFrame, by_type: pd.DataFrame) -> str:
    lines = ["# Retrieval Leaderboard", ""]
    for k in sorted(overall["k"].unique()):
        lines.append(f"## Overall @ {int(k)}")
        lines.append("")
        lines.extend(_markdown_table(overall[overall["k"] == k][["mode", "recall_at_k", "mrr", "ndcg_at_k"]]))
        lines.append("")

    for benchmark_type in sorted(by_type["benchmark_type"].unique()):
        lines.append(f"## Query Type: {benchmark_type}")
        lines.append("")
        subset = by_type[by_type["benchmark_type"] == benchmark_type]
        for k in sorted(subset["k"].unique()):
            lines.append(f"### @ {int(k)}")
            lines.append("")
            lines.extend(_markdown_table(subset[subset["k"] == k][["mode", "recall_at_k", "mrr", "ndcg_at_k"]]))
            lines.append("")

    return "\n".join(lines) + "\n"


def _markdown_table(frame: pd.DataFrame) -> list[str]:
    header = "| mode | recall_at_k | mrr | ndcg_at_k |"
    separator = "| --- | ---: | ---: | ---: |"
    rows = [
        f"| {row.mode} | {row.recall_at_k:.4f} | {row.mrr:.4f} | {row.ndcg_at_k:.4f} |"
        for row in frame.itertuples(index=False)
    ]
    return [header, separator, *rows]


if __name__ == "__main__":
    main()
