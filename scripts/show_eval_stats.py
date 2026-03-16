"""Show quick evaluation artifact statistics."""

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
    queries_path = Path(config.get("evaluation", {}).get("queries_path", "eval/queries/retrieval_queries.jsonl"))
    qrels_path = Path(config.get("evaluation", {}).get("qrels_path", "eval/qrels/retrieval_qrels.jsonl"))
    outputs_path = Path(config.get("evaluation", {}).get("output_csv", "eval/outputs/retrieval_metrics.csv"))
    print("[PaperMind] Eval stats")
    if queries_path.exists():
        queries = read_jsonl(queries_path)
        print(f"num_queries={len(queries)}")
        by_type: dict[str, int] = {}
        for query in queries:
            key = query.get("benchmark_type", "unknown")
            by_type[key] = by_type.get(key, 0) + 1
        print(f"query_types={by_type}")
    else:
        print("num_queries=missing")

    if qrels_path.exists():
        print(f"num_qrels={len(read_jsonl(qrels_path))}")
    else:
        print("num_qrels=missing")

    if outputs_path.exists():
        df = pd.read_csv(outputs_path)
        print(f"retrieval_eval_rows={len(df)}")
    else:
        print("retrieval_eval_rows=missing")


if __name__ == "__main__":
    main()
