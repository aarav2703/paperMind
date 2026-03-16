"""Run retrieval benchmarking across configured retrieval modes."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from papermind.evaluation.runners import run_retrieval_benchmark
from papermind.utils.config import load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--modes", nargs="*", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.modes:
        config.setdefault("retrieval", {})
        config["retrieval"]["modes"] = args.modes
    print("[PaperMind] Running retrieval evaluation")
    print("[PaperMind] Manual monitoring commands:")
    print(f"  > Get-Content {config['evaluation']['output_csv'].replace('.csv', '.summary.md')}")
    run_retrieval_benchmark(config)


if __name__ == "__main__":
    main()
