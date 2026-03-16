"""Run generation-side evaluation for grounded answer outputs."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from papermind.evaluation.runners import run_generation_benchmark
from papermind.utils.config import load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/generation.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    print("[PaperMind] Running generation evaluation")
    print("[PaperMind] Manual monitoring commands:")
    print(f"  > Get-Content {config['evaluation']['metrics_csv'].replace('.csv', '.summary.md')}")
    run_generation_benchmark(config)


if __name__ == "__main__":
    main()
