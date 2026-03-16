"""Run retrieval modes one by one and persist a leaderboard-friendly artifact set."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import _bootstrap  # noqa: F401

from papermind.evaluation.runners import run_retrieval_benchmark
from papermind.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--modes", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    requested_modes = args.modes or list(config.get("retrieval", {}).get("modes", []))
    output_csv = Path(config["evaluation"]["output_csv"])
    eval_dir = output_csv.parent
    eval_dir.mkdir(parents=True, exist_ok=True)

    for mode in requested_modes:
        mode_config = deepcopy(config)
        mode_config.setdefault("retrieval", {})
        mode_config["retrieval"]["modes"] = [mode]
        mode_config.setdefault("evaluation", {})
        mode_config["evaluation"]["output_csv"] = str(eval_dir / f"retrieval_metrics_{mode}.csv")
        print(f"[PaperMind] Running retrieval leaderboard mode={mode}")
        run_retrieval_benchmark(mode_config)

    print("[PaperMind] Aggregating leaderboard")
    import runpy
    import sys

    script_path = Path(__file__).with_name("build_retrieval_leaderboard.py")
    original_argv = sys.argv[:]
    try:
        sys.argv = [str(script_path), "--eval-dir", str(eval_dir)]
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
