"""Create a deterministic smaller processed-corpus subset for fast local experiments."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import _bootstrap  # noqa: F401

from papermind.utils.jsonl import read_jsonl
from papermind.utils.jsonl import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/papers.jsonl")
    parser.add_argument("--output", default="data/processed/papers_dev_1000.jsonl")
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    if args.size <= 0:
        raise ValueError("--size must be positive")
    if args.size > len(rows):
        raise ValueError(f"--size={args.size} exceeds corpus size {len(rows)}")

    rng = random.Random(args.seed)
    subset = rows.copy()
    rng.shuffle(subset)
    subset = subset[: args.size]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, subset)
    print(f"[PaperMind] Wrote deterministic subset of {len(subset)} papers to {output_path}")


if __name__ == "__main__":
    main()
