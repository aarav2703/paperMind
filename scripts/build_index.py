"""Build retrieval indices for configured retrieval modes."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from papermind.retrieval.registry import build_retrievers_from_config
from papermind.utils.config import load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    retrievers = build_retrievers_from_config(config)
    for name, retriever in retrievers.items():
        retriever.build_index()
        print(f"Built index for mode={name}")


if __name__ == "__main__":
    main()
