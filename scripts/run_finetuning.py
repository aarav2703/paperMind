"""Entry point for reranker or grounded generation fine-tuning."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from papermind.training.lora import GenerationFineTuner
from papermind.training.reranker import RerankerFineTuner
from papermind.utils.config import load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    mode = config.get("training", {}).get("mode", "reranker")

    if mode == "reranker":
        trainer = RerankerFineTuner(config)
    else:
        trainer = GenerationFineTuner(config)

    trainer.train()


if __name__ == "__main__":
    main()
