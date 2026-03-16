"""Build weakly supervised citation-grounded SFT data."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from papermind.training.generation_data import build_instruction_sft_examples
from papermind.training.generation_data import write_grounded_qa_examples
from papermind.utils.config import load_yaml_config
from papermind.utils.monitoring import StateWriter
from papermind.utils.monitoring import build_run_paths
from papermind.utils.monitoring import get_job_logger
from papermind.utils.monitoring import print_stage_banner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    generation_config = config.get("generation", {})
    data_config = generation_config.get("data", {})
    log_path, state_path = build_run_paths("build_sft_data")
    logger = get_job_logger("papermind.build_sft_data", log_path)
    state = StateWriter(state_path)

    print_stage_banner(
        "Building weakly supervised SFT data",
        files_changed=["scripts/build_sft_data.py", "src/papermind/training/generation_data.py", "src/papermind/training/lora.py"],
        commands=[
            "python scripts/build_sft_data.py",
            f"Get-Content {log_path} -Tail 20",
            "python scripts/run_finetuning.py --config configs/training.yaml",
        ],
    )

    examples = build_instruction_sft_examples(
        corpus_path=data_config.get("corpus_path", "data/processed/papers.jsonl"),
        max_examples=int(data_config.get("max_examples", 5000)),
        max_compare_pairs=int(data_config.get("max_compare_pairs", 500)),
    )
    split_idx = max(1, int(0.8 * len(examples)))
    train_examples = examples[:split_idx]
    eval_examples = examples[split_idx:] if split_idx < len(examples) else examples[:1]
    write_grounded_qa_examples(generation_config["train_path"], train_examples)
    write_grounded_qa_examples(generation_config["eval_path"], eval_examples)
    summary = {
        "num_examples": len(examples),
        "num_train_examples": len(train_examples),
        "num_eval_examples": len(eval_examples),
    }
    state.update(**summary, done=True)
    logger.info("Built SFT dataset: %s", summary)
    print(summary)


if __name__ == "__main__":
    main()
