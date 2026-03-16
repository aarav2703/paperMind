"""Prepare isolated configs and commands for low-risk staged PaperMind runs."""

from __future__ import annotations

import argparse
import json
import shutil
from copy import deepcopy
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from papermind.utils.config import load_yaml_config
from papermind.utils.perf_audit import prepare_generation_config
from papermind.utils.perf_audit import prepare_retrieval_config
from papermind.utils.perf_audit import prepare_training_config
from papermind.utils.perf_audit import write_yaml_config


@dataclass(frozen=True)
class StagePreset:
    name: str
    description: str
    corpus_limit: int
    query_builder: dict[str, int]
    retrieval_modes: list[str]
    reranked_eval_modes: list[str]
    generation_query_limit: int
    time_budget: dict[str, str]


PRESETS: dict[str, StagePreset] = {
    "smoke": StagePreset(
        name="smoke",
        description="Fast correctness pass to verify the pipeline on a tiny local slice.",
        corpus_limit=100,
        query_builder={
            "max_lexical_queries": 10,
            "max_author_queries": 5,
            "max_method_queries": 5,
            "max_concept_queries": 10,
            "max_method_concept_queries": 10,
            "max_category_queries": 5,
        },
        retrieval_modes=["bm25", "dense", "hybrid"],
        reranked_eval_modes=["dense_reranked"],
        generation_query_limit=3,
        time_budget={
            "build_corpus": "< 10s",
            "build_eval_queries": "< 10s",
            "build_index": "< 30s",
            "single_retrieval_eval_mode": "< 15s",
            "build_reranker_data": "< 20s",
            "run_finetuning_local_reranker": "< 30s",
            "run_generation_eval_local": "< 15s",
        },
    ),
    "baseline": StagePreset(
        name="baseline",
        description="Resume-grade baseline benchmark tier with manageable GPU time.",
        corpus_limit=1000,
        query_builder={
            "max_lexical_queries": 20,
            "max_author_queries": 20,
            "max_method_queries": 30,
            "max_concept_queries": 60,
            "max_method_concept_queries": 60,
            "max_category_queries": 20,
        },
        retrieval_modes=["bm25", "dense", "hybrid", "graph", "graph_hybrid"],
        reranked_eval_modes=["dense_reranked", "hybrid_reranked"],
        generation_query_limit=5,
        time_budget={
            "build_corpus": "< 15s",
            "build_eval_queries": "< 15s",
            "build_index": "30-90s",
            "single_retrieval_eval_mode": "15-45s",
            "full_retrieval_leaderboard": "2-6m",
            "build_reranker_data": "30-90s",
            "run_finetuning_local_reranker": "30-90s",
            "run_generation_eval_local": "< 30s",
        },
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    parser.add_argument("--output-root", default="stage_runs")
    parser.add_argument("--retrieval-config", default="configs/retrieval_run_1000.yaml")
    parser.add_argument("--training-config", default="configs/training_run_1000.yaml")
    parser.add_argument("--generation-config", default="configs/generation_base_hf_smoke.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = PRESETS[args.preset]
    stage_root = Path(args.output_root) / preset.name
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    retrieval_config = load_yaml_config(args.retrieval_config)
    training_config = load_yaml_config(args.training_config)
    generation_config = load_yaml_config(args.generation_config)

    prepared_retrieval, retrieval_stats = prepare_retrieval_config(
        retrieval_config,
        stage_root,
        corpus_limit=preset.corpus_limit,
        query_limit=sum(preset.query_builder.values()),
        modes=preset.retrieval_modes,
    )
    _configure_retrieval_stage(prepared_retrieval, stage_root, preset)
    retrieval_config_path = write_yaml_config(stage_root / "retrieval.yaml", prepared_retrieval)

    prepared_training, training_stats = prepare_training_config(
        training_config,
        prepared_retrieval,
        stage_root,
    )
    _configure_training_stage(prepared_training, stage_root)
    training_config_path = write_yaml_config(stage_root / "training.yaml", prepared_training)

    prepared_generation, generation_stats = prepare_generation_config(
        generation_config,
        retrieval_config_path,
        stage_root,
        query_limit=preset.generation_query_limit,
    )
    _configure_generation_stage(prepared_generation, prepared_retrieval)
    generation_config_path = write_yaml_config(stage_root / "generation.yaml", prepared_generation)

    commands = build_commands(stage_root, preset)
    command_doc = render_commands_markdown(stage_root, preset, commands)
    (stage_root / "COMMANDS.md").write_text(command_doc, encoding="utf-8")

    summary = {
        "preset": asdict(preset),
        "stage_root": str(stage_root),
        "configs": {
            "retrieval": str(retrieval_config_path),
            "training": str(training_config_path),
            "generation": str(generation_config_path),
        },
        "seed_assets": {
            "retrieval": retrieval_stats,
            "training": training_stats,
            "generation": generation_stats,
        },
        "commands": commands,
    }
    (stage_root / "stage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[PaperMind] Prepared staged run preset={preset.name}")
    print(f"[PaperMind] Description: {preset.description}")
    print(f"[PaperMind] Stage root: {stage_root}")
    print(f"[PaperMind] Retrieval config: {retrieval_config_path}")
    print(f"[PaperMind] Training config:  {training_config_path}")
    print(f"[PaperMind] Generation config:{generation_config_path}")
    print(f"[PaperMind] Commands:         {stage_root / 'COMMANDS.md'}")


def _configure_retrieval_stage(config: dict[str, Any], stage_root: Path, preset: StagePreset) -> None:
    config.setdefault("evaluation", {})
    config["evaluation"]["query_builder"] = deepcopy(preset.query_builder)
    config["evaluation"]["output_csv"] = str(stage_root / "eval" / "retrieval_metrics.csv")

    reranker_config = config.setdefault("retrieval", {}).setdefault("reranker", {})
    reranker_config["backend"] = "trained_local"
    reranker_config["model_path"] = str(stage_root / "training_outputs" / "reranker_local.pkl")


def _configure_training_stage(config: dict[str, Any], stage_root: Path) -> None:
    config.setdefault("training", {})
    config["training"]["mode"] = "reranker"
    config["training"]["output_dir"] = str(stage_root / "training_outputs")

    reranker_config = config.setdefault("reranker", {})
    reranker_config["training_backend"] = "local"


def _configure_generation_stage(config: dict[str, Any], retrieval_config: dict[str, Any]) -> None:
    generation = config.setdefault("generation", {})
    generation["provider"] = "local"
    generation["local_files_only"] = True
    generation["adapter_path"] = ""
    generation["retrieval_mode"] = _preferred_generation_mode(
        retrieval_config.get("retrieval", {}).get("modes", [])
    )


def _preferred_generation_mode(modes: list[str]) -> str:
    for candidate in ["graph_hybrid", "hybrid", "dense", "bm25"]:
        if candidate in modes:
            return candidate
    if not modes:
        return "hybrid"
    return modes[0]


def build_commands(stage_root: Path, preset: StagePreset) -> list[dict[str, str]]:
    retrieval_config = stage_root / "retrieval.yaml"
    training_config = stage_root / "training.yaml"
    generation_config = stage_root / "generation.yaml"
    commands: list[dict[str, str]] = [
        {
            "stage": "1. Build Corpus",
            "budget": preset.time_budget["build_corpus"],
            "command": f"conda run -n papermind python scripts/build_corpus.py --config {retrieval_config}",
        },
        {
            "stage": "2. Build Eval Queries",
            "budget": preset.time_budget["build_eval_queries"],
            "command": f"conda run -n papermind python scripts/build_eval_queries.py --config {retrieval_config}",
        },
        {
            "stage": "3. Build Indices",
            "budget": preset.time_budget["build_index"],
            "command": f"conda run -n papermind python scripts/build_index.py --config {retrieval_config}",
        },
    ]

    for mode in preset.retrieval_modes:
        commands.append(
            {
                "stage": f"4. Retrieval Eval ({mode})",
                "budget": preset.time_budget["single_retrieval_eval_mode"],
                "command": f"conda run -n papermind python scripts/run_retrieval_eval.py --config {retrieval_config} --modes {mode}",
            }
        )

    commands.extend(
        [
            {
                "stage": "5. Build Reranker Data",
                "budget": preset.time_budget["build_reranker_data"],
                "command": f"conda run -n papermind python scripts/build_reranker_data.py --config {training_config}",
            },
            {
                "stage": "6. Train Local Reranker",
                "budget": preset.time_budget["run_finetuning_local_reranker"],
                "command": f"conda run -n papermind python scripts/run_finetuning.py --config {training_config}",
            },
        ]
    )

    for mode in preset.reranked_eval_modes:
        commands.append(
            {
                "stage": f"7. Retrieval Eval ({mode})",
                "budget": preset.time_budget["single_retrieval_eval_mode"],
                "command": f"conda run -n papermind python scripts/run_retrieval_eval.py --config {retrieval_config} --modes {mode}",
            }
        )

    commands.append(
        {
            "stage": "8. Build Retrieval Leaderboard",
            "budget": "< 5s",
            "command": f"conda run -n papermind python scripts/build_retrieval_leaderboard.py --eval-dir {stage_root / 'eval'}",
        }
    )
    commands.append(
        {
            "stage": "9. Generation Eval (Local Fallback)",
            "budget": preset.time_budget["run_generation_eval_local"],
            "command": f"conda run -n papermind python scripts/run_generation_eval.py --config {generation_config}",
        }
    )
    return commands


def render_commands_markdown(stage_root: Path, preset: StagePreset, commands: list[dict[str, str]]) -> str:
    lines = [
        "# Staged Run Commands",
        "",
        f"Preset: `{preset.name}`",
        "",
        preset.description,
        "",
        f"Stage root: `{stage_root}`",
        "",
        "## Time Budgets",
        "",
    ]
    for key, value in preset.time_budget.items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(["", "## Commands", ""])
    for item in commands:
        lines.append(f"### {item['stage']}")
        lines.append("")
        lines.append(f"- Budget: `{item['budget']}`")
        lines.append(f"- Command: `{item['command']}`")
        lines.append("")

    lines.extend(
        [
            "## Notes",
            "",
            "- Retrieval config already points the reranker to the stage-local training output path.",
            "- Generation is set to `provider: local` and `local_files_only: true` so smoke runs do not stall on blocked Hugging Face downloads.",
            "- Run the retrieval modes one at a time first; that keeps each step short and makes regressions obvious.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
