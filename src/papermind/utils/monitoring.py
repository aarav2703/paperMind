"""Progress, logging, and state helpers for long-running local jobs."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def build_run_paths(stage: str, base_dir: str | Path = "logs") -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = ensure_dir(base_dir)
    log_path = root / f"{stage}_{timestamp}.log"
    state_path = root / f"{stage}_{timestamp}.state.json"
    return log_path, state_path


def get_job_logger(name: str, log_path: str | Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


@dataclass
class StateWriter:
    """Persist lightweight progress state for resumable jobs."""

    path: str | Path
    payload: dict[str, Any] = field(default_factory=dict)

    def update(self, **kwargs: Any) -> None:
        self.payload.update(kwargs)
        resolved = Path(self.path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("w", encoding="utf-8") as handle:
            json.dump(self.payload, handle, indent=2, sort_keys=True)


def print_stage_banner(title: str, files_changed: list[str], commands: list[str]) -> None:
    print(f"[PaperMind] {title}")
    if files_changed:
        print("[PaperMind] Files changed:")
        for path in files_changed:
            print(f"  - {path}")
    if commands:
        print("[PaperMind] Reproduce / monitor with:")
        for command in commands:
            print(f"  > {command}")
