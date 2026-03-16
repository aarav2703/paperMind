"""Show quick training artifact status from the CLI."""

from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401


def main() -> None:
    print("[PaperMind] Training status")
    outputs_root = Path("outputs")
    if not outputs_root.exists():
        print(f"{outputs_root}: missing")
        return

    subdirs = sorted(path for path in outputs_root.iterdir() if path.is_dir())
    if not subdirs:
        print(f"{outputs_root}: no training directories found")
        return

    for path in subdirs:
        files = sorted(child.name for child in path.iterdir())
        print(f"{path}: {files}")


if __name__ == "__main__":
    main()
