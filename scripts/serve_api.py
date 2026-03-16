"""Serve the local FastAPI inference application."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    uvicorn.run("papermind.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
