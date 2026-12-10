"""CLI entrypoint for training RL dynamic pricing policies."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL pricing agents.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raise NotImplementedError(
        f"Training pipeline will be implemented once data ({args.processed_dir}) and environment are ready."
    )


if __name__ == "__main__":
    main()
