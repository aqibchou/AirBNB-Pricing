"""CLI entrypoint for evaluating pricing policies against Static and Seasonal baselines."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run benchmark comparing Static, Seasonal, and RL pricing agents."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    raise NotImplementedError(
        f"Evaluation pipeline will be implemented after agent training ({args.artifacts_dir})."
    )


if __name__ == "__main__":
    main()
