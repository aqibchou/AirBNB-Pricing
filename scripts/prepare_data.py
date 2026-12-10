"""CLI entrypoint for downloading and preprocessing Toronto Inside Airbnb data."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.download import download_snapshot
from src.data.preprocess import PreprocessConfig, preprocess_toronto_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and preprocess Toronto Inside Airbnb data."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download raw files without running preprocessing.",
    )
    args = parser.parse_args()

    download_snapshot(args.raw_dir, force=args.force_download)
    if args.download_only:
        return
    preprocess_toronto_data(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        config=PreprocessConfig(),
    )


if __name__ == "__main__":
    main()
