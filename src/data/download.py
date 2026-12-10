"""Downloader for Inside Airbnb Toronto snapshot files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

DEFAULT_SNAPSHOT_URL = "https://data.insideairbnb.com/canada/on/toronto/2026-09-16"
DEFAULT_FILES = (
    ("data/listings.csv.gz", "listings.csv.gz"),
    ("data/calendar.csv.gz", "calendar.csv.gz"),
    ("visualisations/reviews.csv", "reviews.csv"),
)


def download_snapshot(
    output_dir: Path,
    snapshot_url: str = DEFAULT_SNAPSHOT_URL,
    files: tuple[tuple[str, str], ...] = DEFAULT_FILES,
    force: bool = False,
) -> Dict[str, Path]:
    """Download Inside Airbnb snapshot files if not already present."""
    raise NotImplementedError("Data download will be implemented in the data acquisition step.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Inside Airbnb Toronto snapshot files."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--snapshot-url", type=str, default=DEFAULT_SNAPSHOT_URL)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_snapshot(args.output_dir, snapshot_url=args.snapshot_url, force=args.force)


if __name__ == "__main__":
    main()
