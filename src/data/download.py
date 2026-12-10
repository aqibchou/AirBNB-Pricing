"""Reproducible downloader for Inside Airbnb city snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict
import urllib.request

DEFAULT_SNAPSHOT_URL = (
    "https://data.insideairbnb.com/canada/on/toronto/2026-09-16"
)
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
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: Dict[str, Path] = {}

    for remote_rel, local_name in files:
        dest = output_dir / local_name
        if dest.exists() and not force:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[skip] {dest} already exists ({size_mb:.2f} MB)")
            downloaded[local_name] = dest
            continue

        url = f"{snapshot_url.rstrip('/')}/{remote_rel}"
        print(f"[download] {url} -> {dest}")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "airbnb-pricing-rl-course-project/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[done] {dest} ({size_mb:.2f} MB)")
        downloaded[local_name] = dest

    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Inside Airbnb Toronto snapshot files."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for raw files.",
    )
    parser.add_argument(
        "--snapshot-url",
        type=str,
        default=DEFAULT_SNAPSHOT_URL,
        help="Root snapshot URL for Inside Airbnb.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist.",
    )
    args = parser.parse_args()
    download_snapshot(
        args.output_dir, snapshot_url=args.snapshot_url, force=args.force
    )


if __name__ == "__main__":
    main()
