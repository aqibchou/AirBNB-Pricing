"""End-to-end data collection and preprocessing entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.download import download_snapshot
from src.data.preprocess import PreprocessConfig, preprocess_toronto_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and preprocess Toronto Inside Airbnb data."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw files even if already present.",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download raw files without running preprocessing.",
    )
    args = parser.parse_args()

    download_snapshot(args.raw_dir, force=args.force_download)
    if args.download_only:
        return

    clean_df, priors = preprocess_toronto_data(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        config=PreprocessConfig(),
    )
    print("\n=== PREPROCESSING SUMMARY ===")
    print(json.dumps(
        {
            "filtering_funnel": priors["filtering_funnel"],
            "clean_price_stats": priors["clean_price_stats"],
            "price_tier_cutoffs": priors["price_tier_cutoffs"],
            "room_type_counts": priors["room_type_counts"],
            "neighbourhood_peer_match_rate": priors["neighbourhood_peer_match_rate"],
            "showcase_listing_count": priors["showcase_listing_count"],
            "rent_interpolation": {
                k: v for k, v in priors["rent_interpolation"].items()
                if k not in ("seasonal_lease_asking_index", "seasonal_utilities_multiplier")
            },
            "calendar_signals": {
                k: v for k, v in priors["calendar_signals"].items()
                if k != "daily_tightness_0_30d"
            },
            "seasonal_demand_index": priors["review_seasonality"]["seasonal_demand_index"],
            "monthly_demand_index": priors["review_seasonality"]["monthly_demand_index"],
        },
        indent=2,
    ))
    print(f"\nSaved {len(clean_df)} clean listings to {args.processed_dir / 'listings_clean.parquet'}")


if __name__ == "__main__":
    main()
