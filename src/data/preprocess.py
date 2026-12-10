"""Data cleaning, peer competitor benchmarking, and empirical market priors.

Processes raw Inside Airbnb Toronto files (listings.csv.gz, calendar.csv.gz,
reviews.csv) into clean Parquet/JSON tables ready for demand modeling and
RL pricing experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.data.rent_model import estimate_dynamic_long_term_rents


MONTH_TO_SEASON = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "fall",
    10: "fall",
    11: "fall",
}

SEASON_ORDER = ("winter", "spring", "summer", "fall")
DEFAULT_DISTRICT_RENT_REF = Path("data/reference/toronto_district_rents_2026.json")


@dataclass(frozen=True)
class PreprocessConfig:
    """Filtering and feature engineering thresholds."""

    max_minimum_nights: int = 7
    price_upper_quantile: float = 0.99
    min_price: float = 25.0
    max_blocked_rate: float = 0.98
    min_peer_group_size: int = 5
    near_term_horizon_days: int = 90
    review_window_start: str = "2024-09-01"
    review_window_end: str = "2026-09-01"


def parse_price_series(series: pd.Series) -> pd.Series:
    """Convert Inside Airbnb currency strings (e.g., '$1,250.00') to floats."""
    cleaned = series.astype(str).str.replace(r"[\$,]", "", regex=True).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def assign_accommodates_bucket(accommodates: pd.Series) -> pd.Series:
    """Group guest capacity into stable peer-comparison buckets."""
    return pd.cut(
        accommodates.fillna(2).clip(lower=1),
        bins=[0, 2, 4, 6, 1000],
        labels=["1-2", "3-4", "5-6", "7+"],
    ).astype(str)


def compute_calendar_signals(
    calendar_path: Path,
    candidate_ids: set[int],
    near_term_days: int = 90,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stream calendar.csv.gz to extract per-listing blocking and empirical signals.

    We restrict lead-time and weekend market-tightness estimates to the near-term
    window (0..90 days out) because single-snapshot Inside Airbnb calendars suffer
    from host booking-window truncation beyond ~90 days.
    """
    chunks = []
    for chunk in pd.read_csv(
        calendar_path,
        usecols=["listing_id", "date", "available"],
        chunksize=1_000_000,
    ):
        filtered = chunk[chunk["listing_id"].isin(candidate_ids)]
        if len(filtered):
            chunks.append(filtered)

    if not chunks:
        raise ValueError("No calendar rows matched candidate listing IDs.")

    cal = pd.concat(chunks, ignore_index=True)
    cal["dt"] = pd.to_datetime(cal["date"])
    cal["unavail"] = (cal["available"] == "f").astype(np.float32)

    min_date = cal["dt"].min()
    cal["days_out"] = (cal["dt"] - min_date).dt.days
    cal["is_weekend"] = cal["dt"].dt.day_of_week.isin([4, 5]).astype(np.int8)

    per_listing_all = cal.groupby("listing_id", sort=False)["unavail"].agg(
        cal_days_total="count",
        unavail_rate_365="mean",
    )
    near_cal = cal[cal["days_out"] <= near_term_days]
    per_listing_near = near_cal.groupby("listing_id", sort=False)["unavail"].agg(
        unavail_rate_90="mean",
    )
    per_listing = per_listing_all.join(per_listing_near, how="left").reset_index()

    # Exclude permanently blocked listings from market tightness curves
    non_blocked_ids = set(
        per_listing.loc[per_listing["unavail_rate_365"] < 0.98, "listing_id"]
    )
    near_active = near_cal[near_cal["listing_id"].isin(non_blocked_ids)]

    lead_bins = [-1, 3, 7, 14, 21, 30, 60, 90]
    lead_labels = ["0-3", "4-7", "8-14", "15-21", "22-30", "31-60", "61-90"]
    lead_buckets = pd.cut(
        near_active["days_out"], bins=lead_bins, labels=lead_labels
    )
    lead_curve = (
        near_active.groupby(lead_buckets, observed=False)["unavail"]
        .mean()
        .round(4)
        .to_dict()
    )

    wknd_rates = (
        near_active.groupby("is_weekend")["unavail"].mean().round(4).to_dict()
    )
    weekday_rate = float(wknd_rates.get(0, 0.36))
    weekend_rate = float(wknd_rates.get(1, 0.43))

    daily = (
        near_active.groupby("days_out")["unavail"]
        .mean()
        .sort_index()
        .rolling(window=7, min_periods=1, center=True)
        .mean()
        .round(4)
    )

    signals = {
        "calendar_start_date": str(min_date.date()),
        "calendar_end_date": str(cal["dt"].max().date()),
        "near_term_horizon_days": near_term_days,
        "lead_time_unavail_curve": {
            str(k): round(float(v), 4) for k, v in lead_curve.items()
        },
        "weekday_unavail_90d": round(weekday_rate, 4),
        "weekend_unavail_90d": round(weekend_rate, 4),
        "weekend_tightness_lift": round(weekend_rate - weekday_rate, 4),
        "weekend_tightness_ratio": round(
            weekend_rate / max(weekday_rate, 1e-6), 4
        ),
        "daily_tightness_0_30d": {
            int(k): round(float(v), 4)
            for k, v in daily.loc[daily.index <= 30].items()
        },
    }
    return per_listing, signals


def compute_review_seasonality(
    reviews_path: Path,
    active_listings: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """Derive unbiased empirical 12-month & 4-season Toronto demand indices from reviews."""
    rev = pd.read_csv(reviews_path, usecols=["listing_id", "date"])
    rev["dt"] = pd.to_datetime(rev["date"], errors="coerce")
    active_ids = set(active_listings["listing_id"])

    rev_win = rev[
        rev["listing_id"].isin(active_ids)
        & (rev["dt"] >= start_date)
        & (rev["dt"] < end_date)
    ].copy()
    rev_win["month"] = rev_win["dt"].dt.month
    rev_win["season"] = rev_win["month"].map(MONTH_TO_SEASON)

    monthly_counts = rev_win.groupby("month").size().reindex(range(1, 13), fill_value=0)
    monthly_index = (monthly_counts / max(monthly_counts.mean(), 1.0)).round(4)

    seasonal_counts = rev_win.groupby("season").size().reindex(SEASON_ORDER, fill_value=0)
    seasonal_index = (seasonal_counts / max(seasonal_counts.mean(), 1.0)).round(4)

    rev_neigh = rev_win.merge(
        active_listings[["listing_id", "neighbourhood_cleansed"]],
        on="listing_id",
        how="inner",
    )
    neigh_season = (
        rev_neigh.groupby(["neighbourhood_cleansed", "season"]).size().unstack(fill_value=0)
    )
    neigh_season = neigh_season.reindex(columns=list(SEASON_ORDER), fill_value=0)
    neigh_totals = neigh_season.sum(axis=1)
    neigh_seasonal_index: Dict[str, Dict[str, float]] = {}
    for neigh, row in neigh_season.iterrows():
        if neigh_totals.loc[neigh] >= 400:
            mean_val = max(float(row.mean()), 1.0)
            neigh_seasonal_index[str(neigh)] = {
                s: round(float(row[s]) / mean_val, 4) for s in SEASON_ORDER
            }

    return {
        "review_window": [start_date, end_date],
        "reviews_in_window": int(len(rev_win)),
        "monthly_demand_index": {
            int(m): float(v) for m, v in monthly_index.items()
        },
        "seasonal_demand_index": {
            str(s): float(v) for s, v in seasonal_index.items()
        },
        "neighbourhood_seasonal_index": neigh_seasonal_index,
    }


def preprocess_toronto_data(
    raw_dir: Path,
    processed_dir: Path,
    config: PreprocessConfig = PreprocessConfig(),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full cleaning, peer benchmarking, and empirical signal extraction."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    listings_path = raw_dir / "listings.csv.gz"
    calendar_path = raw_dir / "calendar.csv.gz"
    reviews_path = raw_dir / "reviews.csv"

    usecols = [
        "id",
        "name",
        "neighbourhood_cleansed",
        "latitude",
        "longitude",
        "property_type",
        "room_type",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "amenities",
        "price",
        "minimum_nights",
        "number_of_reviews",
        "number_of_reviews_ltm",
        "reviews_per_month",
        "review_scores_rating",
        "review_scores_location",
        "availability_30",
        "availability_90",
        "availability_365",
        "estimated_occupancy_l365d",
        "estimated_revenue_l365d",
        "host_is_superhost",
        "instant_bookable",
    ]
    raw = pd.read_csv(listings_path, usecols=usecols, low_memory=False)
    funnel: Dict[str, int] = {"raw_listings": int(len(raw))}

    raw["base_price"] = parse_price_series(raw["price"])
    df = raw[raw["minimum_nights"] <= config.max_minimum_nights].copy()
    funnel["short_term_min_nights_le_7"] = int(len(df))

    df = df[df["base_price"].notna() & (df["base_price"] >= config.min_price)].copy()
    funnel["valid_positive_price"] = int(len(df))

    p99 = float(df["base_price"].quantile(config.price_upper_quantile))
    df = df[df["base_price"] <= p99].copy()
    funnel["after_top_1pct_outlier_trim"] = int(len(df))

    df = df.rename(columns={"id": "listing_id"})
    df["listing_id"] = df["listing_id"].astype(np.int64)

    per_listing_cal, cal_signals = compute_calendar_signals(
        calendar_path=calendar_path,
        candidate_ids=set(df["listing_id"]),
        near_term_days=config.near_term_horizon_days,
    )
    df = df.merge(per_listing_cal, on="listing_id", how="inner")

    # Exclude permanently blocked or ghost calendars
    is_ghost = (
        (df["unavail_rate_365"] >= config.max_blocked_rate)
        | ((df["number_of_reviews"] == 0) & (df["unavail_rate_365"] >= 0.95))
        | (df["availability_365"] <= 0)
    )
    df = df[~is_ghost].copy()
    funnel["active_non_ghost_listings"] = int(len(df))

    # Clean metadata fields
    df["accommodates"] = df["accommodates"].fillna(2).clip(lower=1).astype(int)
    df["accommodates_bucket"] = assign_accommodates_bucket(df["accommodates"])
    df["bedrooms"] = (
        df["bedrooms"]
        .fillna(df.groupby("room_type")["bedrooms"].transform("median"))
        .fillna(1.0)
        .clip(lower=0.0)
    )
    df["bathrooms"] = (
        df["bathrooms"]
        .fillna(df.groupby("room_type")["bathrooms"].transform("median"))
        .fillna(1.0)
        .clip(lower=0.5)
    )
    df["beds"] = (
        df["beds"]
        .fillna(df.groupby("accommodates_bucket")["beds"].transform("median"))
        .fillna(1.0)
        .clip(lower=1.0)
    )
    df["review_scores_rating"] = df["review_scores_rating"].fillna(
        df["review_scores_rating"].median()
    )
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)
    df["estimated_occupancy_l365d"] = (
        df["estimated_occupancy_l365d"].fillna(0.0).clip(0.0, 365.0)
    )
    df["estimated_occ_rate"] = (df["estimated_occupancy_l365d"] / 365.0).clip(0.0, 0.85)
    df["host_is_superhost"] = (df["host_is_superhost"] == "t").astype(int)
    df["instant_bookable"] = (df["instant_bookable"] == "t").astype(int)

    # Peer competitor benchmarking: (neighbourhood, room_type, accommodates_bucket)
    # with fallback to city-wide (room_type, accommodates_bucket) if < min_peer_group_size
    neigh_peers = (
        df.groupby(["neighbourhood_cleansed", "room_type", "accommodates_bucket"])
        .agg(
            peer_count=("base_price", "count"),
            peer_median_price=("base_price", "median"),
            peer_q25_price=("base_price", lambda s: float(s.quantile(0.25))),
            peer_q75_price=("base_price", lambda s: float(s.quantile(0.75))),
            peer_unavail_90=("unavail_rate_90", "mean"),
        )
        .reset_index()
    )
    city_peers = (
        df.groupby(["room_type", "accommodates_bucket"])
        .agg(
            city_peer_count=("base_price", "count"),
            city_peer_median_price=("base_price", "median"),
            city_peer_q25_price=("base_price", lambda s: float(s.quantile(0.25))),
            city_peer_q75_price=("base_price", lambda s: float(s.quantile(0.75))),
            city_peer_unavail_90=("unavail_rate_90", "mean"),
        )
        .reset_index()
    )

    df = df.merge(
        neigh_peers,
        on=["neighbourhood_cleansed", "room_type", "accommodates_bucket"],
        how="left",
    ).merge(
        city_peers,
        on=["room_type", "accommodates_bucket"],
        how="left",
    )

    use_fallback = df["peer_count"] < config.min_peer_group_size
    df["peer_fallback_used"] = use_fallback.astype(int)
    df["competitor_base_price"] = np.where(
        use_fallback, df["city_peer_median_price"], df["peer_median_price"]
    ).round(2)
    df["competitor_q25_price"] = np.where(
        use_fallback, df["city_peer_q25_price"], df["peer_q25_price"]
    ).round(2)
    df["competitor_q75_price"] = np.where(
        use_fallback, df["city_peer_q75_price"], df["peer_q75_price"]
    ).round(2)
    df["market_tightness_prior"] = np.where(
        use_fallback, df["city_peer_unavail_90"], df["peer_unavail_90"]
    ).round(4)

    df["price_to_peer_ratio"] = (
        df["base_price"] / df["competitor_base_price"].clip(lower=1.0)
    ).round(4)

    rating_z = (df["review_scores_rating"] - df["review_scores_rating"].median()) / max(
        float(df["review_scores_rating"].std()), 0.1
    )
    occ_z = (df["estimated_occ_rate"] - df["estimated_occ_rate"].median()) / max(
        float(df["estimated_occ_rate"].std()), 0.1
    )
    df["listing_appeal_score"] = np.clip(
        0.45 * occ_z + 0.30 * rating_z + 0.15 * df["host_is_superhost"] + 0.10 * df["instant_bookable"],
        -1.5,
        1.5,
    ).round(4)

    q33, q67 = df["base_price"].quantile([0.333, 0.667]).tolist()
    df["price_tier"] = pd.cut(
        df["base_price"],
        bins=[0.0, q33, q67, float("inf")],
        labels=["budget", "midrange", "premium"],
    ).astype(str)

    # Dynamic two-stage long-term rent estimation (TRREB/Rentals.ca/CMHC districts + Hedonic ML)
    df, rent_summary = estimate_dynamic_long_term_rents(
        raw_df=raw,
        target_df=df,
        district_ref_path=DEFAULT_DISTRICT_RENT_REF,
    )

    review_signals = compute_review_seasonality(
        reviews_path=reviews_path,
        active_listings=df,
        start_date=config.review_window_start,
        end_date=config.review_window_end,
    )

    neigh_summary = (
        df.groupby("neighbourhood_cleansed")
        .agg(
            listing_count=("listing_id", "count"),
            median_price=("base_price", "median"),
            median_est_monthly_rent=("estimated_monthly_rent", "median"),
            mean_tightness_90d=("unavail_rate_90", "mean"),
            mean_est_occ_rate=("estimated_occ_rate", "mean"),
        )
        .sort_values("listing_count", ascending=False)
        .reset_index()
    )

    keep_cols = [
        "listing_id",
        "name",
        "neighbourhood_cleansed",
        "rental_district",
        "latitude",
        "longitude",
        "property_type",
        "room_type",
        "accommodates",
        "accommodates_bucket",
        "bedrooms",
        "bathrooms",
        "beds",
        "minimum_nights",
        "base_price",
        "competitor_base_price",
        "competitor_q25_price",
        "competitor_q75_price",
        "price_to_peer_ratio",
        "peer_count",
        "peer_fallback_used",
        "price_tier",
        "district_benchmark_rent",
        "hedonic_property_factor",
        "spatial_rent_index",
        "estimated_monthly_rent",
        "monthly_base_ops_cost",
        "monthly_base_utilities_cost",
        "monthly_ops_cost",
        "monthly_fixed_cost",
        "has_parking",
        "has_in_unit_laundry",
        "has_gym_or_pool",
        "has_balcony_patio",
        "is_basement_suite",
        "number_of_reviews",
        "reviews_per_month",
        "review_scores_rating",
        "host_is_superhost",
        "instant_bookable",
        "estimated_occupancy_l365d",
        "estimated_occ_rate",
        "estimated_revenue_l365d",
        "unavail_rate_90",
        "unavail_rate_365",
        "market_tightness_prior",
        "listing_appeal_score",
    ]
    clean_df = df[keep_cols].sort_values("listing_id").reset_index(drop=True)

    # Curate stratified showcase catalog across price tiers and room types
    showcase_frames = []
    top_neighs = neigh_summary.head(12)["neighbourhood_cleansed"].tolist()
    eligible = clean_df[
        (clean_df["number_of_reviews"] >= 5)
        & (clean_df["neighbourhood_cleansed"].isin(top_neighs))
        & (clean_df["peer_fallback_used"] == 0)
        & (clean_df["price_to_peer_ratio"].between(0.68, 1.48))
    ].copy()
    for tier in ("budget", "midrange", "premium"):
        for rtype in ("Entire home/apt", "Private room"):
            pool = eligible[
                (eligible["price_tier"] == tier) & (eligible["room_type"] == rtype)
            ]
            if len(pool):
                pool_sorted = pool.sort_values("price_to_peer_ratio")
                n_take = min(10 if rtype == "Entire home/apt" else 5, len(pool_sorted))
                lo_i = int(0.05 * (len(pool_sorted) - 1))
                hi_i = int(0.95 * (len(pool_sorted) - 1))
                idx = np.linspace(lo_i, max(lo_i, hi_i), n_take, dtype=int)
                showcase_frames.append(pool_sorted.iloc[idx])
    showcase_df = (
        pd.concat(showcase_frames, ignore_index=True)
        .drop_duplicates(subset=["listing_id"])
        .reset_index(drop=True)
    )

    clean_df.to_parquet(processed_dir / "listings_clean.parquet", index=False)
    showcase_df.to_parquet(processed_dir / "showcase_listings.parquet", index=False)
    neigh_summary.to_parquet(
        processed_dir / "neighbourhood_summary.parquet", index=False
    )

    priors: Dict[str, Any] = {
        "city": "Toronto",
        "snapshot_date": "2026-09-16",
        "currency": "CAD",
        "filtering_funnel": funnel,
        "price_99th_percentile_cutoff": round(p99, 2),
        "price_tier_cutoffs": {
            "budget_max": round(q33, 2),
            "midrange_max": round(q67, 2),
        },
        "clean_price_stats": {
            "count": int(len(clean_df)),
            "mean": round(float(clean_df["base_price"].mean()), 2),
            "median": round(float(clean_df["base_price"].median()), 2),
            "std": round(float(clean_df["base_price"].std()), 2),
            "q25": round(float(clean_df["base_price"].quantile(0.25)), 2),
            "q75": round(float(clean_df["base_price"].quantile(0.75)), 2),
            "min": round(float(clean_df["base_price"].min()), 2),
            "max": round(float(clean_df["base_price"].max()), 2),
        },
        "room_type_counts": {
            str(k): int(v) for k, v in clean_df["room_type"].value_counts().items()
        },
        "neighbourhood_peer_match_rate": round(
            float((clean_df["peer_fallback_used"] == 0).mean()), 4
        ),
        "showcase_listing_count": int(len(showcase_df)),
        "rent_interpolation": rent_summary,
        "calendar_signals": cal_signals,
        "review_seasonality": review_signals,
    }
    with (processed_dir / "market_priors.json").open("w") as f:
        json.dump(priors, f, indent=2)

    return clean_df, priors
