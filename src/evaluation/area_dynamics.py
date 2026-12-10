"""Area-level statistics measuring how fast STR & LTR rates and occupancy change in Toronto."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data.preprocess import parse_price_series
from src.data.rent_model import interpolate_district_benchmark_rents


DISTRICT_SHORT_NAMES = {
    "C01_WATERFRONT_DOWNTOWN": "C01 Waterfront / Downtown",
    "C02_ANNEX_YORKVILLE": "C02 Annex / Yorkville",
    "C08_CHURCH_YONGE_MOSS_PARK": "C08 Church-Yonge / Moss Park",
    "MIDTOWN_YONGE_EGLINTON": "Midtown / Yonge-Eglinton",
    "W01_WEST_END": "W01 West End / High Park",
    "E01_EAST_END": "E01 East End / Beaches",
    "NORTH_YORK": "North York / Willowdale",
    "ETOBICOKE": "Etobicoke / Humber Bay",
    "EAST_YORK_YORK_DOVERCOURT": "East York / Dovercourt",
    "SCARBOROUGH": "Scarborough",
}


def _compute_area_table(
    str_df: pd.DataFrame,
    ltr_df: pd.DataFrame,
    group_col: str,
    min_str_count: int = 1,
    city_str_decay_pct: float = -4.5,
    city_ltr_post_peak_pct_yr: float = -4.33,
    city_ltr_5yr_cagr_pct: float = 3.84,
) -> pd.DataFrame:
    """Aggregate empirical rate & occupancy change metrics for STR and LTR by area."""
    rows: List[Dict[str, Any]] = []

    str_groups = dict(tuple(str_df.groupby(group_col)))
    ltr_groups = dict(tuple(ltr_df.groupby(group_col)))

    for area_key, sg in str_groups.items():
        if len(sg) < min_str_count:
            continue
        lg = ltr_groups.get(area_key, pd.DataFrame())

        # Same-store STR cohort (active prior to 2024-09-01)
        s_coh = sg[sg["first_rev_dt"] < "2024-09-01"]
        s_new = sg[sg["first_rev_dt"] >= "2025-09-01"]

        s_prev = float(s_coh["rev_prev_12m"].sum())
        s_curr = float(s_coh["rev_curr_12m"].sum())
        str_ss_occ_yoy = (s_curr - s_prev) / max(s_prev, 1.0) * 100.0 if len(s_coh) >= 10 else 0.0

        s_tot_prev = float(sg["rev_prev_12m"].sum())
        s_tot_curr = float(sg["rev_curr_12m"].sum())
        str_tot_vol_yoy = (s_tot_curr - s_tot_prev) / max(s_tot_prev, 1.0) * 100.0

        est_med_p = float(s_coh["base_price"].median()) if len(s_coh) else float(sg["base_price"].median())
        new_med_p = float(s_new["base_price"].median()) if len(s_new) >= 5 else est_med_p
        str_cohort_rate_spread = (new_med_p / max(est_med_p, 1.0) - 1.0) * 100.0
        str_new_supply_pct = float((sg["first_rev_dt"] >= "2025-09-01").mean()) * 100.0

        str_occ_30 = float(sg["occ_30"].mean()) * 100.0
        str_occ_90 = float(sg["occ_90"].mean()) * 100.0
        str_fill_accel = str_occ_30 - str_occ_90

        # Effective STR annual rate/yield velocity: citywide saturation decay + local cohort rate/demand signal
        str_est_yield_change = city_str_decay_pct + 0.35 * str_ss_occ_yoy

        # LTR metrics in same area
        ltr_count = int(len(lg))
        if ltr_count >= 15:
            l_coh = lg[lg["first_rev_dt"] < "2024-09-01"]
            l_new = lg[lg["first_rev_dt"] >= "2025-09-01"]
            l_prev = float(l_coh["rev_prev_12m"].sum())
            l_curr = float(l_coh["rev_curr_12m"].sum())
            ltr_ss_activity_yoy = (l_curr - l_prev) / max(l_prev, 1.0) * 100.0 if len(l_coh) >= 10 else 0.0

            l_est_med = float(l_coh["monthly_furn"].median()) if len(l_coh) else float(lg["monthly_furn"].median())
            l_new_med = float(l_new["monthly_furn"].median()) if len(l_new) >= 5 else l_est_med
            ltr_cohort_rate_spread = (l_new_med / max(l_est_med, 1.0) - 1.0) * 100.0

            ltr_occ_30 = float(lg["occ_30"].mean()) * 100.0
            ltr_occ_90 = float(lg["occ_90"].mean()) * 100.0
            ltr_fill_accel = ltr_occ_30 - ltr_occ_90
            ltr_med_furn = float(lg["monthly_furn"].median())
            # Area-adjusted post-2023 annual LTR rent pace (Rentals.ca/TRREB -4.33%/yr adjusted by cohort momentum)
            ltr_est_annual_rate_change = float(
                np.clip(city_ltr_post_peak_pct_yr + 0.35 * ltr_cohort_rate_spread, -10.0, 5.0)
            )
        else:
            ltr_ss_activity_yoy = np.nan
            ltr_cohort_rate_spread = np.nan
            ltr_occ_30 = np.nan
            ltr_occ_90 = np.nan
            ltr_fill_accel = np.nan
            ltr_med_furn = np.nan
            ltr_est_annual_rate_change = city_ltr_post_peak_pct_yr

        med_str_rate = float(sg["base_price"].median())
        med_ltr_est = float(sg["estimated_monthly_rent"].median())
        mean_str_occ_l365 = float(sg["estimated_occ_rate"].mean()) * 100.0
        est_monthly_str_rev = med_str_rate * 30.0 * (mean_str_occ_l365 / 100.0)
        str_to_ltr_ratio = est_monthly_str_rev / max(med_ltr_est, 1.0)

        rows.append(
            {
                "area": str(area_key),
                "area_label": DISTRICT_SHORT_NAMES.get(str(area_key), str(area_key)),
                "str_count": int(len(sg)),
                "str_cohort_count": int(len(s_coh)),
                "str_median_rate_cad": round(med_str_rate, 2),
                "str_cohort_rate_spread_pct": round(str_cohort_rate_spread, 2),
                "str_new_supply_share_pct": round(str_new_supply_pct, 2),
                "str_est_annual_yield_change_pct": round(str_est_yield_change, 2),
                "str_occ_l365d_pct": round(mean_str_occ_l365, 2),
                "str_occ_30d_pct": round(str_occ_30, 2),
                "str_occ_90d_pct": round(str_occ_90, 2),
                "str_occ_fill_accel_30_vs_90_pp": round(str_fill_accel, 2),
                "str_same_store_occ_yoy_pct": round(str_ss_occ_yoy, 2),
                "str_total_volume_yoy_pct": round(str_tot_vol_yoy, 2),
                "ltr_count": ltr_count,
                "ltr_median_est_rent_cad": round(med_ltr_est, 2),
                "ltr_median_furnished_rate_cad": round(ltr_med_furn, 2) if not np.isnan(ltr_med_furn) else np.nan,
                "ltr_cohort_rate_spread_pct": round(ltr_cohort_rate_spread, 2) if not np.isnan(ltr_cohort_rate_spread) else np.nan,
                "ltr_est_annual_rate_change_pct": round(ltr_est_annual_rate_change, 2),
                "ltr_city_5yr_cagr_pct": city_ltr_5yr_cagr_pct,
                "ltr_city_post_peak_pace_pct": city_ltr_post_peak_pct_yr,
                "ltr_occ_30d_pct": round(ltr_occ_30, 2) if not np.isnan(ltr_occ_30) else np.nan,
                "ltr_occ_90d_pct": round(ltr_occ_90, 2) if not np.isnan(ltr_occ_90) else np.nan,
                "ltr_occ_fill_accel_30_vs_90_pp": round(ltr_fill_accel, 2) if not np.isnan(ltr_fill_accel) else np.nan,
                "ltr_same_store_activity_yoy_pct": round(ltr_ss_activity_yoy, 2) if not np.isnan(ltr_ss_activity_yoy) else np.nan,
                "str_to_ltr_coverage_ratio": round(str_to_ltr_ratio, 3),
            }
        )

    return pd.DataFrame(rows).sort_values("str_count", ascending=False).reset_index(drop=True)


def compute_area_rate_occupancy_dynamics(
    raw_dir: Path,
    processed_dir: Path,
    district_ref_path: Path = Path("data/reference/toronto_district_rents_2026.json"),
    portfolio_df: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Compute empirical STR & LTR rate and occupancy velocity statistics per Toronto area."""
    raw = pd.read_csv(
        raw_dir / "listings.csv.gz",
        usecols=[
            "id",
            "neighbourhood_cleansed",
            "latitude",
            "longitude",
            "room_type",
            "bedrooms",
            "price",
            "minimum_nights",
            "availability_30",
            "availability_90",
            "first_review",
        ],
        low_memory=False,
    )
    raw["base_price"] = parse_price_series(raw["price"])
    raw["first_rev_dt"] = pd.to_datetime(raw["first_review"], errors="coerce")
    raw["occ_30"] = (1.0 - raw["availability_30"].clip(0, 30) / 30.0).astype(float)
    raw["occ_90"] = (1.0 - raw["availability_90"].clip(0, 90) / 90.0).astype(float)

    clean = pd.read_parquet(processed_dir / "listings_clean.parquet")
    district_ref = json.loads(Path(district_ref_path).read_text())

    # Macro LTR growth pace from Rentals.ca / TRREB index (2021-2026)
    hist_rent = district_ref.get("historical_6yr_toronto_2021_2026", {}).get("rent_index_vs_2026", {})
    r_2021 = float(hist_rent.get("2021", 0.828))
    r_2023 = float(hist_rent.get("2023", 1.142))
    r_2026 = float(hist_rent.get("2026", 1.000))
    city_ltr_5yr_cagr_pct = round(((r_2026 / r_2021) ** (1.0 / 5.0) - 1.0) * 100.0, 2)
    city_ltr_post_peak_pct_yr = round(((r_2026 / r_2023) ** (1.0 / 3.0) - 1.0) * 100.0, 2)

    # Trailing 12-month vs prior 12-month review counts per listing
    rev = pd.read_csv(raw_dir / "reviews.csv", usecols=["listing_id", "date"])
    rev["dt"] = pd.to_datetime(rev["date"], errors="coerce")
    r_prev = (
        rev[(rev["dt"] >= "2024-09-01") & (rev["dt"] < "2025-09-01")]
        .groupby("listing_id")
        .size()
        .rename("rev_prev_12m")
    )
    r_curr = (
        rev[(rev["dt"] >= "2025-09-01") & (rev["dt"] < "2026-09-01")]
        .groupby("listing_id")
        .size()
        .rename("rev_curr_12m")
    )

    str_df = clean.merge(
        raw[["id", "occ_30", "occ_90", "first_rev_dt"]].rename(columns={"id": "listing_id"}),
        on="listing_id",
        how="left",
    )
    str_df = str_df.merge(r_prev, on="listing_id", how="left").merge(r_curr, on="listing_id", how="left")
    str_df["rev_prev_12m"] = str_df["rev_prev_12m"].fillna(0)
    str_df["rev_curr_12m"] = str_df["rev_curr_12m"].fillna(0)

    # Long-term (>= 28 night) Inside Airbnb listings mapped to rental_district
    ltr_df = raw[
        (raw["minimum_nights"] >= 28)
        & raw["base_price"].notna()
        & (raw["base_price"] > 0)
        & raw["latitude"].notna()
        & raw["longitude"].notna()
    ].copy()
    ltr_df["monthly_furn"] = ltr_df["base_price"] * 30.0
    lo, hi = ltr_df["monthly_furn"].quantile([0.01, 0.99]).tolist()
    ltr_df = ltr_df[(ltr_df["monthly_furn"] >= lo) & (ltr_df["monthly_furn"] <= hi)].copy()
    _, lt_dist_codes = interpolate_district_benchmark_rents(ltr_df, district_ref)
    ltr_df["rental_district"] = lt_dist_codes
    ltr_df = ltr_df.merge(
        r_prev, left_on="id", right_index=True, how="left"
    ).merge(
        r_curr, left_on="id", right_index=True, how="left"
    )
    ltr_df["rev_prev_12m"] = ltr_df["rev_prev_12m"].fillna(0)
    ltr_df["rev_curr_12m"] = ltr_df["rev_curr_12m"].fillna(0)

    dist_df = _compute_area_table(
        str_df,
        ltr_df,
        group_col="rental_district",
        min_str_count=1,
        city_str_decay_pct=-4.5,
        city_ltr_post_peak_pct_yr=city_ltr_post_peak_pct_yr,
        city_ltr_5yr_cagr_pct=city_ltr_5yr_cagr_pct,
    )

    # Merge evaluated RL lift by district if portfolio_df is provided
    if portfolio_df is not None and len(portfolio_df):
        p_agg = (
            portfolio_df.groupby("rental_district")
            .agg(
                showcase_eval_count=("listing_id", "count"),
                mean_static_profit_cad=("static_profit", "mean"),
                mean_dqn_revmax_profit_cad=("dqn_revmax_profit", "mean"),
                mean_rl_profit_lift_cad=("profit_lift_vs_static", "mean"),
                mean_rl_rev_lift_pct=("rev_lift_vs_static_pct", "mean"),
                rl_flips_count=("flipped_profitable_vs_static", "sum"),
            )
            .round(2)
            .reset_index()
            .rename(columns={"rental_district": "area"})
        )
        dist_df = dist_df.merge(p_agg, on="area", how="left")

    neigh_df = _compute_area_table(
        str_df,
        ltr_df,
        group_col="neighbourhood_cleansed",
        min_str_count=80,
        city_str_decay_pct=-4.5,
        city_ltr_post_peak_pct_yr=city_ltr_post_peak_pct_yr,
        city_ltr_5yr_cagr_pct=city_ltr_5yr_cagr_pct,
    )

    return {
        "city_macro_benchmarks": {
            "str_saturation_decay_pct_yr": -4.5,
            "ltr_5yr_cagr_2021_2026_pct_yr": city_ltr_5yr_cagr_pct,
            "ltr_post_peak_pace_2023_2026_pct_yr": city_ltr_post_peak_pct_yr,
            "str_same_store_cohort_count": int((str_df["first_rev_dt"] < "2024-09-01").sum()),
            "str_citywide_same_store_occ_yoy_pct": round(
                float(
                    (
                        str_df.loc[str_df["first_rev_dt"] < "2024-09-01", "rev_curr_12m"].sum()
                        - str_df.loc[str_df["first_rev_dt"] < "2024-09-01", "rev_prev_12m"].sum()
                    )
                    / max(
                        float(str_df.loc[str_df["first_rev_dt"] < "2024-09-01", "rev_prev_12m"].sum()),
                        1.0,
                    )
                    * 100.0
                ),
                2,
            ),
        },
        "districts_df": dist_df,
        "neighbourhoods_df": neigh_df,
    }
