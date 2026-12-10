"""Dynamic Toronto long-term rental rate estimator (District Benchmarks + Hedonic ML).

Combines two empirical data sources so every Airbnb listing gets an individualized,
neighborhood- and amenity-specific monthly long-term lease estimate:
  1. Official 2025-2026 Toronto district unfurnished asking rents compiled from
     TRREB MLS (C01, C02, C08, W01, E01), Rentals.ca / liv.rent, and CMHC zones,
     spatially interpolated across (latitude, longitude).
  2. A Gradient-Boosted Hedonic Rent Model (HistGradientBoostingRegressor) trained
     on 8,400+ real Toronto long-term (minimum_nights >= 28) Inside Airbnb listings
     using structural attributes (bedrooms, bathrooms, accommodates, property type),
     location, and parsed amenities (parking, laundry, AC, gym, pool, dishwasher,
     balcony, elevator) to capture within-neighborhood property premiums/discounts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score


UNION_STATION_LAT = 43.6453
UNION_STATION_LON = -79.3806
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = 111.32 * float(np.cos(np.deg2rad(UNION_STATION_LAT)))


def extract_hedonic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build 23 structural, spatial, and amenity features for hedonic rent modeling."""
    am = df["amenities"].fillna("").astype(str).str.lower()
    pt = df["property_type"].fillna("").astype(str).str.lower()
    rt = df["room_type"].fillna("").astype(str)

    lat = df["latitude"].astype(float)
    lon = df["longitude"].astype(float)
    dist_dt = np.sqrt(
        ((lat - UNION_STATION_LAT) * KM_PER_DEG_LAT) ** 2
        + ((lon - UNION_STATION_LON) * KM_PER_DEG_LON) ** 2
    )

    feats = pd.DataFrame(index=df.index)
    feats["bedrooms"] = df["bedrooms"].fillna(1.0).clip(0.0, 6.0)
    feats["bathrooms"] = df["bathrooms"].fillna(1.0).clip(0.5, 5.0)
    feats["accommodates"] = df["accommodates"].fillna(2.0).clip(1.0, 12.0)
    feats["beds"] = df["beds"].fillna(1.0).clip(1.0, 10.0)
    feats["lat"] = lat
    feats["lon"] = lon
    feats["dist_downtown_km"] = dist_dt
    feats["is_entire_home"] = (rt == "Entire home/apt").astype(float)
    feats["is_private_room"] = (rt == "Private room").astype(float)
    feats["is_house_townhouse"] = pt.str.contains(
        "home|house|townhouse|villa|bungalow|cottage"
    ).astype(float)
    feats["is_condo_loft"] = pt.str.contains("condo|loft").astype(float)
    feats["is_basement_suite"] = pt.str.contains("basement|guest suite").astype(float)
    feats["has_parking"] = am.str.contains("parking|garage").astype(float)
    feats["has_washer"] = am.str.contains("washer").astype(float)
    feats["has_dryer"] = am.str.contains("dryer").astype(float)
    feats["has_ac"] = am.str.contains("air conditioning|central air").astype(float)
    feats["has_gym"] = am.str.contains("gym|exercise equipment").astype(float)
    feats["has_pool"] = am.str.contains("pool").astype(float)
    feats["has_dishwasher"] = am.str.contains("dishwasher").astype(float)
    feats["has_balcony_patio"] = am.str.contains("balcony|patio|backyard").astype(float)
    feats["has_elevator"] = am.str.contains("elevator").astype(float)
    feats["amenity_count"] = (am.str.count(",") + 1).clip(1, 100).astype(float)
    feats["review_scores_location"] = df["review_scores_location"].fillna(4.8)
    return feats


def interpolate_district_benchmark_rents(
    df: pd.DataFrame,
    district_ref: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute spatially interpolated TRREB/Rentals.ca/CMHC district asking rent & nearest district code."""
    districts = district_ref["districts"]
    d_lats = np.array([d["lat"] for d in districts], dtype=np.float64)
    d_lons = np.array([d["lon"] for d in districts], dtype=np.float64)
    d_codes = [d["code"] for d in districts]

    lats = df["latitude"].to_numpy(dtype=np.float64)[:, None]
    lons = df["longitude"].to_numpy(dtype=np.float64)[:, None]

    dists_km = np.sqrt(
        ((lats - d_lats[None, :]) * KM_PER_DEG_LAT) ** 2
        + ((lons - d_lons[None, :]) * KM_PER_DEG_LON) ** 2
    )
    nearest_idx = np.argmin(dists_km, axis=1)
    nearest_codes = np.array([d_codes[i] for i in nearest_idx], dtype=object)

    # Smooth Gaussian spatial kernel (sigma=3.0 km) across Toronto districts
    weights = np.exp(-0.5 * (dists_km / 3.0) ** 2) + 1e-6
    weights /= weights.sum(axis=1, keepdims=True)

    br_caps = df["bedrooms"].fillna(1.0).clip(0, 4).round().astype(int).to_numpy()
    rtypes = df["room_type"].astype(str).to_numpy()

    entire_table = np.array(
        [
            [float(d["rents_entire_by_br"][str(br)]) for br in range(5)]
            for d in districts
        ],
        dtype=np.float64,
    )
    priv_vec = np.array([float(d["rents_private_room"]) for d in districts], dtype=np.float64)

    district_rents = np.empty(len(df), dtype=np.float64)
    for i in range(len(df)):
        w = weights[i]
        rt = rtypes[i]
        br = int(br_caps[i])
        if rt == "Private room":
            scale = 1.0 if br <= 1 else (1.18 if br == 2 else 1.32)
            district_rents[i] = float(np.dot(w, priv_vec)) * scale
        elif rt == "Shared room":
            district_rents[i] = float(np.dot(w, priv_vec)) * 0.72
        else:
            district_rents[i] = float(np.dot(w, entire_table[:, br]))

    return district_rents, nearest_codes


def estimate_dynamic_long_term_rents(
    raw_df: pd.DataFrame,
    target_df: pd.DataFrame,
    district_ref_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train hedonic ML rent estimator on long-term Toronto listings and calibrate to district benchmarks."""
    district_ref = json.loads(Path(district_ref_path).read_text())

    # 1. Prepare 8,400+ real Toronto long-term (min_nights >= 28) training listings
    lt = raw_df[
        (raw_df["minimum_nights"] >= 28)
        & raw_df["base_price"].notna()
        & (raw_df["base_price"] > 0)
        & raw_df["latitude"].notna()
        & raw_df["longitude"].notna()
    ].copy()
    lt["monthly_furn"] = lt["base_price"] * 30.0
    lo, hi = lt["monthly_furn"].quantile([0.01, 0.99]).tolist()
    lt = lt[(lt["monthly_furn"] >= lo) & (lt["monthly_furn"] <= hi)].copy()

    X_lt = extract_hedonic_features(lt)
    y_lt = np.log(lt["monthly_furn"].to_numpy(dtype=np.float64))

    model = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2 = cross_val_score(model, X_lt, y_lt, cv=cv, scoring="r2")
    cv_mae = -cross_val_score(model, X_lt, y_lt, cv=cv, scoring="neg_mean_absolute_error")
    model.fit(X_lt, y_lt)

    # 2. Predict furnished monthly rate for both long-term comps and short-term targets
    lt_pred_furn = np.exp(model.predict(X_lt))
    lt_dist_rent, lt_dist_code = interpolate_district_benchmark_rents(lt, district_ref)

    X_target = extract_hedonic_features(target_df)
    target_pred_furn = np.exp(model.predict(X_target))
    target_dist_rent, target_dist_code = interpolate_district_benchmark_rents(
        target_df, district_ref
    )

    # 3. Compute district + room_type + bedroom-specific furnished-to-unfurnished conversion ratio
    lt_cal = pd.DataFrame(
        {
            "district": lt_dist_code,
            "room_type": lt["room_type"].astype(str).to_numpy(),
            "br_cap": lt["bedrooms"].fillna(1.0).clip(0, 4).round().astype(int).to_numpy(),
            "pred_furn": lt_pred_furn,
            "dist_rent": lt_dist_rent,
        }
    )
    lt_cal["unfurn_ratio"] = lt_cal["dist_rent"] / np.maximum(lt_cal["pred_furn"], 500.0)

    grp_ratio = (
        lt_cal.groupby(["district", "room_type", "br_cap"])["unfurn_ratio"]
        .agg(["count", "median"])
        .reset_index()
    )
    rt_br_ratio = (
        lt_cal.groupby(["room_type", "br_cap"])["unfurn_ratio"]
        .median()
        .reset_index()
        .rename(columns={"unfurn_ratio": "fallback_ratio"})
    )
    global_ratio = float(lt_cal["unfurn_ratio"].median())

    t_cal = pd.DataFrame(
        {
            "district": target_dist_code,
            "room_type": target_df["room_type"].astype(str).to_numpy(),
            "br_cap": target_df["bedrooms"].fillna(1.0).clip(0, 4).round().astype(int).to_numpy(),
        }
    )
    t_cal = t_cal.merge(grp_ratio, on=["district", "room_type", "br_cap"], how="left")
    t_cal = t_cal.merge(rt_br_ratio, on=["room_type", "br_cap"], how="left")
    ratio = np.where(
        t_cal["count"].fillna(0) >= 8,
        t_cal["median"].fillna(global_ratio),
        t_cal["fallback_ratio"].fillna(global_ratio),
    )

    hedonic_unfurn = target_pred_furn * ratio
    prop_factor = np.clip(hedonic_unfurn / np.maximum(target_dist_rent, 400.0), 0.72, 1.48)
    est_monthly_rent = np.round(target_dist_rent * prop_factor, 2)

    br_arr = target_df["bedrooms"].fillna(1.0).clip(0, 4).round().astype(int).to_numpy()
    rtypes = target_df["room_type"].astype(str).to_numpy()
    has_ac = X_target["has_ac"].to_numpy()
    is_house = X_target["is_house_townhouse"].to_numpy()

    base_ops = np.empty(len(target_df), dtype=np.float64)
    base_util = np.empty(len(target_df), dtype=np.float64)
    for i, (rt, br) in enumerate(zip(rtypes, br_arr)):
        if rt == "Private room":
            base_ops[i] = 90.0
            base_util[i] = 65.0
        elif rt == "Shared room":
            base_ops[i] = 60.0
            base_util[i] = 45.0
        else:
            base_ops[i] = 175.0 + 45.0 * int(br) + (35.0 if is_house[i] else 0.0)
            base_util[i] = 105.0 + 45.0 * int(br) + (30.0 if is_house[i] else 0.0) + (15.0 if has_ac[i] else 0.0)

    monthly_ops = np.round(base_ops + base_util, 2)
    monthly_fixed = np.round(est_monthly_rent + monthly_ops, 2)

    out = target_df.copy()
    out["rental_district"] = target_dist_code
    out["district_benchmark_rent"] = np.round(target_dist_rent, 2)
    out["hedonic_property_factor"] = np.round(prop_factor, 4)
    out["spatial_rent_index"] = np.round(
        est_monthly_rent / np.maximum(np.median(est_monthly_rent), 1.0), 4
    )
    out["estimated_monthly_rent"] = est_monthly_rent
    out["monthly_base_ops_cost"] = np.round(base_ops, 2)
    out["monthly_base_utilities_cost"] = np.round(base_util, 2)
    out["monthly_ops_cost"] = monthly_ops
    out["monthly_fixed_cost"] = monthly_fixed

    out["bathrooms"] = X_target["bathrooms"].round(1)
    out["has_parking"] = X_target["has_parking"].astype(int)
    out["has_in_unit_laundry"] = ((X_target["has_washer"] > 0) & (X_target["has_dryer"] > 0)).astype(int)
    out["has_gym_or_pool"] = ((X_target["has_gym"] > 0) | (X_target["has_pool"] > 0)).astype(int)
    out["has_balcony_patio"] = X_target["has_balcony_patio"].astype(int)
    out["is_basement_suite"] = X_target["is_basement_suite"].astype(int)

    summary = {
        "method": "Two-Stage Dynamic Rent Model (TRREB/Rentals.ca/CMHC District Benchmarks + HistGradientBoosting Hedonic Model)",
        "long_term_training_samples": int(len(lt)),
        "hedonic_cv_r2_mean": round(float(cv_r2.mean()), 4),
        "hedonic_cv_r2_std": round(float(cv_r2.std()), 4),
        "hedonic_cv_log_mae": round(float(cv_mae.mean()), 4),
        "num_districts": len(district_ref["districts"]),
        "estimated_monthly_rent_median": round(float(np.median(est_monthly_rent)), 2),
        "estimated_monthly_rent_mean": round(float(np.mean(est_monthly_rent)), 2),
        "estimated_monthly_rent_q25": round(float(np.quantile(est_monthly_rent, 0.25)), 2),
        "estimated_monthly_rent_q75": round(float(np.quantile(est_monthly_rent, 0.75)), 2),
        "hedonic_factor_q10": round(float(np.quantile(prop_factor, 0.10)), 3),
        "hedonic_factor_q90": round(float(np.quantile(prop_factor, 0.90)), 3),
        "seasonal_lease_asking_index": district_ref["seasonal_lease_asking_index"],
        "seasonal_utilities_multiplier": district_ref["seasonal_utilities_multiplier"],
    }
    return out, summary
