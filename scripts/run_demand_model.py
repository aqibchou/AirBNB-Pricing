"""Run calibration checks and Static (1.00x) demand-model diagnostics across all regimes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.env.demand_model import (
    ACTION_MULTIPLIERS,
    CalibratedDemandModel,
    DEMAND_REGIMES,
    ListingProfile,
    SEASONS,
)
from src.env.pricing_env import (
    ANNUAL_CALENDAR_SPECS,
    AirbnbPricingEnv,
    DQN_STATE_DIM,
    TABULAR_STATE_SHAPE,
    discretize_state,
    encode_dqn_state,
    sample_market_path,
)


def compute_price_response_curves(profiles: List[ListingProfile]) -> Dict[str, Any]:
    """Compute average daily booking probability & expected daily revenue across multipliers."""
    dm = CalibratedDemandModel(DEMAND_REGIMES["base"])
    scenarios = {
        "summer_weekend_tight": ("summer", 1, 10, 0.72),
        "spring_weekday_balanced": ("spring", 0, 10, 0.50),
        "winter_weekday_soft": ("winter", 0, 10, 0.35),
    }
    curves: Dict[str, Any] = {}
    for label, (season, wknd, d, occ) in scenarios.items():
        rows = []
        for mult in ACTION_MULTIPLIERS:
            probs = [
                dm.booking_probability(
                    p, season, wknd, d, occ, p.competitor_base_price, p.base_price * float(mult)
                )
                for p in profiles
            ]
            exp_revs = [
                pr * (p.base_price * float(mult)) for pr, p in zip(probs, profiles)
            ]
            rows.append(
                {
                    "multiplier": float(mult),
                    "mean_booking_prob": round(float(np.mean(probs)), 5),
                    "mean_expected_daily_rev_cad": round(float(np.mean(exp_revs)), 2),
                }
            )
        curves[label] = rows
    return curves


def run_invariant_checks(profiles: List[ListingProfile]) -> Dict[str, bool]:
    """Verify economic monotonicity, regime ordering, and MDP state encodings."""
    p0 = profiles[0]
    dm_base = CalibratedDemandModel(DEMAND_REGIMES["base"])
    dm_sens = CalibratedDemandModel(DEMAND_REGIMES["price_sensitive"])
    dm_slump = CalibratedDemandModel(DEMAND_REGIMES["demand_slump"])

    probs = [
        dm_base.booking_probability(
            p0, "summer", 1, 10, 0.65, p0.competitor_base_price, p0.base_price * float(m)
        )
        for m in ACTION_MULTIPLIERS
    ]
    price_monotonic = bool(all(probs[i] > probs[i + 1] for i in range(len(probs) - 1)))

    p_win = dm_base.booking_probability(p0, "winter", 0, 10, 0.50, p0.competitor_base_price, p0.base_price)
    p_fall = dm_base.booking_probability(p0, "fall", 0, 10, 0.50, p0.competitor_base_price, p0.base_price)
    p_sum = dm_base.booking_probability(p0, "summer", 0, 10, 0.50, p0.competitor_base_price, p0.base_price)
    season_ordering = bool(p_sum > p_fall > p_win)

    p_wkdy = dm_base.booking_probability(p0, "spring", 0, 10, 0.50, p0.competitor_base_price, p0.base_price)
    p_wknd = dm_base.booking_probability(p0, "spring", 1, 10, 0.50, p0.competitor_base_price, p0.base_price)
    weekend_lift = bool(p_wknd > p_wkdy)

    b_base = dm_base.effective_elasticity(p0, "summer", 1, 7, 0.70)
    b_sens = dm_sens.effective_elasticity(p0, "summer", 1, 7, 0.70)
    p_slump = dm_slump.booking_probability(p0, "spring", 0, 10, 0.50, p0.competitor_base_price, p0.base_price)
    regime_shifts_valid = bool((b_sens > b_base) and (p_slump < p_wkdy))

    env = AirbnbPricingEnv(profiles, seed=7)
    st = env.reset(listing=p0, season="summer", is_weekend=1)
    tab_idx = discretize_state(st)
    tab_valid = bool(
        len(tab_idx) == len(TABULAR_STATE_SHAPE)
        and all(0 <= tab_idx[i] < TABULAR_STATE_SHAPE[i] for i in range(len(TABULAR_STATE_SHAPE)))
    )
    dqn_vec = encode_dqn_state(st)
    dqn_valid = bool(dqn_vec.shape == (DQN_STATE_DIM,) and np.isfinite(dqn_vec).all())

    return {
        "price_monotonicity": price_monotonic,
        "season_ordering_summer_gt_fall_gt_winter": season_ordering,
        "weekend_lift": weekend_lift,
        "stress_regime_ordering": regime_shifts_valid,
        "tabular_state_bounds_valid": tab_valid,
        "dqn_state_encoding_valid": dqn_valid,
    }


def simulate_static_regime_summary(
    profiles: List[ListingProfile],
    n_years: int = 2,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Simulate full 365-day calendars at Static 1.00x price across all 4 demand regimes."""
    static_action_idx = int(np.argmin(np.abs(ACTION_MULTIPLIERS - 1.00)))
    regime_results: Dict[str, Any] = {}

    for r_idx, (regime_key, regime) in enumerate(DEMAND_REGIMES.items()):
        rng = np.random.default_rng(seed + r_idx * 100)
        env = AirbnbPricingEnv(profiles, regime=regime, seed=seed + r_idx)

        rows = []
        for prof in profiles:
            for _ in range(n_years):
                for doy, month, season, wknd in ANNUAL_CALENDAR_SPECS:
                    path = sample_market_path(
                        listing=prof,
                        season=season,
                        is_weekend=wknd,
                        regime=regime,
                        rng=rng,
                        month=month,
                        day_of_year=doy,
                    )
                    st = env.reset(listing=prof, path=path)
                    done = False
                    ep_rev = 0.0
                    booked = 0
                    lead_booked = np.nan
                    while not done:
                        ns, r, done, info = env.step(static_action_idx)
                        ep_rev += r
                        if info["booked"]:
                            booked = 1
                            lead_booked = float(info["days_to_check_in"])
                        if ns is not None:
                            st = ns
                    rows.append(
                        {
                            "listing_id": prof.listing_id,
                            "price_tier": prof.price_tier,
                            "season": season,
                            "is_weekend": wknd,
                            "booked": booked,
                            "revenue": ep_rev,
                            "lead_days": lead_booked,
                        }
                    )

        df = pd.DataFrame(rows)
        rev_std = float(df["revenue"].std(ddof=1))
        rev_mean = float(df["revenue"].mean())

        by_season = {}
        for s in SEASONS:
            sub = df[df["season"] == s]
            by_season[s] = {
                "booking_rate": round(float(sub["booked"].mean()), 4),
                "mean_revpar_cad": round(float(sub["revenue"].mean()), 2),
            }

        by_day_type = {}
        for wk, lbl in [(0, "weekday_sun_thu"), (1, "weekend_fri_sat")]:
            sub = df[df["is_weekend"] == wk]
            by_day_type[lbl] = {
                "booking_rate": round(float(sub["booked"].mean()), 4),
                "mean_revpar_cad": round(float(sub["revenue"].mean()), 2),
            }

        by_tier = {}
        for tier in ("budget", "midrange", "premium"):
            sub = df[df["price_tier"] == tier]
            by_tier[tier] = {
                "booking_rate": round(float(sub["booked"].mean()), 4),
                "mean_revpar_cad": round(float(sub["revenue"].mean()), 2),
            }

        annual_rev_per_listing = df.groupby("listing_id")["revenue"].sum() / float(n_years)
        regime_results[regime_key] = {
            "label": regime.label,
            "episodes_simulated": int(len(df)),
            "mean_annual_gross_rev_cad": round(float(annual_rev_per_listing.mean()), 2),
            "overall_occupancy_rate": round(float(df["booked"].mean()), 4),
            "mean_revpar_cad": round(rev_mean, 2),
            "nightly_rev_std_cad": round(rev_std, 2),
            "nightly_rev_sharpe": round(rev_mean / max(rev_std, 1e-6), 4),
            "avg_booking_lead_days": round(float(df["lead_days"].dropna().mean()), 2),
            "by_season": by_season,
            "by_day_type": by_day_type,
            "by_price_tier": by_tier,
        }

    return regime_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate calibrated demand model and simulate Static 1.00x baseline across regimes."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--n-years", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    showcase_df = pd.read_parquet(args.processed_dir / "showcase_listings.parquet")
    priors = json.loads((args.processed_dir / "market_priors.json").read_text())
    profiles = [ListingProfile.from_row(r, priors) for _, r in showcase_df.iterrows()]

    invariants = run_invariant_checks(profiles)
    if not all(invariants.values()):
        raise AssertionError(f"Demand model invariant check failed: {invariants}")

    price_curves = compute_price_response_curves(profiles)
    regime_summary = simulate_static_regime_summary(
        profiles, n_years=args.n_years, seed=args.seed
    )

    out = {
        "showcase_listings_evaluated": len(profiles),
        "n_calendar_years_per_listing": args.n_years,
        "seed": args.seed,
        "invariant_checks": invariants,
        "price_response_curves": price_curves,
        "static_1_00x_regime_summary": regime_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = args.artifacts_dir / "demand_model_results.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("=== DEMAND MODEL INVARIANT CHECKS ===")
    print(json.dumps(invariants, indent=2))
    print("\n=== STATIC (1.00x) DEMAND SIMULATION SUMMARY (42 LISTINGS) ===")
    for k, rec in regime_summary.items():
        print(
            f"  {rec['label']:40s} | Rev=${rec['mean_annual_gross_rev_cad']:8,.0f}/yr | "
            f"Occ={rec['overall_occupancy_rate']:.1%} | Winter={rec['by_season']['winter']['booking_rate']:.1%} | "
            f"Summer={rec['by_season']['summer']['booking_rate']:.1%} | NightSharpe={rec['nightly_rev_sharpe']:.3f}"
        )
    print(f"\nSaved demand model results to {out_path} in {out['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
