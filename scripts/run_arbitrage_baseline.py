"""Evaluate Static (1.00x) rental arbitrage baseline using the two-stage long-term rent model."""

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
    ArbitrageCostConfig,
    DEMAND_REGIMES,
    ListingProfile,
)
from src.env.pricing_env import ANNUAL_CALENDAR_SPECS, AirbnbPricingEnv, sample_market_path


def evaluate_static_arbitrage(
    profiles: List[ListingProfile],
    cost_cfg: ArbitrageCostConfig,
    n_years: int = 4,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Simulate Static 1.00x rental arbitrage P&L across showcase listings."""
    regime = DEMAND_REGIMES["base"]
    static_action = int(np.argmin(np.abs(ACTION_MULTIPLIERS - 1.00)))
    env = AirbnbPricingEnv(profiles, regime=regime, seed=seed)

    listing_rows: List[Dict[str, Any]] = []
    clean_per_night = cost_cfg.cleaning_cost_per_booked_night
    fee_rate = cost_cfg.airbnb_fee_rate

    for idx, prof in enumerate(profiles):
        rng = np.random.default_rng(seed + idx)
        monthly_lease = prof.estimated_monthly_rent
        monthly_ops = np.array(
            [
                prof.monthly_base_ops_cost
                + prof.monthly_base_utilities_cost * float(prof.seasonal_utilities_multiplier.get(m, 1.0))
                if cost_cfg.include_utilities_ops
                else 0.0
                for m in range(1, 13)
            ],
            dtype=np.float64,
        )
        monthly_fixed = monthly_lease + monthly_ops
        working_cap = float(monthly_fixed.mean()) * cost_cfg.working_capital_months
        rf_monthly = working_cap * (cost_cfg.risk_free_annual_rate / 12.0)

        yr_revs = np.zeros(n_years, dtype=np.float64)
        yr_profits = np.zeros(n_years, dtype=np.float64)
        yr_occs = np.zeros(n_years, dtype=np.float64)
        mo_profits = np.zeros((n_years, 12), dtype=np.float64)

        for y in range(n_years):
            mo_rev = np.zeros(12, dtype=np.float64)
            mo_booked = np.zeros(12, dtype=np.float64)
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
                booked = 0.0
                while not done:
                    ns, r, done, info = env.step(static_action)
                    ep_rev += r
                    if info["booked"]:
                        booked = 1.0
                    if ns is not None:
                        st = ns
                m_idx = month - 1
                mo_rev[m_idx] += ep_rev
                mo_booked[m_idx] += booked

            mo_profit = mo_rev * (1.0 - fee_rate) - clean_per_night * mo_booked - monthly_fixed
            mo_profits[y] = mo_profit
            yr_revs[y] = float(mo_rev.sum())
            yr_profits[y] = float(mo_profit.sum())
            yr_occs[y] = float(mo_booked.sum() / 365.0)

        flat_mo_prof = mo_profits.reshape(-1)
        mo_std = float(flat_mo_prof.std(ddof=1))
        ann_profit_sharpe = (
            math_sqrt_12 := float(np.sqrt(12.0))
        ) * (float(flat_mo_prof.mean()) - rf_monthly) / max(mo_std, 1e-6)
        _ = math_sqrt_12

        listing_rows.append(
            {
                "listing_id": prof.listing_id,
                "name": prof.name,
                "neighbourhood": prof.neighbourhood,
                "rental_district": prof.rental_district,
                "room_type": prof.room_type,
                "base_price": prof.base_price,
                "estimated_monthly_rent": prof.estimated_monthly_rent,
                "annual_lease_rent": round(monthly_lease * 12.0, 2),
                "annual_utilities_ops": round(float(monthly_ops.sum()), 2),
                "annual_gross_revenue": round(float(yr_revs.mean()), 2),
                "annual_net_profit": round(float(yr_profits.mean()), 2),
                "occupancy_rate": round(float(yr_occs.mean()), 4),
                "annualized_profit_sharpe": round(float(ann_profit_sharpe), 4),
            }
        )

    df = pd.DataFrame(listing_rows).sort_values("annual_net_profit")
    return {
        "evaluated_listings": len(df),
        "n_years_per_listing": n_years,
        "mean_annual_gross_revenue": round(float(df["annual_gross_revenue"].mean()), 2),
        "mean_annual_lease_rent": round(float(df["annual_lease_rent"].mean()), 2),
        "mean_annual_net_profit": round(float(df["annual_net_profit"].mean()), 2),
        "mean_occupancy_rate": round(float(df["occupancy_rate"].mean()), 4),
        "mean_annualized_profit_sharpe": round(float(df["annualized_profit_sharpe"].mean()), 4),
        "profitable_listings_count": int((df["annual_net_profit"] > 0).sum()),
        "unprofitable_listings_count": int((df["annual_net_profit"] <= 0).sum()),
        "lowest_profit_listings": df.head(6).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize Toronto long-term rent estimates and Static 1.00x rental arbitrage baseline."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--n-years", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    clean_df = pd.read_parquet(args.processed_dir / "listings_clean.parquet")
    showcase_df = pd.read_parquet(args.processed_dir / "showcase_listings.parquet")
    priors = json.loads((args.processed_dir / "market_priors.json").read_text())

    profiles = [ListingProfile.from_row(r, priors) for _, r in showcase_df.iterrows()]
    cost_cfg = ArbitrageCostConfig()
    static_arb = evaluate_static_arbitrage(profiles, cost_cfg, n_years=args.n_years, seed=args.seed)

    district_df = (
        clean_df.groupby("rental_district")
        .agg(
            listing_count=("listing_id", "count"),
            median_str_nightly=("base_price", "median"),
            median_est_monthly_rent=("estimated_monthly_rent", "median"),
            median_hedonic_factor=("hedonic_property_factor", "median"),
        )
        .round(2)
        .sort_values("listing_count", ascending=False)
        .reset_index()
    )

    out = {
        "rent_model_summary": {
            k: v for k, v in priors["rent_interpolation"].items()
            if k not in ("seasonal_lease_asking_index", "seasonal_utilities_multiplier")
        },
        "district_summary": district_df.to_dict(orient="records"),
        "static_arbitrage_baseline": static_arb,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = args.artifacts_dir / "rent_arbitrage_baseline.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("=== LONG-TERM RENT MODEL SUMMARY ===")
    print(json.dumps(out["rent_model_summary"], indent=2))
    print("\n=== STATIC (1.00x) RENTAL ARBITRAGE BASELINE (42 SHOWCASE LISTINGS) ===")
    print(
        f"  Mean Rev=${static_arb['mean_annual_gross_revenue']:,.0f}/yr | "
        f"Mean Lease=${static_arb['mean_annual_lease_rent']:,.0f}/yr | "
        f"Mean Net Profit=${static_arb['mean_annual_net_profit']:,.0f}/yr | "
        f"Profitable={static_arb['profitable_listings_count']}/{static_arb['evaluated_listings']} | "
        f"Profit Sharpe={static_arb['mean_annualized_profit_sharpe']:+.3f}"
    )
    print(f"Saved results to {out_path} in {out['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
