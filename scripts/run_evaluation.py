"""Offline full benchmark across all 42 held-out showcase Toronto listings, 4 demand regimes, and area dynamics."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.agents.baselines import (
    ClairvoyantDPOracle,
    PricingPolicy,
    SeasonalHeuristicPolicy,
    StaticBaselinePolicy,
)
from src.agents.double_dqn import DoubleDQNAgent
from src.agents.tabular_q import FuzzyQLearningAgent, TabularQLearningAgent
from src.env.demand_model import ArbitrageCostConfig, DEMAND_REGIMES, ListingProfile
from src.evaluation.area_dynamics import compute_area_rate_occupancy_dynamics
from src.evaluation.attribution import compare_policy_divergence
from src.evaluation.backtest import evaluate_policies_for_listing


_WORKER_POLICIES: Dict[str, PricingPolicy] = {}


def _init_worker(artifacts_dir_str: str) -> None:
    global _WORKER_POLICIES
    ad = Path(artifacts_dir_str)
    _WORKER_POLICIES = {
        "static": StaticBaselinePolicy(),
        "seasonal": SeasonalHeuristicPolicy(),
        "tabular_q": TabularQLearningAgent.load(ad / "tabular_q.npz"),
        "fuzzy_q": FuzzyQLearningAgent.load(ad / "fuzzy_q.npz"),
        "dqn_revmax": DoubleDQNAgent.load(ad / "double_dqn_revmax.pt"),
        "dqn_risk_averse": DoubleDQNAgent.load(ad / "double_dqn_risk_averse.pt"),
    }


def _eval_one_listing(
    task: Tuple[ListingProfile, str, int, int, ArbitrageCostConfig]
) -> Dict[str, Any]:
    listing, regime_key, n_yrs, seed, cost_cfg = task
    regime = DEMAND_REGIMES[regime_key]
    policies = dict(_WORKER_POLICIES)
    policies["oracle"] = ClairvoyantDPOracle(regime=regime)

    ev = evaluate_policies_for_listing(
        policies=policies,
        listing=listing,
        regime=regime,
        cost_config=cost_cfg,
        n_years=n_yrs,
        seed=seed,
        record_first_year_trajectories=False,
    )
    metrics_map = {k: ev["results"][k]["metrics"] for k in policies}
    portfolio_row = None
    if regime_key == "base":
        m_st = metrics_map["static"]
        m_se = metrics_map["seasonal"]
        m_tq = metrics_map["tabular_q"]
        m_fq = metrics_map["fuzzy_q"]
        m_dr = metrics_map["dqn_revmax"]
        m_dv = metrics_map["dqn_risk_averse"]
        m_or = metrics_map["oracle"]
        div = compare_policy_divergence(
            policies["dqn_revmax"], policies["dqn_risk_averse"], listing
        )
        portfolio_row = {
            "listing_id": listing.listing_id,
            "name": listing.name,
            "neighbourhood": listing.neighbourhood,
            "rental_district": listing.rental_district,
            "room_type": listing.room_type,
            "bedrooms": listing.bedrooms,
            "price_tier": listing.price_tier,
            "base_price": listing.base_price,
            "competitor_base_price": listing.competitor_base_price,
            "price_to_peer_ratio": listing.price_to_peer_ratio,
            "estimated_monthly_rent": listing.estimated_monthly_rent,
            "monthly_fixed_cost": listing.monthly_fixed_cost,
            "static_rev": m_st["annual_gross_revenue"],
            "seasonal_rev": m_se["annual_gross_revenue"],
            "tabular_q_rev": m_tq["annual_gross_revenue"],
            "fuzzy_q_rev": m_fq["annual_gross_revenue"],
            "dqn_revmax_rev": m_dr["annual_gross_revenue"],
            "dqn_risk_rev": m_dv["annual_gross_revenue"],
            "oracle_rev": m_or["annual_gross_revenue"],
            "static_profit": m_st["annual_net_profit"],
            "seasonal_profit": m_se["annual_net_profit"],
            "fuzzy_q_profit": m_fq["annual_net_profit"],
            "dqn_revmax_profit": m_dr["annual_net_profit"],
            "dqn_risk_profit": m_dv["annual_net_profit"],
            "static_profit_sharpe": m_st["annualized_profit_sharpe"],
            "seasonal_profit_sharpe": m_se["annualized_profit_sharpe"],
            "fuzzy_q_profit_sharpe": m_fq["annualized_profit_sharpe"],
            "dqn_revmax_profit_sharpe": m_dr["annualized_profit_sharpe"],
            "dqn_risk_profit_sharpe": m_dv["annualized_profit_sharpe"],
            "static_rev_sharpe": m_st["nightly_revenue_sharpe"],
            "dqn_revmax_rev_sharpe": m_dr["nightly_revenue_sharpe"],
            "dqn_risk_rev_sharpe": m_dv["nightly_revenue_sharpe"],
            "dqn_revmax_occ": m_dr["occupancy_rate"],
            "dqn_risk_occ": m_dv["occupancy_rate"],
            "dqn_revmax_oracle_pct": m_dr.get("oracle_capture_pct", 0.0),
            "dqn_risk_oracle_pct": m_dv.get("oracle_capture_pct", 0.0),
            "rev_lift_vs_static_pct": m_dr.get("rev_lift_vs_static_pct", 0.0),
            "profit_lift_vs_static": round(
                m_dr["annual_net_profit"] - m_st["annual_net_profit"], 2
            ),
            "flipped_profitable_vs_static": int(
                (m_st["annual_net_profit"] <= 0) and (m_dr["annual_net_profit"] > 0)
            ),
            "pct_risk_prices_lower": div["pct_risk_lower"],
        }
    return {
        "regime_key": regime_key,
        "metrics_map": metrics_map,
        "portfolio_row": portfolio_row,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run comprehensive held-out benchmark, arbitrage screening, and area dynamics."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--n-years-base", type=int, default=6)
    parser.add_argument("--n-years-stress", type=int, default=4)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    showcase_df = pd.read_parquet(args.processed_dir / "showcase_listings.parquet")
    priors = json.loads((args.processed_dir / "market_priors.json").read_text())
    listings = [ListingProfile.from_row(r, priors) for _, r in showcase_df.iterrows()]
    cost_cfg = ArbitrageCostConfig()

    policy_keys = [
        "static",
        "seasonal",
        "tabular_q",
        "fuzzy_q",
        "dqn_revmax",
        "dqn_risk_averse",
        "oracle",
    ]
    regime_summaries: Dict[str, Any] = {}
    portfolio_rows: List[Dict[str, Any]] = []

    print(f"Evaluating {len(listings)} unseen Toronto listings across 4 regimes using {args.workers} workers...")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.artifacts_dir),),
    ) as pool:
        for r_idx, (regime_key, regime) in enumerate(DEMAND_REGIMES.items()):
            n_yrs = args.n_years_base if regime_key == "base" else args.n_years_stress
            tasks = [
                (listing, regime_key, n_yrs, args.seed + r_idx * 1000 + i, cost_cfg)
                for i, listing in enumerate(listings)
            ]
            outputs = list(pool.map(_eval_one_listing, tasks))

            per_policy_metrics: Dict[str, List[Dict[str, Any]]] = {k: [] for k in policy_keys}
            for out in outputs:
                for k in policy_keys:
                    per_policy_metrics[k].append(out["metrics_map"][k])
                if out["portfolio_row"] is not None:
                    portfolio_rows.append(out["portfolio_row"])

            agg_rows = []
            for k in policy_keys:
                mdf = pd.DataFrame(per_policy_metrics[k])
                agg_rows.append(
                    {
                        "policy_key": k,
                        "policy_name": str(mdf["policy_name"].iloc[0]),
                        "mean_annual_gross_rev": round(float(mdf["annual_gross_revenue"].mean()), 2),
                        "mean_annual_net_profit": round(float(mdf["annual_net_profit"].mean()), 2),
                        "mean_occupancy": round(float(mdf["occupancy_rate"].mean()), 4),
                        "mean_adr": round(float(mdf["adr_cad"].mean()), 2),
                        "mean_revpar": round(float(mdf["revpar_cad"].mean()), 2),
                        "mean_nightly_rev_std": round(float(mdf["nightly_rev_std"].mean()), 2),
                        "mean_nightly_rev_sharpe": round(float(mdf["nightly_revenue_sharpe"].mean()), 4),
                        "mean_monthly_rev_sharpe": round(float(mdf["monthly_revenue_sharpe"].mean()), 4),
                        "mean_annualized_profit_sharpe": round(
                            float(mdf["annualized_profit_sharpe"].mean()), 4
                        ),
                        "mean_oracle_capture_pct": round(
                            float(mdf["oracle_capture_pct"].mean()) if "oracle_capture_pct" in mdf else 100.0,
                            2,
                        ),
                        "profitable_listings_count": int((mdf["annual_net_profit"] > 0).sum()),
                        "profitable_listings_pct": round(
                            float((mdf["annual_net_profit"] > 0).mean()), 4
                        ),
                        "avg_booking_lead_days": round(float(mdf["avg_booking_lead_days"].mean()), 2),
                        "avg_booked_multiplier": round(float(mdf["avg_booked_multiplier"].mean()), 4),
                    }
                )
            regime_summaries[regime_key] = {
                "label": regime.label,
                "n_years_per_listing": n_yrs,
                "policies": agg_rows,
            }
            print(f"\n=== REGIME: {regime.label} (42 unseen Toronto listings × {n_yrs} yrs) ===")
            for r in agg_rows:
                print(
                    f"  {r['policy_name']:34s} | Rev=${r['mean_annual_gross_rev']:8,.0f} "
                    f"({r['mean_oracle_capture_pct']:5.1f}% Orac) | Profit=${r['mean_annual_net_profit']:7,.0f} | "
                    f"Occ={r['mean_occupancy']:.1%} | NightSharpe={r['mean_nightly_rev_sharpe']:.3f} | "
                    f"ProfSharpe={r['mean_annualized_profit_sharpe']:+.2f} | Profitable={r['profitable_listings_count']}/42"
                )

    portfolio_df = pd.DataFrame(portfolio_rows).sort_values(
        "dqn_revmax_profit_sharpe", ascending=False
    )
    portfolio_df.to_parquet(args.artifacts_dir / "portfolio_arbitrage.parquet", index=False)

    # Compute area-level STR & LTR rate and occupancy velocity statistics
    area_dyn = compute_area_rate_occupancy_dynamics(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        district_ref_path=Path("data/reference/toronto_district_rents_2026.json"),
        portfolio_df=portfolio_df,
    )
    dist_df = area_dyn["districts_df"]
    neigh_df = area_dyn["neighbourhoods_df"]
    dist_df.to_parquet(args.artifacts_dir / "area_dynamics_districts.parquet", index=False)
    neigh_df.to_parquet(args.artifacts_dir / "area_dynamics_neighbourhoods.parquet", index=False)

    print("\n=== AREA-LEVEL STR & LTR RATE AND OCCUPANCY CHANGE STATISTICS (10 DISTRICTS) ===")
    for _, row in dist_df.iterrows():
        print(
            f"  {row['area_label']:28s} | STR=${row['str_median_rate_cad']:5.0f} ({row['str_cohort_rate_spread_pct']:+5.1f}% new) "
            f"| STR Occ={row['str_occ_l365d_pct']:4.1f}% (YoY {row['str_same_store_occ_yoy_pct']:+5.1f}%, 30d-90d {row['str_occ_fill_accel_30_vs_90_pp']:+4.1f}pp) "
            f"| LTR=${row['ltr_median_est_rent_cad']:5.0f}/mo ({row['ltr_est_annual_rate_change_pct']:+5.1f}%/yr) "
            f"| LTR 90dOcc={row['ltr_occ_90d_pct']:4.1f}% (+{row['ltr_occ_fill_accel_30_vs_90_pp']:.1f}pp)"
        )

    eval_out = {
        "evaluated_listings": len(listings),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "cost_config": {
            "airbnb_fee_rate": cost_cfg.airbnb_fee_rate,
            "cleaning_fee_per_stay": cost_cfg.cleaning_fee_per_stay,
            "avg_stay_nights": cost_cfg.avg_stay_nights,
            "cleaning_cost_per_booked_night": cost_cfg.cleaning_cost_per_booked_night,
            "include_utilities_ops": cost_cfg.include_utilities_ops,
            "risk_free_annual_rate": cost_cfg.risk_free_annual_rate,
        },
        "arbitrage_flips_vs_static": int(portfolio_df["flipped_profitable_vs_static"].sum()),
        "regimes": regime_summaries,
        "area_dynamics": {
            "city_macro_benchmarks": area_dyn["city_macro_benchmarks"],
            "districts": dist_df.to_dict(orient="records"),
            "top_neighbourhoods": neigh_df.to_dict(orient="records"),
        },
    }
    with (args.artifacts_dir / "evaluation_results.json").open("w") as f:
        json.dump(eval_out, f, indent=2)
    print(
        f"\nSaved portfolio arbitrage table, multi-regime evaluation & area dynamics to {args.artifacts_dir}/ "
        f"in {eval_out['elapsed_seconds']}s."
    )


if __name__ == "__main__":
    main()
