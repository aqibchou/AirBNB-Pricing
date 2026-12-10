"""Common-Random-Number (CRN) backtester, arbitrage profitability, and Sharpe ratio engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.agents.baselines import PricingPolicy
from src.env.demand_model import (
    ArbitrageCostConfig,
    DEMAND_REGIMES,
    DemandRegime,
    ListingProfile,
)
from src.env.pricing_env import (
    ANNUAL_CALENDAR_SPECS,
    AirbnbPricingEnv,
    EpisodePath,
    sample_market_path,
)


def sample_annual_paths(
    listing: ListingProfile,
    regime: DemandRegime,
    n_years: int = 12,
    seed: int = 1000,
) -> List[List[EpisodePath]]:
    """Pre-sample n_years × 365 exogenous market paths for apples-to-apples CRN evaluation."""
    rng = np.random.default_rng(seed)
    all_years: List[List[EpisodePath]] = []
    for _ in range(n_years):
        year_paths = [
            sample_market_path(
                listing=listing,
                season=season,
                is_weekend=wknd,
                regime=regime,
                rng=rng,
                month=month,
                day_of_year=doy,
            )
            for doy, month, season, wknd in ANNUAL_CALENDAR_SPECS
        ]
        all_years.append(year_paths)
    return all_years


def simulate_policy_on_annual_paths(
    policy: PricingPolicy,
    listing: ListingProfile,
    annual_paths: List[List[EpisodePath]],
    regime: DemandRegime = DEMAND_REGIMES["base"],
    cost_config: ArbitrageCostConfig = ArbitrageCostConfig(),
    lease_start_month: Optional[int] = None,
    rent_override: Optional[float] = None,
    record_first_year_trajectories: bool = True,
) -> Dict[str, Any]:
    """Evaluate one policy over n_years × 365 CRN nights and compute revenue/profit/Sharpe metrics."""
    n_years = len(annual_paths)
    env = AirbnbPricingEnv([listing], regime=regime, seed=0)

    monthly_lease_arr = np.empty(12, dtype=np.float64)
    monthly_ops_arr = np.empty(12, dtype=np.float64)
    for m in range(1, 13):
        lease = float(rent_override) if rent_override is not None else listing.estimated_monthly_rent
        if lease_start_month is not None and rent_override is None:
            lease *= float(listing.seasonal_lease_asking_index.get(int(lease_start_month), 1.0))
        monthly_lease_arr[m - 1] = lease
        if cost_config.include_utilities_ops:
            util_mult = float(listing.seasonal_utilities_multiplier.get(m, 1.0))
            monthly_ops_arr[m - 1] = (
                listing.monthly_base_ops_cost
                + listing.monthly_base_utilities_cost * util_mult
            )
        else:
            monthly_ops_arr[m - 1] = 0.0
    monthly_fixed_arr = monthly_lease_arr + monthly_ops_arr

    working_capital = float(monthly_fixed_arr.mean()) * cost_config.working_capital_months
    rf_monthly_dollar = working_capital * (cost_config.risk_free_annual_rate / 12.0)
    rf_annual_dollar = working_capital * cost_config.risk_free_annual_rate

    yearly_gross_rev = np.zeros(n_years, dtype=np.float64)
    yearly_airbnb_fee = np.zeros(n_years, dtype=np.float64)
    yearly_cleaning = np.zeros(n_years, dtype=np.float64)
    yearly_net_profit = np.zeros(n_years, dtype=np.float64)
    yearly_occ = np.zeros(n_years, dtype=np.float64)

    monthly_rev_mat = np.zeros((n_years, 12), dtype=np.float64)
    monthly_profit_mat = np.zeros((n_years, 12), dtype=np.float64)
    monthly_occ_mat = np.zeros((n_years, 12), dtype=np.float64)
    month_day_counts = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)

    nightly_records: List[Dict[str, Any]] = []
    first_year_trajectories: List[Dict[str, Any]] = []

    clean_per_night = cost_config.cleaning_cost_per_booked_night
    fee_rate = cost_config.airbnb_fee_rate

    for y_idx, year_paths in enumerate(annual_paths):
        for path in year_paths:
            s = env.reset(listing=listing, path=path)
            done = False
            ep_rev = 0.0
            booked = False
            booked_mult = np.nan
            booked_lead = np.nan
            offered_mults: List[float] = []
            traj_steps: List[Dict[str, Any]] = []

            init_occ = float(path.occupancies[0])
            init_comp_ratio = float(path.competitor_prices[0] / max(listing.base_price, 1.0))

            while not done:
                a = policy.select_action(s)
                ns, r, done, info = env.step(a)
                offered_mults.append(info["multiplier"])
                if record_first_year_trajectories and y_idx == 0:
                    traj_steps.append(info)
                ep_rev += r
                if info["booked"]:
                    booked = True
                    booked_mult = float(info["multiplier"])
                    booked_lead = float(info["days_to_check_in"])
                if ns is not None:
                    s = ns

            m_idx = path.month - 1
            fee = ep_rev * fee_rate
            clean = clean_per_night if booked else 0.0
            monthly_rev_mat[y_idx, m_idx] += ep_rev
            monthly_occ_mat[y_idx, m_idx] += 1.0 if booked else 0.0
            yearly_gross_rev[y_idx] += ep_rev
            yearly_airbnb_fee[y_idx] += fee
            yearly_cleaning[y_idx] += clean
            yearly_occ[y_idx] += 1.0 if booked else 0.0

            nightly_records.append(
                {
                    "year": y_idx,
                    "day_of_year": path.day_of_year,
                    "month": path.month,
                    "season": path.season,
                    "is_weekend": path.is_weekend,
                    "event_shock": path.event_shock,
                    "init_occ": init_occ,
                    "final_occ": float(path.occupancies[-1]),
                    "init_comp_ratio": init_comp_ratio,
                    "mean_comp_ratio": float(path.competitor_prices.mean() / max(listing.base_price, 1.0)),
                    "booked": int(booked),
                    "revenue": ep_rev,
                    "norm_revenue": ep_rev / max(listing.base_price, 1.0),
                    "booked_multiplier": booked_mult,
                    "avg_offered_multiplier": float(np.mean(offered_mults)),
                    "booked_days_before_checkin": booked_lead,
                }
            )
            if record_first_year_trajectories and y_idx == 0:
                first_year_trajectories.append(
                    {
                        "day_of_year": path.day_of_year,
                        "month": path.month,
                        "season": path.season,
                        "is_weekend": path.is_weekend,
                        "event_shock": path.event_shock,
                        "booked": booked,
                        "revenue": ep_rev,
                        "booked_multiplier": None if np.isnan(booked_mult) else booked_mult,
                        "booked_days_before_checkin": None if np.isnan(booked_lead) else int(booked_lead),
                        "steps": traj_steps,
                    }
                )

        for m_idx in range(12):
            m_rev = monthly_rev_mat[y_idx, m_idx]
            m_booked = monthly_occ_mat[y_idx, m_idx]
            m_fee = m_rev * fee_rate
            m_clean = m_booked * clean_per_night
            monthly_profit_mat[y_idx, m_idx] = (
                m_rev - m_fee - m_clean - monthly_fixed_arr[m_idx]
            )
        yearly_net_profit[y_idx] = float(monthly_profit_mat[y_idx].sum())
        yearly_occ[y_idx] /= 365.0

    nightly_df = pd.DataFrame(nightly_records)
    booked_df = nightly_df[nightly_df["booked"] == 1]

    monthly_summary = pd.DataFrame(
        {
            "month": np.arange(1, 13),
            "gross_revenue_mean": monthly_rev_mat.mean(axis=0),
            "gross_revenue_std": monthly_rev_mat.std(axis=0),
            "net_profit_mean": monthly_profit_mat.mean(axis=0),
            "net_profit_std": monthly_profit_mat.std(axis=0),
            "occupancy_rate": monthly_occ_mat.mean(axis=0) / month_day_counts,
            "lease_rent": monthly_lease_arr,
            "utilities_ops": monthly_ops_arr,
            "fixed_cost": monthly_fixed_arr,
        }
    )

    night_rev = nightly_df["revenue"].to_numpy(dtype=np.float64)
    night_mean = float(night_rev.mean())
    night_std = float(night_rev.std())

    flat_mo_rev = monthly_rev_mat.ravel()
    flat_mo_prof = monthly_profit_mat.ravel()
    mo_rev_mean = float(flat_mo_rev.mean())
    mo_rev_std = float(flat_mo_rev.std())
    mo_prof_mean = float(flat_mo_prof.mean())
    mo_prof_std = float(flat_mo_prof.std())

    yr_rev_mean = float(yearly_gross_rev.mean())
    yr_rev_std = float(yearly_gross_rev.std())
    yr_prof_mean = float(yearly_net_profit.mean())
    yr_prof_std = float(yearly_net_profit.std())

    annual_lease_total = float(monthly_lease_arr.sum())
    annual_ops_total = float(monthly_ops_arr.sum())
    annual_fee_mean = float(yearly_airbnb_fee.mean())
    annual_clean_mean = float(yearly_cleaning.mean())
    annual_total_cost = annual_lease_total + annual_ops_total + annual_fee_mean + annual_clean_mean

    metrics = {
        "policy_name": policy.name,
        "annual_gross_revenue": round(yr_rev_mean, 2),
        "annual_gross_revenue_std": round(yr_rev_std, 2),
        "annual_airbnb_fee": round(annual_fee_mean, 2),
        "annual_cleaning_cost": round(annual_clean_mean, 2),
        "annual_lease_rent": round(annual_lease_total, 2),
        "annual_utilities_ops": round(annual_ops_total, 2),
        "annual_total_cost": round(annual_total_cost, 2),
        "annual_net_profit": round(yr_prof_mean, 2),
        "annual_net_profit_std": round(yr_prof_std, 2),
        "monthly_net_profit_mean": round(mo_prof_mean, 2),
        "monthly_net_profit_std": round(mo_prof_std, 2),
        "annual_roi_pct": round(100.0 * yr_prof_mean / max(annual_total_cost, 1.0), 2),
        "occupancy_rate": round(float(yearly_occ.mean()), 4),
        "adr_cad": round(float(booked_df["revenue"].mean()) if len(booked_df) else 0.0, 2),
        "revpar_cad": round(night_mean, 2),
        "nightly_rev_std": round(night_std, 2),
        "avg_booked_multiplier": round(
            float(booked_df["booked_multiplier"].mean()) if len(booked_df) else 0.0, 4
        ),
        "avg_offered_multiplier": round(float(nightly_df["avg_offered_multiplier"].mean()), 4),
        "avg_booking_lead_days": round(
            float(booked_df["booked_days_before_checkin"].mean()) if len(booked_df) else 0.0, 2
        ),
        "nightly_revenue_sharpe": round(night_mean / max(night_std, 1e-6), 4),
        "monthly_revenue_sharpe": round(mo_rev_mean / max(mo_rev_std, 1e-6), 4),
        "annual_mc_revenue_sharpe": round(yr_rev_mean / max(yr_rev_std, 1e-6), 2),
        "monthly_profit_sharpe": round(
            (mo_prof_mean - rf_monthly_dollar) / max(mo_prof_std, 1e-6), 4
        ),
        "annualized_profit_sharpe": round(
            np.sqrt(12.0) * (mo_prof_mean - rf_monthly_dollar) / max(mo_prof_std, 1e-6), 4
        ),
        "annual_mc_profit_sharpe": round(
            (yr_prof_mean - rf_annual_dollar) / max(yr_prof_std, 1e-6), 2
        ),
        "profitable_months_pct": round(float((flat_mo_prof > 0).mean()), 4),
        "profitable_years_pct": round(float((yearly_net_profit > 0).mean()), 4),
    }

    return {
        "metrics": metrics,
        "monthly_summary": monthly_summary,
        "nightly_df": nightly_df,
        "first_year_trajectories": first_year_trajectories,
        "yearly_gross_rev": yearly_gross_rev,
        "yearly_net_profit": yearly_net_profit,
    }


def evaluate_policies_for_listing(
    policies: Dict[str, PricingPolicy],
    listing: ListingProfile,
    regime: DemandRegime = DEMAND_REGIMES["base"],
    cost_config: ArbitrageCostConfig = ArbitrageCostConfig(),
    n_years: int = 12,
    seed: int = 1000,
    lease_start_month: Optional[int] = None,
    rent_override: Optional[float] = None,
    record_first_year_trajectories: bool = True,
) -> Dict[str, Any]:
    """Run all policies on the exact same CRN paths for a listing and compute Oracle capture."""
    annual_paths = sample_annual_paths(listing, regime=regime, n_years=n_years, seed=seed)
    results: Dict[str, Any] = {}
    for key, pol in policies.items():
        results[key] = simulate_policy_on_annual_paths(
            policy=pol,
            listing=listing,
            annual_paths=annual_paths,
            regime=regime,
            cost_config=cost_config,
            lease_start_month=lease_start_month,
            rent_override=rent_override,
            record_first_year_trajectories=record_first_year_trajectories,
        )

    oracle_rev = None
    if "oracle" in results:
        oracle_rev = float(results["oracle"]["metrics"]["annual_gross_revenue"])
    static_rev = (
        float(results["static"]["metrics"]["annual_gross_revenue"])
        if "static" in results
        else None
    )

    summary_rows = []
    for key, res in results.items():
        m = dict(res["metrics"])
        m["policy_key"] = key
        if oracle_rev and oracle_rev > 0:
            m["oracle_capture_pct"] = round(100.0 * m["annual_gross_revenue"] / oracle_rev, 2)
        if static_rev and static_rev > 0:
            m["rev_lift_vs_static_pct"] = round(
                100.0 * (m["annual_gross_revenue"] - static_rev) / static_rev, 2
            )
            m["profit_delta_vs_static"] = round(
                m["annual_net_profit"] - results["static"]["metrics"]["annual_net_profit"], 2
            )
        res["metrics"] = m
        summary_rows.append(m)

    return {
        "listing": listing,
        "regime": regime,
        "summary_df": pd.DataFrame(summary_rows),
        "results": results,
    }


HISTORICAL_TORONTO_RENT_INDEX = {
    2021: 0.828,
    2022: 1.039,
    2023: 1.142,
    2024: 1.079,
    2025: 1.019,
    2026: 1.000,
}
HISTORICAL_TORONTO_OPS_INDEX = {
    2021: 0.840,
    2022: 0.900,
    2023: 0.940,
    2024: 0.965,
    2025: 0.985,
    2026: 1.000,
}
HISTORICAL_TORONTO_MAT_RATE = {
    2021: 0.040,
    2022: 0.040,
    2023: 0.040,
    2024: 0.085,
    2025: 0.085,
    2026: 0.060,
}


@dataclass(frozen=True)
class MultiYearDynamicsConfig:
    """Parameters governing multi-year STR yield decay, rent shifts, and MAT tax changes."""

    horizon_mode: str = "historical_2021_2026"
    n_years: int = 6
    airbnb_yield_decay_rate: float = 0.045
    rent_curve_mode: str = "toronto_historical"
    custom_rent_growth_rate: float = 0.025
    include_toronto_mat_shifts: bool = True


def compute_multi_year_arbitrage_attribution(
    eval_bundle: Dict[str, Any],
    cost_config: ArbitrageCostConfig = ArbitrageCostConfig(),
    dynamics: MultiYearDynamicsConfig = MultiYearDynamicsConfig(),
    agent_key: str = "dqn_revmax",
    baseline_key: str = "static",
) -> Dict[str, Any]:
    """Project and attribute 6-year arbitrage profits with STR yield decay, rent shifts & MAT."""
    results = eval_bundle["results"]
    if agent_key not in results:
        agent_key = next(iter(results))
    if baseline_key not in results:
        baseline_key = next(iter(results))

    n_yrs = max(2, int(dynamics.n_years))
    if dynamics.horizon_mode == "historical_2021_2026":
        years = list(range(2027 - n_yrs, 2027))
    else:
        years = list(range(2026, 2026 + n_yrs))

    str_yield_mults: Dict[int, float] = {}
    rent_indices: Dict[int, float] = {}
    ops_indices: Dict[int, float] = {}
    mat_rates: Dict[int, float] = {}

    decay = float(dynamics.airbnb_yield_decay_rate)
    for idx, yr in enumerate(years):
        if dynamics.horizon_mode == "historical_2021_2026":
            years_before_2026 = 2026 - yr
            str_yield_mults[yr] = float((1.0 + decay) ** years_before_2026)
            if dynamics.rent_curve_mode == "toronto_historical" and yr in HISTORICAL_TORONTO_RENT_INDEX:
                rent_indices[yr] = HISTORICAL_TORONTO_RENT_INDEX[yr]
            elif dynamics.rent_curve_mode == "ontario_guideline":
                rent_indices[yr] = float((1.025) ** (-years_before_2026))
            else:
                g = float(dynamics.custom_rent_growth_rate)
                rent_indices[yr] = float((1.0 + g) ** (-years_before_2026))
            ops_indices[yr] = HISTORICAL_TORONTO_OPS_INDEX.get(
                yr, float(1.03 ** (-years_before_2026))
            )
            mat_rates[yr] = (
                HISTORICAL_TORONTO_MAT_RATE.get(yr, 0.060)
                if dynamics.include_toronto_mat_shifts
                else 0.0
            )
        else:
            str_yield_mults[yr] = float((1.0 - decay) ** idx)
            g = 0.025 if dynamics.rent_curve_mode == "ontario_guideline" else float(
                dynamics.custom_rent_growth_rate
            )
            rent_indices[yr] = float((1.0 + g) ** idx)
            ops_indices[yr] = float((1.025) ** idx)
            mat_rates[yr] = 0.060 if dynamics.include_toronto_mat_shifts else 0.0

    fee_rate = cost_config.airbnb_fee_rate
    mat_ref_2026 = HISTORICAL_TORONTO_MAT_RATE[2026] if dynamics.include_toronto_mat_shifts else 0.0
    mat_deltas = {yr: mat_rates[yr] - mat_ref_2026 for yr in years}

    yearly_policy_rows: List[Dict[str, Any]] = []
    per_policy_yearly: Dict[str, List[Dict[str, Any]]] = {k: [] for k in results}

    for pk, res in results.items():
        m = res["metrics"]
        rev_2026 = float(m["annual_gross_revenue"])
        clean_2026 = float(m["annual_cleaning_cost"])
        lease_2026 = float(m["annual_lease_rent"])
        ops_2026 = float(m["annual_utilities_ops"])
        mc_std_ratio = float(m["annual_gross_revenue_std"]) / max(rev_2026, 1.0)

        for yr in years:
            y_mult = str_yield_mults[yr]
            r_idx = rent_indices[yr]
            o_idx = ops_indices[yr]
            mat_delta = mat_deltas[yr]

            gross_rev = rev_2026 * y_mult
            airbnb_fee = gross_rev * fee_rate
            mat_tax_delta = gross_rev * mat_delta
            cleaning = clean_2026 * o_idx
            lease_rent = lease_2026 * r_idx
            utilities_ops = ops_2026 * o_idx
            total_cost = airbnb_fee + mat_tax_delta + cleaning + lease_rent + utilities_ops
            net_profit = gross_rev - total_cost

            row = {
                "year": yr,
                "policy_key": pk,
                "policy_name": m["policy_name"],
                "str_yield_index": round(y_mult, 4),
                "rent_index": round(r_idx, 4),
                "mat_rate": round(mat_rates[yr], 4),
                "gross_revenue": round(gross_rev, 2),
                "airbnb_fee": round(airbnb_fee, 2),
                "mat_tax": round(mat_tax_delta, 2),
                "cleaning_cost": round(cleaning, 2),
                "lease_rent": round(lease_rent, 2),
                "utilities_ops": round(utilities_ops, 2),
                "net_profit": round(net_profit, 2),
                "roi_pct": round(100.0 * net_profit / max(total_cost, 1.0), 2),
                "est_rev_std": round(gross_rev * mc_std_ratio, 2),
            }
            yearly_policy_rows.append(row)
            per_policy_yearly[pk].append(row)

    yearly_df = pd.DataFrame(yearly_policy_rows)

    y0 = years[0]
    b0 = per_policy_yearly[baseline_key][0]
    b_rev_2026 = float(results[baseline_key]["metrics"]["annual_gross_revenue"])
    b_clean_2026 = float(results[baseline_key]["metrics"]["annual_cleaning_cost"])
    b_lease_2026 = float(results[baseline_key]["metrics"]["annual_lease_rent"])
    b_ops_2026 = float(results[baseline_key]["metrics"]["annual_utilities_ops"])

    attr_rows: List[Dict[str, Any]] = []
    for i, yr in enumerate(years):
        a_row = per_policy_yearly[agent_key][i]
        b_row = per_policy_yearly[baseline_key][i]

        decay_rev_delta = b_rev_2026 * (str_yield_mults[yr] - str_yield_mults[y0])
        str_decay_effect = decay_rev_delta * (1.0 - fee_rate - mat_deltas[y0])
        mat_shift_effect = -b_row["gross_revenue"] * (mat_deltas[yr] - mat_deltas[y0])
        rent_shift_effect = -b_lease_2026 * (rent_indices[yr] - rent_indices[y0])
        ops_shift_effect = -(b_ops_2026 + b_clean_2026) * (ops_indices[yr] - ops_indices[y0])
        rl_policy_alpha = a_row["net_profit"] - b_row["net_profit"]

        reconstructed = (
            b0["net_profit"]
            + str_decay_effect
            + mat_shift_effect
            + rent_shift_effect
            + ops_shift_effect
            + rl_policy_alpha
        )
        attr_rows.append(
            {
                "year": yr,
                "baseline_y0_profit": round(b0["net_profit"], 2),
                "baseline_year_profit": round(b_row["net_profit"], 2),
                "agent_year_profit": round(a_row["net_profit"], 2),
                "str_yield_decay_effect": round(str_decay_effect, 2),
                "mat_tax_shift_effect": round(mat_shift_effect, 2),
                "long_term_rent_shift_effect": round(rent_shift_effect, 2),
                "ops_inflation_shift_effect": round(ops_shift_effect, 2),
                "rl_policy_alpha": round(rl_policy_alpha, 2),
                "reconstructed_agent_profit": round(reconstructed, 2),
                "str_yield_index": round(str_yield_mults[yr], 4),
                "rent_index": round(rent_indices[yr], 4),
                "mat_rate_pct": round(mat_rates[yr] * 100.0, 2),
            }
        )

    attribution_df = pd.DataFrame(attr_rows)

    multi_summary_rows = []
    for pk, rows_list in per_policy_yearly.items():
        profs = np.array([r["net_profit"] for r in rows_list], dtype=np.float64)
        revs = np.array([r["gross_revenue"] for r in rows_list], dtype=np.float64)
        avg_lease = float(np.mean([r["lease_rent"] for r in rows_list]))
        rf_yr = (avg_lease / 12.0) * cost_config.working_capital_months * cost_config.risk_free_annual_rate
        prof_std = float(profs.std(ddof=1)) if len(profs) > 1 else 1.0
        rev_std = float(revs.std(ddof=1)) if len(revs) > 1 else 1.0
        multi_summary_rows.append(
            {
                "policy_key": pk,
                "policy_name": rows_list[0]["policy_name"],
                f"profit_{years[0]}": round(float(profs[0]), 2),
                f"profit_{years[-1]}": round(float(profs[-1]), 2),
                "profit_change_y0_to_end": round(float(profs[-1] - profs[0]), 2),
                "cumulative_6yr_profit": round(float(profs.sum()), 2),
                "profitable_years": f"{int((profs > 0).sum())}/{len(profs)}",
                "multi_year_rev_sharpe": round(float(revs.mean()) / max(rev_std, 1e-6), 2),
                "multi_year_profit_sharpe": round(
                    (float(profs.mean()) - rf_yr) / max(prof_std, 1e-6), 2
                ),
            }
        )

    return {
        "years": years,
        "dynamics": dynamics,
        "yearly_df": yearly_df,
        "attribution_df": attribution_df,
        "multi_summary_df": pd.DataFrame(multi_summary_rows),
    }
