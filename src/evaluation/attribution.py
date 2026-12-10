"""Decomposed Win/Loss Attribution and Risk-Neutral vs. Risk-Averse Policy Divergence Engine."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.agents.baselines import PricingPolicy
from src.env.demand_model import ACTION_MULTIPLIERS, ListingProfile, SEASONS
from src.env.pricing_env import PricingState


def _tag_regimes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["day_type"] = np.where(out["is_weekend"] == 1, "Weekend (Fri/Sat)", "Weekday (Sun-Thu)")
    out["occ_regime"] = pd.cut(
        out["final_occ"],
        bins=[-1.0, 0.48, 0.72, 2.0],
        labels=["Soft Market (<48% Occ)", "Balanced (48-72% Occ)", "Tight / Event (>72% Occ)"],
    ).astype(str)
    out["comp_regime"] = pd.cut(
        out["mean_comp_ratio"],
        bins=[-1.0, 0.92, 1.12, 100.0],
        labels=["Peers Below Base (<0.92x)", "Peers Near Base (0.92-1.12x)", "Peers Above Base (>1.12x)"],
    ).astype(str)
    return out


def compute_win_loss_attribution(
    agent_result: Dict[str, Any],
    baseline_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Decompose CRN paired night outcomes between an RL agent and a baseline."""
    a_df = _tag_regimes(agent_result["nightly_df"])
    b_df = baseline_result["nightly_df"]

    paired = pd.DataFrame(
        {
            "year": a_df["year"],
            "day_of_year": a_df["day_of_year"],
            "month": a_df["month"],
            "season": a_df["season"],
            "day_type": a_df["day_type"],
            "occ_regime": a_df["occ_regime"],
            "comp_regime": a_df["comp_regime"],
            "event_shock": a_df["event_shock"],
            "agent_booked": a_df["booked"],
            "base_booked": b_df["booked"],
            "agent_rev": a_df["revenue"],
            "base_rev": b_df["revenue"],
            "agent_mult": a_df["booked_multiplier"],
            "base_mult": b_df["booked_multiplier"],
            "agent_avg_mult": a_df["avg_offered_multiplier"],
            "base_avg_mult": b_df["avg_offered_multiplier"],
            "agent_lead": a_df["booked_days_before_checkin"],
            "base_lead": b_df["booked_days_before_checkin"],
        }
    )
    paired["rev_delta"] = paired["agent_rev"] - paired["base_rev"]
    n_years = max(1, int(paired["year"].nunique()))

    mechanisms: List[str] = []
    for ab, bb, ar, br, al, bl in zip(
        paired["agent_booked"],
        paired["base_booked"],
        paired["agent_rev"],
        paired["base_rev"],
        paired["agent_lead"],
        paired["base_lead"],
    ):
        delta = ar - br
        if ab == 1 and bb == 0:
            mechanisms.append("WIN: Discount Rescue (Booked Empty Night)")
        elif ab == 0 and bb == 1:
            mechanisms.append("LOSS: Overpriced & Expired Unsold")
        elif ab == 0 and bb == 0:
            mechanisms.append("TIE: Both Expired Unsold")
        elif abs(delta) < 1e-6:
            mechanisms.append("TIE: Same Price & Booked")
        elif delta > 0:
            if not np.isnan(al) and not np.isnan(bl) and al < bl - 2:
                mechanisms.append("WIN: Patience Paid Off (Held Higher)")
            else:
                mechanisms.append("WIN: Scarcity Premium Captured")
        else:
            mechanisms.append("LOSS: Discounted Below Baseline")

    paired["mechanism"] = mechanisms

    def _agg_by(col: str) -> pd.DataFrame:
        g = (
            paired.groupby(col, observed=False)
            .agg(
                nights_per_year=("rev_delta", lambda s: len(s) / n_years),
                annual_rev_delta=("rev_delta", lambda s: float(s.sum()) / n_years),
                mean_night_delta=("rev_delta", "mean"),
                agent_occ=("agent_booked", "mean"),
                base_occ=("base_booked", "mean"),
                agent_avg_mult=("agent_avg_mult", "mean"),
                base_avg_mult=("base_avg_mult", "mean"),
                win_rate=("rev_delta", lambda s: float((s > 1e-6).mean())),
                loss_rate=("rev_delta", lambda s: float((s < -1e-6).mean())),
            )
            .reset_index()
        )
        g["occ_delta_pp"] = (g["agent_occ"] - g["base_occ"]) * 100.0
        return g

    by_season = _agg_by("season")
    by_season["season"] = pd.Categorical(by_season["season"], categories=list(SEASONS), ordered=True)
    by_season = by_season.sort_values("season").reset_index(drop=True)

    by_day_type = _agg_by("day_type")
    by_occ = _agg_by("occ_regime")
    by_comp = _agg_by("comp_regime")

    mech_df = (
        paired.groupby("mechanism")
        .agg(
            nights_per_year=("rev_delta", lambda s: len(s) / n_years),
            annual_rev_delta=("rev_delta", lambda s: float(s.sum()) / n_years),
            mean_night_delta=("rev_delta", "mean"),
        )
        .sort_values("annual_rev_delta", ascending=False)
        .reset_index()
    )

    a_trajs = agent_result.get("first_year_trajectories", [])
    b_trajs = baseline_result.get("first_year_trajectories", [])
    y1_examples: List[Dict[str, Any]] = []
    if a_trajs and b_trajs and len(a_trajs) == len(b_trajs):
        y1_paired = paired[paired["year"] == 0].reset_index(drop=True)
        for idx in range(len(a_trajs)):
            at = a_trajs[idx]
            bt = b_trajs[idx]
            delta = float(at["revenue"] - bt["revenue"])
            if abs(delta) < 1e-6:
                continue
            mech = str(y1_paired.loc[idx, "mechanism"])
            occ_reg = str(y1_paired.loc[idx, "occ_regime"])
            comp_reg = str(y1_paired.loc[idx, "comp_regime"])
            explanation = _build_night_explanation(at, bt, mech, occ_reg, comp_reg)
            y1_examples.append(
                {
                    "day_of_year": at["day_of_year"],
                    "month": at["month"],
                    "season": at["season"],
                    "is_weekend": at["is_weekend"],
                    "rev_delta": round(delta, 2),
                    "agent_rev": round(float(at["revenue"]), 2),
                    "base_rev": round(float(bt["revenue"]), 2),
                    "mechanism": mech,
                    "occ_regime": occ_reg,
                    "comp_regime": comp_reg,
                    "explanation": explanation,
                    "agent_traj": at,
                    "base_traj": bt,
                }
            )

    top_wins = sorted(
        [e for e in y1_examples if e["rev_delta"] > 0],
        key=lambda x: x["rev_delta"],
        reverse=True,
    )[:6]
    top_losses = sorted(
        [e for e in y1_examples if e["rev_delta"] < 0],
        key=lambda x: x["rev_delta"],
    )[:6]

    total_annual_delta = float(paired["rev_delta"].sum()) / n_years
    best_season_row = by_season.loc[by_season["annual_rev_delta"].idxmax()]
    worst_season_row = by_season.loc[by_season["annual_rev_delta"].idxmin()]
    top_win_mech = mech_df.iloc[0]
    loss_mechs = mech_df[mech_df["annual_rev_delta"] < 0]
    top_loss_mech = loss_mechs.iloc[-1] if len(loss_mechs) else None

    bullets = [
        (
            f"**Overall Revenue Impact:** `{total_annual_delta:+,.0f} CAD/yr` vs. baseline "
            f"(wins on `{100*(paired['rev_delta']>1e-6).mean():.1f}%` of nights, "
            f"loses on `{100*(paired['rev_delta']<-1e-6).mean():.1f}%`, ties on remainder)."
        ),
        (
            f"**Strongest Season:** `{str(best_season_row['season']).title()}` "
            f"(`{best_season_row['annual_rev_delta']:+,.0f} CAD/yr`, "
            f"occupancy `{best_season_row['occ_delta_pp']:+.1f} pp`, "
            f"avg offered `{best_season_row['agent_avg_mult']:.2f}x` vs `{best_season_row['base_avg_mult']:.2f}x`)."
        ),
        (
            f"**Primary Win Driver:** `{top_win_mech['mechanism']}` contributed "
            f"`{top_win_mech['annual_rev_delta']:+,.0f} CAD/yr` across "
            f"`{top_win_mech['nights_per_year']:.1f}` nights/yr."
        ),
    ]
    if top_loss_mech is not None:
        bullets.append(
            f"**Primary Loss Mode:** `{top_loss_mech['mechanism']}` cost "
            f"`{top_loss_mech['annual_rev_delta']:+,.0f} CAD/yr` across "
            f"`{top_loss_mech['nights_per_year']:.1f}` nights/yr — "
            f"weakest season is `{str(worst_season_row['season']).title()}` "
            f"(`{worst_season_row['annual_rev_delta']:+,.0f} CAD/yr`)."
        )

    return {
        "total_annual_rev_delta": round(total_annual_delta, 2),
        "by_season": by_season,
        "by_day_type": by_day_type,
        "by_occ_regime": by_occ,
        "by_comp_regime": by_comp,
        "by_mechanism": mech_df,
        "top_wins": top_wins,
        "top_losses": top_losses,
        "summary_bullets": bullets,
    }


def _build_night_explanation(
    agent_traj: Dict[str, Any],
    base_traj: Dict[str, Any],
    mechanism: str,
    occ_regime: str,
    comp_regime: str,
) -> str:
    day_label = "Weekend" if agent_traj["is_weekend"] else "Weekday"
    header = f"Day {agent_traj['day_of_year']} ({agent_traj['season'].title()} {day_label} | {occ_regime} | {comp_regime})"
    a_steps = agent_traj["steps"]
    b_steps = base_traj["steps"]
    a_init = a_steps[0]["multiplier"] if a_steps else 1.0
    a_end = a_steps[-1]["multiplier"] if a_steps else 1.0
    b_end = b_steps[-1]["multiplier"] if b_steps else 1.0

    if agent_traj["booked"] and not base_traj["booked"]:
        return (
            f"{header}: Agent adjusted from {a_init:.2f}x to {a_end:.2f}x and converted "
            f"{agent_traj['booked_days_before_checkin']}d before check-in for ${agent_traj['revenue']:.0f}, "
            f"while baseline held at {b_end:.2f}x and expired unsold ($0)."
        )
    if not agent_traj["booked"] and base_traj["booked"]:
        return (
            f"{header}: Agent priced aggressively ({a_init:.2f}x -> {a_end:.2f}x) and expired unsold ($0), "
            f"whereas baseline booked {base_traj['booked_days_before_checkin']}d out at {b_end:.2f}x for ${base_traj['revenue']:.0f}."
        )
    delta = agent_traj["revenue"] - base_traj["revenue"]
    if delta > 0:
        return (
            f"{header}: Agent captured ${agent_traj['revenue']:.0f} ({a_end:.2f}x, {agent_traj['booked_days_before_checkin']}d out) "
            f"vs baseline's ${base_traj['revenue']:.0f} ({b_end:.2f}x, {base_traj['booked_days_before_checkin']}d out) -> +${delta:.0f}."
        )
    return (
        f"{header}: Agent locked in ${agent_traj['revenue']:.0f} ({a_end:.2f}x, {agent_traj['booked_days_before_checkin']}d out), "
        f"trailing baseline's ${base_traj['revenue']:.0f} ({b_end:.2f}x, {base_traj['booked_days_before_checkin']}d out) by ${delta:.0f}."
    )


def compare_policy_divergence(
    revmax_policy: PricingPolicy,
    risk_averse_policy: PricingPolicy,
    listing: ListingProfile,
) -> Dict[str, Any]:
    """Map exact state-space policy differences between Revenue-Max and Risk-Averse agents."""
    rows: List[Dict[str, Any]] = []
    days_grid = [30, 24, 18, 12, 8, 5, 3, 1]
    occ_grid = [0.25, 0.45, 0.65, 0.85]
    comp_ratios = [0.85, 1.00, 1.20]

    for season in SEASONS:
        for wknd in (0, 1):
            for d in days_grid:
                for occ in occ_grid:
                    for cr in comp_ratios:
                        st = PricingState(
                            season=season,
                            is_weekend=wknd,
                            days_to_check_in=d,
                            occupancy=occ,
                            occupancy_delta=0.01,
                            competitor_price=listing.base_price * cr,
                            listing=listing,
                        )
                        m_rev = float(ACTION_MULTIPLIERS[revmax_policy.select_action(st)])
                        m_risk = float(ACTION_MULTIPLIERS[risk_averse_policy.select_action(st)])
                        rows.append(
                            {
                                "season": season,
                                "is_weekend": wknd,
                                "days_to_check_in": d,
                                "occupancy": occ,
                                "comp_ratio": cr,
                                "revmax_mult": m_rev,
                                "risk_averse_mult": m_risk,
                                "mult_diff": m_risk - m_rev,
                            }
                        )

    grid_df = pd.DataFrame(rows)
    return {
        "grid_df": grid_df,
        "pct_risk_lower": round(float((grid_df["mult_diff"] < -1e-6).mean()), 4),
        "pct_same": round(float((grid_df["mult_diff"].abs() <= 1e-6).mean()), 4),
        "pct_risk_higher": round(float((grid_df["mult_diff"] > 1e-6).mean()), 4),
        "mean_mult_diff": round(float(grid_df["mult_diff"].mean()), 4),
        "by_lead_time": grid_df.groupby("days_to_check_in")[
            ["revmax_mult", "risk_averse_mult", "mult_diff"]
        ]
        .mean()
        .reset_index(),
        "by_season": grid_df.groupby("season")[
            ["revmax_mult", "risk_averse_mult", "mult_diff"]
        ]
        .mean()
        .reindex(list(SEASONS))
        .reset_index(),
        "by_occupancy": grid_df.groupby("occupancy")[
            ["revmax_mult", "risk_averse_mult", "mult_diff"]
        ]
        .mean()
        .reset_index(),
    }
