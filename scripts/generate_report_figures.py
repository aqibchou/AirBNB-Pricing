"""Export publication-quality matplotlib figures for the COMP 3106 project report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.baselines import ClairvoyantDPOracle, SeasonalHeuristicPolicy, StaticBaselinePolicy
from src.agents.double_dqn import DoubleDQNAgent
from src.agents.tabular_q import FuzzyQLearningAgent, TabularQLearningAgent
from src.env.demand_model import (
    ACTION_MULTIPLIERS,
    ArbitrageCostConfig,
    DEMAND_REGIMES,
    ListingProfile,
)
from src.env.fuzzy import FUZZY_LEAD_LABELS, FUZZY_LEAD_LUT
from src.env.pricing_env import PricingState
from src.evaluation.backtest import (
    MultiYearDynamicsConfig,
    compute_multi_year_arbitrage_attribution,
    evaluate_policies_for_listing,
)


plt.rcParams.update(
    {
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def plot_training_curves(training_summary: dict, fuzzy_summary: dict | None, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax = axes[0]
    curves = [
        ("Crisp Tabular Q", training_summary.get("tabular_q_history", []), "#6366F1"),
        (
            "Fuzzy Q-Learning (FQL)",
            fuzzy_summary.get("fuzzy_q_history", []) if fuzzy_summary else training_summary.get("fuzzy_q_history", []),
            "#06B6D4",
        ),
        ("Double DQN (Rev-Max)", training_summary.get("double_dqn_revmax_history", []), "#10B981"),
        ("Double DQN (Risk-Averse)", training_summary.get("double_dqn_risk_averse_history", []), "#F59E0B"),
    ]
    for label, hist, color in curves:
        if not hist:
            continue
        xs = np.linspace(0, 100, len(hist))
        ys = [h["mean_norm_revenue"] for h in hist]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label=label, color=color)

    val_comp = training_summary.get("val_comparison", {})
    for b_label, b_key, ls, col in [
        ("Static Baseline", "Static Baseline (1.00x)", "--", "#64748B"),
        ("Seasonal Heuristic", "Seasonal + Weekend Heuristic", "-.", "#EC4899"),
        ("DP Oracle Upper Bound", "Clairvoyant DP Oracle", ":", "#0F172A"),
    ]:
        if b_key in val_comp:
            ax.axhline(
                val_comp[b_key]["mean_norm_revenue"],
                linestyle=ls,
                linewidth=1.5,
                color=col,
                label=b_label,
            )
    ax.set_xlabel("Training Progress (%)")
    ax.set_ylabel("Validation Mean Normalized Revenue (E[R / base_price])")
    ax.set_title("RL Learning Curves vs. Baselines & DP Oracle")
    ax.legend(fontsize=8, loc="lower right")

    ax2 = axes[1]
    sweep = training_summary.get("lambda_sweep", [])
    if sweep:
        stds = [r["std_norm_revenue"] for r in sweep]
        revs = [r["mean_norm_revenue"] for r in sweep]
        lams = [r["lambda"] for r in sweep]
        sharpes = [r["episode_rev_sharpe"] for r in sweep]
        sc = ax2.scatter(stds, revs, c=sharpes, cmap="viridis", s=110, zorder=4, edgecolors="black")
        ax2.plot(stds, revs, linestyle="--", color="#94A3B8", zorder=2)
        for st, rv, lm, sh in zip(stds, revs, lams, sharpes):
            dx = -54 if st > max(stds) - 0.004 else 7
            dy = -14 if lm == 0 else (7 if lm != 0.70 else 6)
            ax2.annotate(
                f"λ={lm:.2f}\n(S={sh:.2f})",
                (st, rv),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8,
            )
        ax2.margins(x=0.14, y=0.12)
        cb = plt.colorbar(sc, ax=ax2)
        cb.set_label("Episode Revenue Sharpe")
    ax2.set_xlabel("Nightly Normalized Revenue Std Dev (Lower = Safer)")
    ax2.set_ylabel("Expected Normalized Revenue (Higher = Better)")
    ax2.set_title("Mean-Variance Risk-Return Frontier (λ Sweep)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_training_and_pareto.png", bbox_inches="tight")
    plt.close(fig)


def plot_multi_regime_comparison(eval_results: dict, out_dir: Path) -> None:
    regimes = eval_results["regimes"]
    regime_keys = list(regimes.keys())
    policy_order = ["static", "seasonal", "tabular_q", "fuzzy_q", "dqn_revmax", "dqn_risk_averse", "oracle"]
    colors = {
        "static": "#94A3B8",
        "seasonal": "#EC4899",
        "tabular_q": "#6366F1",
        "fuzzy_q": "#06B6D4",
        "dqn_revmax": "#10B981",
        "dqn_risk_averse": "#F59E0B",
        "oracle": "#0F172A",
    }
    short_names = {
        "static": "Static",
        "seasonal": "Seasonal",
        "tabular_q": "Crisp Tab Q",
        "fuzzy_q": "Fuzzy Q (FQL)",
        "dqn_revmax": "DQN Rev-Max",
        "dqn_risk_averse": "DQN Risk-Averse",
        "oracle": "DP Oracle",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    x = np.arange(len(regime_keys))
    width = 0.115

    for ax_idx, (metric_key, ylabel, title) in enumerate(
        [
            ("mean_oracle_capture_pct", "Oracle Revenue Capture (%)", "Expected Revenue Capture Across Stress Regimes"),
            ("mean_nightly_rev_sharpe", "Nightly Revenue Sharpe Ratio", "Risk-Adjusted Revenue Sharpe Across Stress Regimes"),
        ]
    ):
        ax = axes[ax_idx]
        for i, pk in enumerate(policy_order):
            vals = []
            for rk in regime_keys:
                pol_map = {p["policy_key"]: p for p in regimes[rk]["policies"]}
                vals.append(pol_map[pk][metric_key])
            offset = (i - (len(policy_order) - 1) / 2) * width
            ax.bar(x + offset, vals, width=width, label=short_names[pk], color=colors[pk])
        ax.set_xticks(x)
        ax.set_xticklabels([regimes[rk]["label"].split(" (")[0] for rk in regime_keys], rotation=12, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ax_idx == 0:
            ax.set_ylim(60, 105)
        ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_multi_regime_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def plot_policy_heatmaps(
    listing: ListingProfile,
    dqn_rev: DoubleDQNAgent,
    dqn_risk: DoubleDQNAgent,
    out_dir: Path,
) -> None:
    days = list(range(30, 0, -2))
    occs = np.linspace(0.20, 0.90, 15)

    def _grid_for(policy, season: str, wknd: int) -> np.ndarray:
        mat = np.zeros((len(occs), len(days)))
        for oi, o in enumerate(occs):
            for di, d in enumerate(days):
                st = PricingState(
                    season=season,
                    is_weekend=wknd,
                    days_to_check_in=d,
                    occupancy=float(o),
                    occupancy_delta=0.01,
                    competitor_price=listing.competitor_base_price,
                    listing=listing,
                )
                mat[oi, di] = ACTION_MULTIPLIERS[policy.select_action(st)]
        return mat

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True, sharey=True)
    panels = [
        (0, 0, dqn_rev, "summer", 1, "Double DQN (Rev-Max) — Summer Weekend"),
        (0, 1, dqn_risk, "summer", 1, "Double DQN (Risk-Averse) — Summer Weekend"),
        (1, 0, dqn_rev, "winter", 0, "Double DQN (Rev-Max) — Winter Weekday"),
        (1, 1, dqn_risk, "winter", 0, "Double DQN (Risk-Averse) — Winter Weekday"),
    ]
    im = None
    for r, c, pol, seas, wk, title in panels:
        mat = _grid_for(pol, seas, wk)
        im = axes[r, c].imshow(
            mat,
            origin="lower",
            aspect="auto",
            vmin=0.70,
            vmax=1.50,
            cmap="RdYlGn",
        )
        axes[r, c].set_title(title, fontsize=10)
        axes[r, c].set_xticks(range(0, len(days), 2))
        axes[r, c].set_xticklabels([str(days[i]) for i in range(0, len(days), 2)])
        axes[r, c].set_yticks(range(0, len(occs), 3))
        axes[r, c].set_yticklabels([f"{occs[i]:.0%}" for i in range(0, len(occs), 3)])
        if r == 1:
            axes[r, c].set_xlabel("Days to Check-In (30 → 1)")
        if c == 0:
            axes[r, c].set_ylabel("Local Market Occupancy")

    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Chosen Price Multiplier (× Base Price)")
    fig.suptitle(
        f"Policy Comparison: Revenue-Max vs. Risk-Averse ({listing.neighbourhood}, Base=${listing.base_price:.0f})",
        fontsize=11,
        y=0.98,
    )
    fig.savefig(out_dir / "fig3_policy_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def plot_arbitrage_scatter(portfolio_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    flips = portfolio_df["flipped_profitable_vs_static"] == 1
    ax.scatter(
        portfolio_df.loc[~flips, "static_profit"],
        portfolio_df.loc[~flips, "dqn_revmax_profit"],
        c=portfolio_df.loc[~flips, "dqn_risk_profit_sharpe"],
        cmap="coolwarm",
        s=75,
        alpha=0.85,
        edgecolors="black",
        linewidth=0.5,
        label="Held-out Listings",
    )
    if flips.any():
        ax.scatter(
            portfolio_df.loc[flips, "static_profit"],
            portfolio_df.loc[flips, "dqn_revmax_profit"],
            color="#10B981",
            marker="*",
            s=220,
            edgecolors="black",
            label="Flipped Unprofitable → Profitable by RL",
            zorder=5,
        )
    lims = [
        min(portfolio_df["static_profit"].min(), portfolio_df["dqn_revmax_profit"].min()) - 1500,
        max(portfolio_df["static_profit"].max(), portfolio_df["dqn_revmax_profit"].max()) + 1500,
    ]
    ax.plot(lims, lims, "--", color="#64748B", linewidth=1.2, label="Break-Even vs Static (y = x)")
    ax.axhline(0, color="#DC2626", linestyle=":", linewidth=1.1)
    ax.axvline(0, color="#DC2626", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Annual Net Arbitrage Profit — Static Pricing (CAD)")
    ax.set_ylabel("Annual Net Arbitrage Profit — Double DQN Rev-Max (CAD)")
    ax.set_title("Toronto Rental Arbitrage Profitability: Static vs. Double DQN (42 Unseen Listings)")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_arbitrage_profit_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fuzzy_vs_crisp(
    listing: ListingProfile,
    tab_agent: TabularQLearningAgent,
    fuzzy_agent: FuzzyQLearningAgent,
    dqn_rev: DoubleDQNAgent,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    ax = axes[0]
    ds = np.arange(1, 31)
    for k, lbl in enumerate(FUZZY_LEAD_LABELS):
        ax.plot(ds, FUZZY_LEAD_LUT[1:, k], linewidth=2.2, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel("Days to Check-In (30 → 1)")
    ax.set_ylabel("Membership Degree μ_k(d)")
    ax.set_title("5-Set Ruspini Fuzzy Partition on days_to_check_in")
    ax.set_ylim(-0.05, 1.28)
    ax.legend(fontsize=8, loc="upper center", ncol=3, frameon=True)

    ax2 = axes[1]
    days = list(range(30, 0, -1))
    for lbl, pol, col, ls in [
        ("Crisp Tabular Q (Step Discontinuities)", tab_agent, "#6366F1", "--"),
        ("Fuzzy Q-Learning (Smooth Blend)", fuzzy_agent, "#06B6D4", "-"),
        ("Double DQN (Continuous MLP)", dqn_rev, "#10B981", ":"),
    ]:
        vals = []
        for d in days:
            st = PricingState(
                season="spring",
                is_weekend=0,
                days_to_check_in=d,
                occupancy=0.55,
                occupancy_delta=0.01,
                competitor_price=listing.competitor_base_price,
                listing=listing,
            )
            vals.append(float(np.max(pol.action_values(st))) * listing.base_price)
        ax2.plot(days, vals, linewidth=2.3, linestyle=ls, color=col, label=lbl)
    ax2.invert_xaxis()
    ax2.set_xlabel("Days to Check-In (30 → 1)")
    ax2.set_ylabel("Estimated State Value V(s) (CAD)")
    ax2.set_title("Crisp vs. Fuzzy Q-Learning Value Smoothness")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_fuzzy_vs_crisp.png", bbox_inches="tight")
    plt.close(fig)


def plot_six_year_decay_and_rent_shift(
    listing: ListingProfile,
    dqn_rev: DoubleDQNAgent,
    dqn_risk: DoubleDQNAgent,
    out_dir: Path,
) -> None:
    policies = {
        "static": StaticBaselinePolicy(),
        "seasonal": SeasonalHeuristicPolicy(),
        "dqn_revmax": dqn_rev,
        "dqn_risk_averse": dqn_risk,
        "oracle": ClairvoyantDPOracle(regime=DEMAND_REGIMES["base"]),
    }
    cost_cfg = ArbitrageCostConfig()
    ev = evaluate_policies_for_listing(
        policies=policies,
        listing=listing,
        regime=DEMAND_REGIMES["base"],
        cost_config=cost_cfg,
        n_years=6,
        seed=2026,
        record_first_year_trajectories=False,
    )
    my = compute_multi_year_arbitrage_attribution(
        eval_bundle=ev,
        cost_config=cost_cfg,
        dynamics=MultiYearDynamicsConfig(
            horizon_mode="historical_2021_2026",
            n_years=6,
            airbnb_yield_decay_rate=0.045,
            rent_curve_mode="toronto_historical",
            include_toronto_mat_shifts=True,
        ),
        agent_key="dqn_revmax",
        baseline_key="static",
    )
    ydf = my["yearly_df"]
    adf = my["attribution_df"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ax = axes[0]
    styles = [
        ("static", "Static Baseline", "#64748B", "--"),
        ("seasonal", "Seasonal Heuristic", "#EC4899", "-."),
        ("dqn_revmax", "Double DQN (Rev-Max)", "#10B981", "-"),
        ("dqn_risk_averse", "Double DQN (Risk-Averse)", "#F59E0B", "-"),
        ("oracle", "DP Oracle", "#0F172A", ":"),
    ]
    for pk, lbl, col, ls in styles:
        sub = ydf[ydf["policy_key"] == pk]
        ax.plot(sub["year"], sub["net_profit"], marker="o", linewidth=2.2, linestyle=ls, color=col, label=lbl)
    ax.axhline(0, color="#DC2626", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Year (Historical Toronto 6-Year Cycle)")
    ax.set_ylabel("Annual Net Arbitrage Profit (CAD)")
    ax.set_title("6-Year Arbitrage Profit Under Yield Decay & Rent Shifts")
    ax.legend(fontsize=8, loc="lower left")

    ax2 = axes[1]
    years = adf["year"].to_numpy()
    pos_bottom = np.zeros(len(years))
    neg_bottom = np.zeros(len(years))
    components = [
        ("str_yield_decay_effect", "STR Yield Decay (-4.5%/yr)", "#EF4444"),
        ("long_term_rent_shift_effect", "Toronto Rent Shift (2021→2026)", "#F59E0B"),
        ("mat_tax_shift_effect", "Toronto MAT Shift (4%→8.5%→6%)", "#A855F7"),
        ("ops_inflation_shift_effect", "Ops/Cleaning Inflation", "#64748B"),
        ("rl_policy_alpha", "RL Dynamic Pricing Alpha", "#10B981"),
    ]
    for col_name, lbl, col_hex in components:
        vals = adf[col_name].to_numpy(dtype=np.float64)
        bottoms = np.where(vals >= 0, pos_bottom, neg_bottom)
        ax2.bar(years, vals, bottom=bottoms, color=col_hex, width=0.58, label=lbl)
        pos_bottom = np.where(vals >= 0, pos_bottom + vals, pos_bottom)
        neg_bottom = np.where(vals < 0, neg_bottom + vals, neg_bottom)
    ax2.axhline(0, color="#0F172A", linewidth=0.9)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Profit Attribution vs. 2021 Static Baseline (CAD)")
    ax2.set_title("Exact Additive 6-Year Profit Attribution Decomposition")
    ax2.legend(fontsize=7.8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_six_year_decay_and_rent_shift.png", bbox_inches="tight")
    plt.close(fig)


def plot_area_rate_occupancy_dynamics(dist_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot area-level STR vs. LTR rate change and occupancy velocity across Toronto districts."""
    df = dist_df.sort_values("str_same_store_occ_yoy_pct").reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)

    # Left: Annual Rate Change / Yield Pace (% / yr)
    ax1 = axes[0]
    ax1.barh(
        y + h / 2,
        df["str_est_annual_yield_change_pct"],
        height=h,
        color="#10B981",
        label="STR Annual Yield Pace (% / yr)",
    )
    ax1.barh(
        y - h / 2,
        df["ltr_est_annual_rate_change_pct"],
        height=h,
        color="#F59E0B",
        label="LTR Annual Rent Pace (% / yr, Post-2023)",
    )
    ax1.axvline(0, color="#0F172A", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["area_label"], fontsize=9)
    ax1.set_xlabel("Estimated Annual Rate / Yield Change (% / yr)")
    ax1.set_title("STR Yield vs. LTR Rent Change Pace by District", pad=26)
    ax1.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)

    # Right: Occupancy Velocity (STR Same-Store YoY % & 30d-90d Fill Acceleration pp)
    ax2 = axes[1]
    ax2.barh(
        y + h / 2,
        df["str_same_store_occ_yoy_pct"],
        height=h,
        color="#6366F1",
        label="STR Same-Store Occ YoY (%)",
    )
    ax2.barh(
        y - h / 2,
        df["str_occ_fill_accel_30_vs_90_pp"],
        height=h,
        color="#06B6D4",
        label="STR 30d vs. 90d Fill Accel (+pp)",
    )
    ax2.axvline(0, color="#0F172A", linewidth=0.9)
    ax2.set_xlabel("Occupancy Velocity (% YoY / +pp Fill Acceleration)")
    ax2.set_title("STR Occupancy Growth (YoY) & Near-Term Booking Speed", pad=26)
    ax2.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)

    fig.suptitle(
        "Toronto District Dynamics: How Fast STR & LTR Rates and Occupancy Are Changing",
        fontsize=11.5,
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig7_area_rate_occupancy_dynamics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    artifacts = Path("artifacts")
    fig_dir = artifacts / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    training_summary = json.loads((artifacts / "training_summary.json").read_text())
    fuzzy_path = artifacts / "fuzzy_q_history.json"
    fuzzy_summary = json.loads(fuzzy_path.read_text()) if fuzzy_path.exists() else None
    eval_results = json.loads((artifacts / "evaluation_results.json").read_text())
    portfolio_df = pd.read_parquet(artifacts / "portfolio_arbitrage.parquet")
    dist_df = pd.read_parquet(artifacts / "area_dynamics_districts.parquet")
    showcase_df = pd.read_parquet(Path("data/processed/showcase_listings.parquet"))
    priors = json.loads(Path("data/processed/market_priors.json").read_text())

    mid = showcase_df.iloc[(showcase_df["price_to_peer_ratio"] - 1.0).abs().argsort()[:1]].iloc[0]
    sample_listing = ListingProfile.from_row(mid, priors)

    dqn_rev = DoubleDQNAgent.load(artifacts / "double_dqn_revmax.pt")
    dqn_risk = DoubleDQNAgent.load(artifacts / "double_dqn_risk_averse.pt")
    tab_agent = TabularQLearningAgent.load(artifacts / "tabular_q.npz")
    fuzzy_agent = FuzzyQLearningAgent.load(artifacts / "fuzzy_q.npz")

    plot_training_curves(training_summary, fuzzy_summary, fig_dir)
    plot_multi_regime_comparison(eval_results, fig_dir)
    plot_policy_heatmaps(sample_listing, dqn_rev, dqn_risk, fig_dir)
    plot_arbitrage_scatter(portfolio_df, fig_dir)
    plot_fuzzy_vs_crisp(sample_listing, tab_agent, fuzzy_agent, dqn_rev, fig_dir)
    plot_six_year_decay_and_rent_shift(sample_listing, dqn_rev, dqn_risk, fig_dir)
    plot_area_rate_occupancy_dynamics(dist_df, fig_dir)
    print(f"Exported 7 high-DPI report figures to {fig_dir}/")


if __name__ == "__main__":
    main()
