"""Interactive Streamlit + Plotly Demo Dashboard for Toronto Airbnb Pricing RL.

Run via:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.agents.baselines import (
    ClairvoyantDPOracle,
    PricingPolicy,
    SeasonalHeuristicPolicy,
    StaticBaselinePolicy,
)
from src.agents.double_dqn import DoubleDQNAgent
from src.agents.tabular_q import FuzzyQLearningAgent, TabularQLearningAgent
from src.env.demand_model import (
    ACTION_MULTIPLIERS,
    ArbitrageCostConfig,
    DEMAND_REGIMES,
    ListingProfile,
    SEASONS,
)
from src.env.fuzzy import FUZZY_LEAD_LABELS, FUZZY_LEAD_LUT, format_lead_time_fuzzy
from src.env.pricing_env import PricingState
from src.evaluation.attribution import compare_policy_divergence, compute_win_loss_attribution
from src.evaluation.backtest import (
    MultiYearDynamicsConfig,
    compute_multi_year_arbitrage_attribution,
    evaluate_policies_for_listing,
)

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BOTTOM_LEGEND = dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5)

POLICY_COLORS = {
    "static": "#94A3B8",
    "seasonal": "#EC4899",
    "tabular_q": "#818CF8",
    "fuzzy_q": "#22D3EE",
    "dqn_revmax": "#10B981",
    "dqn_risk_averse": "#F59E0B",
    "oracle": "#E2E8F0",
}

SHORT_MECH_LABELS = {
    "WIN: Discount Rescue (Booked Empty Night)": "Discount Rescue",
    "WIN: Scarcity Premium Captured": "Scarcity Premium",
    "WIN: Patience Paid Off (Held Higher)": "Patience Paid Off",
    "LOSS: Overpriced & Expired Unsold": "Overpriced (Unsold)",
    "LOSS: Discounted Below Baseline": "Over-Discounted",
    "TIE: Both Expired Unsold": "Both Unsold",
    "TIE: Same Price & Booked": "Same Price",
}

SHORT_REGIME_LABELS = {
    "base": "Base Market",
    "price_sensitive": "1.4x Elastic",
    "demand_slump": "Demand Slump",
    "volatile_market": "Volatile Comps",
}

st.set_page_config(
    page_title="Toronto Airbnb Dynamic Pricing RL",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    return (
        pd.read_parquet(PROCESSED_DIR / "showcase_listings.parquet"),
        pd.read_parquet(PROCESSED_DIR / "listings_clean.parquet"),
        json.loads((PROCESSED_DIR / "market_priors.json").read_text()),
    )


@st.cache_resource
def load_trained_agents() -> Dict[str, PricingPolicy]:
    agents: Dict[str, PricingPolicy] = {
        "static": StaticBaselinePolicy(),
        "seasonal": SeasonalHeuristicPolicy(),
    }
    loaders = [
        ("tabular_q", "tabular_q.npz", TabularQLearningAgent.load),
        ("fuzzy_q", "fuzzy_q.npz", FuzzyQLearningAgent.load),
        ("dqn_revmax", "double_dqn_revmax.pt", DoubleDQNAgent.load),
        ("dqn_risk_averse", "double_dqn_risk_averse.pt", DoubleDQNAgent.load),
    ]
    for key, fname, loader in loaders:
        p = ARTIFACTS_DIR / fname
        if p.exists():
            agents[key] = loader(p)
    return agents


@st.cache_data
def load_offline_artifacts() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, fname in [
        ("training", "training_summary.json"),
        ("fuzzy", "fuzzy_q_history.json"),
        ("evaluation", "evaluation_results.json"),
    ]:
        p = ARTIFACTS_DIR / fname
        if p.exists():
            out[key] = json.loads(p.read_text())
    for key, fname in [
        ("portfolio", "portfolio_arbitrage.parquet"),
        ("area_districts", "area_dynamics_districts.parquet"),
        ("area_neighbourhoods", "area_dynamics_neighbourhoods.parquet"),
    ]:
        p = ARTIFACTS_DIR / fname
        if p.exists():
            out[key] = pd.read_parquet(p)
    return out


@st.cache_data(show_spinner="Running Common-Random-Number annual backtest across all policies...")
def run_cached_listing_eval(
    listing_id: int,
    use_showcase: bool,
    regime_key: str,
    n_years: int,
    airbnb_fee_rate: float,
    cleaning_fee_per_stay: float,
    avg_stay_nights: float,
    include_utilities_ops: bool,
    lease_start_month: int | None,
    rent_scale_pct: float,
    seed: int,
) -> Dict[str, Any]:
    showcase_df, all_df, priors = load_data()
    df = showcase_df if use_showcase else all_df
    listing = ListingProfile.from_row(df[df["listing_id"] == listing_id].iloc[0], priors)
    regime = DEMAND_REGIMES[regime_key]

    agents = dict(load_trained_agents())
    agents["oracle"] = ClairvoyantDPOracle(regime=regime)

    cost_cfg = ArbitrageCostConfig(
        airbnb_fee_rate=airbnb_fee_rate,
        cleaning_fee_per_stay=cleaning_fee_per_stay,
        avg_stay_nights=avg_stay_nights,
        include_utilities_ops=include_utilities_ops,
    )
    rent_override = (
        listing.estimated_monthly_rent * (rent_scale_pct / 100.0)
        if abs(rent_scale_pct - 100.0) > 1e-6
        else None
    )
    return evaluate_policies_for_listing(
        policies=agents,
        listing=listing,
        regime=regime,
        cost_config=cost_cfg,
        n_years=n_years,
        seed=seed,
        lease_start_month=lease_start_month,
        rent_override=rent_override,
        record_first_year_trajectories=True,
    )


def _line_style(pk: str) -> Dict[str, Any]:
    return dict(
        color=POLICY_COLORS[pk],
        width=3 if "dqn" in pk else 2,
        dash="dot" if pk == "oracle" else ("dash" if pk == "static" else "solid"),
    )


def _waterfall_fig(
    labels: Sequence[str],
    values: Sequence[float],
    measures: Sequence[str],
    text: Sequence[str],
    title: str | None = None,
    yaxis_title: str = "CAD / Year",
    height: int = 380,
) -> go.Figure:
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=list(measures),
            x=list(labels),
            y=list(values),
            text=list(text),
            textposition="outside",
            increasing={"marker": {"color": "#10B981"}},
            decreasing={"marker": {"color": "#EF4444"}},
            totals={"marker": {"color": "#3B82F6"}},
        )
    )
    fig.update_layout(title=title, yaxis_title=yaxis_title, height=height)
    return fig


def _delta_bar(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    *,
    horizontal: bool = False,
    height: int = 330,
    labels: Dict[str, str] | None = None,
) -> go.Figure:
    color_col = x if horizontal else y
    fig = px.bar(
        df,
        x=x,
        y=y,
        orientation="h" if horizontal else "v",
        color=color_col,
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        text_auto="+.0f",
        title=title,
        labels=labels or {},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    layout: Dict[str, Any] = dict(height=height, coloraxis_showscale=False, margin=dict(t=55, b=40))
    if horizontal:
        max_abs = float(df[x].abs().max()) if len(df) else 1000.0
        fig.update_xaxes(range=[-max_abs * 1.28, max_abs * 1.28])
        layout["yaxis"] = {"categoryorder": "total ascending"}
        layout["margin"] = dict(l=10, r=20, t=55, b=40)
    fig.update_layout(**layout)
    return fig


def _build_listing_label(row: pd.Series, portfolio_lookup: Dict[int, Dict[str, Any]]) -> str:
    pinfo = portfolio_lookup.get(int(row["listing_id"]))
    badge = ""
    if pinfo is not None:
        if pinfo["flipped_profitable_vs_static"] == 1:
            badge = "⭐ RL Flip | "
        elif pinfo["dqn_revmax_profit"] > 0:
            badge = "✅ Profitable | "
        else:
            badge = "⚠️ Loss | "
    return (
        f"{badge}{row['neighbourhood_cleansed']} | {row['room_type']} "
        f"({row['bedrooms']:.0f}BR) | Base ${row['base_price']:.0f} — {str(row['name'])[:36]}"
    )


def render_sidebar(
    showcase_df: pd.DataFrame,
    all_df: pd.DataFrame,
    priors: Dict[str, Any],
    offline: Dict[str, Any],
) -> Dict[str, Any]:
    st.sidebar.title("🏠 Toronto Pricing RL")
    st.sidebar.caption("COMP 3106 • Zero-Shot Held-Out Listing Demo")

    use_showcase = st.sidebar.radio(
        "Listing Catalog",
        ["Curated 42 Unseen Showcase", "All 7,768 Toronto Listings"],
        index=0,
    ).startswith("Curated")
    base_df = (showcase_df if use_showcase else all_df).copy()

    sel_tier = st.sidebar.selectbox("Price Tier Filter", ["All", "budget", "midrange", "premium"])
    if sel_tier != "All":
        base_df = base_df[base_df["price_tier"] == sel_tier]

    neighs = ["All"] + sorted(base_df["neighbourhood_cleansed"].unique().tolist())
    sel_neigh = st.sidebar.selectbox("Neighbourhood Filter", neighs)
    if sel_neigh != "All":
        base_df = base_df[base_df["neighbourhood_cleansed"] == sel_neigh]

    portfolio_lookup: Dict[int, Dict[str, Any]] = {}
    if use_showcase and "portfolio" in offline:
        pf = offline["portfolio"]
        portfolio_lookup = pf.set_index("listing_id").to_dict(orient="index")
        if st.sidebar.checkbox("Only show RL Arbitrage Flip listings", value=False):
            flip_ids = set(pf.loc[pf["flipped_profitable_vs_static"] == 1, "listing_id"])
            filtered = base_df[base_df["listing_id"].isin(flip_ids)]
            if len(filtered):
                base_df = filtered
            else:
                st.sidebar.info("No flip listings match the current filters.")

        base_df["_is_flip"] = base_df["listing_id"].map(
            lambda lid: int(portfolio_lookup.get(int(lid), {}).get("flipped_profitable_vs_static", 0))
        )
        base_df["_dqn_prof"] = base_df["listing_id"].map(
            lambda lid: float(portfolio_lookup.get(int(lid), {}).get("dqn_revmax_profit", 0.0))
        )
        base_df = base_df.sort_values(["_is_flip", "_dqn_prof"], ascending=[False, False]).drop(
            columns=["_is_flip", "_dqn_prof"]
        )

    base_df = base_df.reset_index(drop=True)
    if not len(base_df):
        st.sidebar.warning("No listings match filter; showing showcase catalog.")
        base_df = showcase_df.reset_index(drop=True)
    if len(base_df) > 250:
        base_df = base_df.sort_values("number_of_reviews", ascending=False).head(250).reset_index(drop=True)

    labels = [_build_listing_label(r, portfolio_lookup) for _, r in base_df.iterrows()]
    sel_idx = st.sidebar.selectbox("Select Toronto Listing", range(len(labels)), format_func=labels.__getitem__)

    st.sidebar.divider()
    st.sidebar.subheader("Market & Simulation Regime")
    regime_key = st.sidebar.selectbox(
        "Demand Stress Regime",
        list(DEMAND_REGIMES.keys()),
        format_func=lambda k: DEMAND_REGIMES[k].label,
    )
    st.sidebar.caption(DEMAND_REGIMES[regime_key].description)
    n_years = st.sidebar.slider("Monte Carlo Years (CRN)", 3, 15, 5)

    st.sidebar.divider()
    st.sidebar.subheader("Arbitrage Cost Assumptions")
    airbnb_fee_pct = st.sidebar.slider("Airbnb Platform Fee (%)", 3.0, 20.0, 15.0, 0.5)
    cleaning_fee = st.sidebar.slider("Cleaning Fee / Stay (CAD)", 20.0, 180.0, 85.0, 5.0)
    avg_stay = st.sidebar.slider("Avg Stay Length (Nights)", 1.5, 5.0, 2.5, 0.5)
    include_ops = st.sidebar.checkbox("Include Seasonal Utilities & Ops", value=True)
    lease_curve = priors.get("rent_interpolation", {}).get("seasonal_lease_asking_index", {})
    lease_start_month = st.sidebar.selectbox(
        "Lease Signing Month (Seasonal Rent)",
        [None] + list(range(1, 13)),
        index=0,
        format_func=lambda m: (
            "Annual Average (1.000x)"
            if m is None
            else f"{MONTH_NAMES[m - 1]} ({float(lease_curve.get(str(m), 1.0)):.3f}x)"
        ),
    )
    rent_scale = st.sidebar.slider("Long-Term Rent Sensitivity (%)", 75.0, 125.0, 100.0, 5.0)

    st.sidebar.divider()
    st.sidebar.subheader("6-Year Yield Decay & Rent Shift")
    horizon_mode = st.sidebar.radio(
        "6-Year Horizon",
        ["historical_2021_2026", "forward_2026_2031"],
        index=0,
        format_func=lambda k: (
            "Historical Toronto (2021 → 2026)"
            if k == "historical_2021_2026"
            else "Forward Projection (2026 → 2031)"
        ),
    )
    yield_decay_pct = st.sidebar.slider("Annual Airbnb Yield Decay (%/yr)", 0.0, 10.0, 4.5, 0.5)
    rent_opts = (
        ["toronto_historical", "ontario_guideline", "custom"]
        if horizon_mode == "historical_2021_2026"
        else ["ontario_guideline", "custom"]
    )
    rent_curve_mode = st.sidebar.selectbox(
        "Long-Term Rent Trajectory",
        rent_opts,
        format_func=lambda k: {
            "toronto_historical": "Real Toronto Market Index (Rentals.ca/TRREB)",
            "ontario_guideline": "Ontario Rent-Control Guideline (+2.5%/yr)",
            "custom": "Custom Annual Rent Shift (%)",
        }[k],
    )
    custom_rent_pct = (
        st.sidebar.slider("Custom Annual Rent Shift (%/yr)", -3.0, 8.0, 3.0, 0.5)
        if rent_curve_mode == "custom"
        else 2.5
    )
    include_mat_shifts = st.sidebar.checkbox("Include Toronto MAT Tax Shifts (4% → 8.5% → 6%)", value=True)

    return {
        "listing_id": int(base_df.iloc[sel_idx]["listing_id"]),
        "use_showcase": use_showcase,
        "regime_key": regime_key,
        "n_years": n_years,
        "airbnb_fee_rate": airbnb_fee_pct / 100.0,
        "cleaning_fee_per_stay": cleaning_fee,
        "avg_stay_nights": avg_stay,
        "include_utilities_ops": include_ops,
        "lease_start_month": lease_start_month,
        "rent_scale_pct": rent_scale,
        "horizon_mode": horizon_mode,
        "yield_decay_rate": yield_decay_pct / 100.0,
        "rent_curve_mode": rent_curve_mode,
        "custom_rent_growth_rate": custom_rent_pct / 100.0,
        "include_mat_shifts": include_mat_shifts,
    }


def render_tab_overview(results: Dict[str, Any], summary_df: pd.DataFrame, cfg: Dict[str, Any]) -> None:
    st.subheader(f"Policy Leaderboard — {DEMAND_REGIMES[cfg['regime_key']].label}")
    if all(k in results for k in ("static", "dqn_revmax", "dqn_risk_averse")):
        m_st, m_rv, m_rk = (results[k]["metrics"] for k in ("static", "dqn_revmax", "dqn_risk_averse"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "DQN Rev-Max Annual Revenue",
            f"${m_rv['annual_gross_revenue']:,.0f}",
            delta=f"{m_rv.get('rev_lift_vs_static_pct', 0.0):+.1f}% vs Static ({m_rv.get('oracle_capture_pct', 0.0):.1f}% Oracle)",
        )
        c2.metric(
            "DQN Rev-Max Net Arbitrage Profit",
            f"${m_rv['annual_net_profit']:+,.0f}",
            delta=f"${m_rv['annual_net_profit'] - m_st['annual_net_profit']:+,.0f} vs Static",
        )
        c3.metric(
            "DQN Risk-Averse Revenue Sharpe",
            f"{m_rk['nightly_revenue_sharpe']:.3f}",
            delta=f"{m_rk['nightly_revenue_sharpe'] - m_rv['nightly_revenue_sharpe']:+.3f} vs Rev-Max",
        )
        c4.metric(
            "DQN Risk-Averse Profit Sharpe (Ann.)",
            f"{m_rk['annualized_profit_sharpe']:+.2f}",
            delta=f"{m_rk['annualized_profit_sharpe'] - m_st['annualized_profit_sharpe']:+.2f} vs Static",
        )

    col_map = {
        "policy_name": ("Policy", None),
        "annual_gross_revenue": ("Gross Rev (CAD)", "${:,.0f}"),
        "oracle_capture_pct": ("Oracle %", "{:.1f}%"),
        "annual_net_profit": ("Net Profit (CAD)", "${:+,.0f}"),
        "annual_roi_pct": ("ROI %", "{:+.1f}%"),
        "nightly_revenue_sharpe": ("Rev Sharpe (Nightly)", "{:.3f}"),
        "annualized_profit_sharpe": ("Profit Sharpe (Ann.)", "{:+.2f}"),
        "occupancy_rate": ("Occupancy %", "{:.1f}%"),
        "adr_cad": ("ADR (CAD)", "${:,.0f}"),
        "avg_booking_lead_days": ("Avg Lead (d)", "{:.1f}d"),
    }
    cols = [c for c in col_map if c in summary_df.columns]
    styled = summary_df[cols].copy()
    styled["occupancy_rate"] *= 100.0
    renamed = styled.rename(columns={c: col_map[c][0] for c in cols})
    fmts = {col_map[c][0]: col_map[c][1] for c in cols if col_map[c][1]}
    st.dataframe(renamed.style.format(fmts), width="stretch", hide_index=True)

    col_l, col_r = st.columns(2)
    with col_l:
        fig_mo = go.Figure()
        for pk in ("static", "seasonal", "fuzzy_q", "dqn_revmax", "dqn_risk_averse", "oracle"):
            if pk in results:
                fig_mo.add_trace(
                    go.Scatter(
                        x=MONTH_NAMES,
                        y=results[pk]["monthly_summary"]["gross_revenue_mean"],
                        mode="lines+markers",
                        name=results[pk]["metrics"]["policy_name"],
                        line=_line_style(pk),
                    )
                )
        fig_mo.update_layout(
            title="Monthly Gross Revenue Across the Toronto Year",
            yaxis_title="Gross Revenue (CAD)",
            height=420,
            margin=dict(t=75, b=85),
            legend=BOTTOM_LEGEND,
        )
        st.plotly_chart(fig_mo, width="stretch")

    with col_r:
        fig_prof = go.Figure()
        for pk in ("static", "seasonal", "dqn_revmax", "dqn_risk_averse"):
            if pk in results:
                fig_prof.add_trace(
                    go.Bar(
                        x=MONTH_NAMES,
                        y=results[pk]["monthly_summary"]["net_profit_mean"],
                        name=results[pk]["metrics"]["policy_name"],
                        marker_color=POLICY_COLORS[pk],
                    )
                )
        fig_prof.add_hline(y=0, line_dash="dash", line_color="#DC2626")
        fig_prof.update_layout(
            title="Monthly Net Arbitrage Profit (CAD)",
            yaxis_title="Net Profit (CAD)",
            barmode="group",
            height=420,
            margin=dict(t=75, b=85),
            legend=BOTTOM_LEGEND,
        )
        st.plotly_chart(fig_prof, width="stretch")

    st.subheader("Annual Arbitrage P&L Waterfall Breakdown")
    wf_choices = [k for k in ("dqn_revmax", "dqn_risk_averse", "fuzzy_q", "seasonal", "static", "oracle") if k in results]
    wf_key = st.selectbox("Inspect P&L Breakdown For:", wf_choices, format_func=lambda k: results[k]["metrics"]["policy_name"])
    m = results[wf_key]["metrics"]
    wf_vals = [
        m["annual_gross_revenue"],
        -m["annual_airbnb_fee"],
        -m["annual_cleaning_cost"],
        -m["annual_lease_rent"],
        -m["annual_utilities_ops"],
        m["annual_net_profit"],
    ]
    st.plotly_chart(
        _waterfall_fig(
            labels=[
                "Gross Revenue",
                f"Airbnb Fee ({cfg['airbnb_fee_rate']*100:.0f}%)",
                "Cleaning / Turnover",
                "Long-Term Lease",
                "Utilities & Ops",
                "Annual Net Profit",
            ],
            values=wf_vals,
            measures=["relative"] * 5 + ["total"],
            text=[
                f"${wf_vals[0]:,.0f}",
                *[f"-${abs(v):,.0f}" for v in wf_vals[1:5]],
                f"${wf_vals[5]:+,.0f}",
            ],
            height=370,
        ),
        width="stretch",
    )


def render_tab_policy_lab(agents: Dict[str, PricingPolicy], listing: ListingProfile) -> None:
    st.subheader("Policy Comparison: Revenue-Max vs. Risk-Averse vs. Fuzzy Q-Learning")
    c1, c2, c3 = st.columns(3)
    hm_season = c1.selectbox("Season Slice", list(SEASONS), index=2, format_func=str.title)
    hm_wknd = c2.radio(
        "Night Type",
        [0, 1],
        index=1,
        format_func=lambda x: "Weekend (Fri/Sat)" if x else "Weekday (Sun-Thu)",
        horizontal=True,
    )
    hm_comp_mult = c3.slider("Competitor Price vs Peer Median", 0.75, 1.35, 1.00, 0.05)

    days_grid = list(range(30, 0, -1))
    occ_grid = np.linspace(0.20, 0.90, 15)

    def _state(d: int, occ: float) -> PricingState:
        return PricingState(
            season=hm_season,
            is_weekend=hm_wknd,
            days_to_check_in=d,
            occupancy=float(occ),
            occupancy_delta=0.01,
            competitor_price=listing.competitor_base_price * hm_comp_mult,
            listing=listing,
        )

    if "dqn_revmax" in agents and "dqn_risk_averse" in agents:
        h1, h2 = st.columns(2)
        for col_box, pk in ((h1, "dqn_revmax"), (h2, "dqn_risk_averse")):
            pol = agents[pk]
            mat = np.array([[ACTION_MULTIPLIERS[pol.select_action(_state(d, o))] for d in days_grid] for o in occ_grid])
            fig_h = px.imshow(
                mat,
                x=days_grid,
                y=[f"{o:.0%}" for o in occ_grid],
                origin="lower",
                zmin=0.70,
                zmax=1.50,
                color_continuous_scale="RdYlGn",
                labels={"x": "Days to Check-In (30 → 1)", "y": "Market Occupancy", "color": "Mult"},
                title=pol.name,
            )
            fig_h.update_xaxes(autorange="reversed")
            fig_h.update_layout(height=360)
            col_box.plotly_chart(fig_h, width="stretch")

        div = compare_policy_divergence(agents["dqn_revmax"], agents["dqn_risk_averse"], listing)
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("States Where Risk-Averse Prices LOWER", f"{div['pct_risk_lower']:.1%}")
        dc2.metric("States Identical", f"{div['pct_same']:.1%}")
        dc3.metric("States Where Risk-Averse Prices HIGHER", f"{div['pct_risk_higher']:.1%}")
        dc4.metric("Avg Multiplier Shift (Risk - RevMax)", f"{div['mean_mult_diff']:+.3f}x")

    st.divider()
    st.subheader("Lead-Time Pricing Curve & Fuzzy Membership Visualizer")
    f1, f2 = st.columns([1.3, 1.0])
    with f1:
        occ_slice = st.slider("Inspect Curve at Market Occupancy", 0.20, 0.90, 0.55, 0.05)
        fig_curve = go.Figure()
        for pk in ("seasonal", "tabular_q", "fuzzy_q", "dqn_revmax", "dqn_risk_averse"):
            if pk in agents:
                pol = agents[pk]
                ys = [ACTION_MULTIPLIERS[pol.select_action(_state(d, occ_slice))] * listing.base_price for d in days_grid]
                fig_curve.add_trace(
                    go.Scatter(x=days_grid, y=ys, mode="lines+markers", name=pol.name, line=dict(color=POLICY_COLORS[pk], width=2.5))
                )
        fig_curve.update_xaxes(autorange="reversed", title="Days to Check-In (30 → 1)")
        fig_curve.update_yaxes(title="Recommended Nightly Price (CAD)")
        fig_curve.update_layout(
            title=f"Crisp vs. Fuzzy Q-Learning & DQN Pricing Ramp ({hm_season.title()}, Occ={occ_slice:.0%})",
            height=360,
        )
        st.plotly_chart(fig_curve, width="stretch")

    with f2:
        d_probe = st.slider("Probe Fuzzy Membership at Days-to-Check-In", 1, 30, 3)
        st.info(f"**Day {d_probe} Linguistic State:** {format_lead_time_fuzzy(d_probe)}")
        fig_fuz = go.Figure()
        ds = np.arange(1, 31)
        for k, lbl in enumerate(FUZZY_LEAD_LABELS):
            fig_fuz.add_trace(go.Scatter(x=ds, y=FUZZY_LEAD_LUT[1:, k], mode="lines", name=lbl, line=dict(width=2.5)))
        fig_fuz.add_vline(x=d_probe, line_dash="dash", line_color="#94A3B8")
        fig_fuz.update_xaxes(autorange="reversed", title="Days to Check-In (30 → 1)")
        fig_fuz.update_yaxes(title="Membership Degree μ(d)", range=[0, 1.05])
        fig_fuz.update_layout(title="5-Set Ruspini Fuzzy Partition (Used by Fuzzy Q-Learning)", height=310)
        st.plotly_chart(fig_fuz, width="stretch")

    if "tabular_q" in agents and "fuzzy_q" in agents:
        fig_smooth = go.Figure()
        for pk, dash_style in (("tabular_q", "dash"), ("fuzzy_q", "solid"), ("dqn_revmax", "dot")):
            if pk in agents:
                pol = agents[pk]
                v_vals = [
                    float(np.max(qv)) * listing.base_price if (qv := pol.action_values(_state(d, occ_slice))) is not None else 0.0
                    for d in days_grid
                ]
                fig_smooth.add_trace(
                    go.Scatter(
                        x=days_grid,
                        y=v_vals,
                        mode="lines+markers",
                        name=pol.name,
                        line=dict(color=POLICY_COLORS[pk], width=2.5, dash=dash_style),
                    )
                )
        fig_smooth.update_xaxes(autorange="reversed", title="Days to Check-In (30 → 1)")
        fig_smooth.update_yaxes(title="Estimated State Value V(s) (CAD)")
        fig_smooth.update_layout(
            title=f"Crisp Bin Cliffs vs. Fuzzy Q-Learning Smooth Value Transition ({hm_season.title()}, Occ={occ_slice:.0%})",
            height=310,
        )
        st.plotly_chart(fig_smooth, width="stretch")

    if "dqn_revmax" in agents and "dqn_risk_averse" in agents:
        st.divider()
        st.subheader("Live Action-Value & Variance Inspector (Why Risk-Averse Diverges)")
        probe_state = _state(d_probe, occ_slice)
        dqn_risk, dqn_rev = agents["dqn_risk_averse"], agents["dqn_revmax"]
        assert isinstance(dqn_risk, DoubleDQNAgent) and isinstance(dqn_rev, DoubleDQNAgent)
        m_risk, m_rev = dqn_risk.action_moments(probe_state), dqn_rev.action_moments(probe_state)
        mult_labels = [f"{m:.2f}x (${m*listing.base_price:.0f})" for m in ACTION_MULTIPLIERS]

        fig_q = go.Figure(
            [
                go.Bar(x=mult_labels, y=m_rev["q1_mean"] * listing.base_price, name="Rev-Max Q1 = E[Rev]", marker_color="#10B981"),
                go.Bar(x=mult_labels, y=m_risk["utility"] * listing.base_price, name="Risk-Averse Utility = Q1 - λ·Var", marker_color="#F59E0B"),
                go.Scatter(
                    x=mult_labels,
                    y=m_risk["std"] * listing.base_price,
                    mode="lines+markers",
                    name="Predicted Episode Rev Std (σ)",
                    line=dict(color="#EF4444", width=2.5, dash="dash"),
                ),
            ]
        )
        fig_q.update_layout(
            title=f"Q-Values vs. Revenue Variance at Day {d_probe} ({hm_season.title()}, Occ={occ_slice:.0%})",
            barmode="group",
            yaxis_title="CAD",
            height=340,
        )
        st.plotly_chart(fig_q, width="stretch")


def render_tab_attribution(results: Dict[str, Any]) -> None:
    st.subheader("Decomposed Win/Loss Attribution & Nightly Trajectory Replay")
    c1, c2 = st.columns(2)
    agent_opts = [k for k in ("dqn_revmax", "dqn_risk_averse", "fuzzy_q", "tabular_q") if k in results]
    base_opts = [k for k in ("static", "seasonal", "dqn_revmax") if k in results]
    sel_agent_k = c1.selectbox("Evaluated Agent", agent_opts, format_func=lambda k: results[k]["metrics"]["policy_name"])
    sel_base_k = c2.selectbox(
        "Comparison Baseline",
        [k for k in base_opts if k != sel_agent_k],
        format_func=lambda k: results[k]["metrics"]["policy_name"],
    )

    attr = compute_win_loss_attribution(results[sel_agent_k], results[sel_base_k])
    for bullet in attr["summary_bullets"]:
        st.markdown(f"- {bullet}")

    w1, w2 = st.columns(2)
    w1.plotly_chart(
        _delta_bar(attr["by_season"], "season", "annual_rev_delta", "Annual Revenue Delta by Season (CAD)", height=340),
        width="stretch",
    )
    mech = attr["by_mechanism"].copy()
    mech["short_mech"] = mech["mechanism"].map(lambda s: SHORT_MECH_LABELS.get(s, s))
    mech = mech[mech["annual_rev_delta"].abs() > 1e-6]
    w2.plotly_chart(
        _delta_bar(
            mech,
            "annual_rev_delta",
            "short_mech",
            "Annual Revenue Delta by Economic Mechanism (CAD)",
            horizontal=True,
            height=340,
            labels={"short_mech": "", "annual_rev_delta": "Annual Delta (CAD)"},
        ),
        width="stretch",
    )

    w3, w4 = st.columns(2)
    w3.plotly_chart(
        _delta_bar(
            attr["by_occ_regime"],
            "occ_regime",
            "annual_rev_delta",
            "Revenue Delta by Market Occupancy Tightness",
            height=320,
            labels={"occ_regime": "", "annual_rev_delta": "Annual Delta (CAD)"},
        ),
        width="stretch",
    )
    w4.plotly_chart(
        _delta_bar(
            attr["by_comp_regime"],
            "comp_regime",
            "annual_rev_delta",
            "Revenue Delta by Competitor Price Regime",
            height=320,
            labels={"comp_regime": "", "annual_rev_delta": "Annual Delta (CAD)"},
        ),
        width="stretch",
    )

    st.divider()
    st.subheader("30-Day Stay-Night Trajectory Replay (Top Wins vs. Top Losses)")
    outcome_kind = st.radio("Inspect:", ["Top Winning Nights", "Top Losing Nights"], horizontal=True)
    examples = attr["top_wins"] if outcome_kind.startswith("Top Winning") else attr["top_losses"]
    if not examples:
        st.write("No winning/losing differences found for this pair in Year 1.")
        return

    ex_idx = st.selectbox(
        "Choose Stay Night",
        range(len(examples)),
        format_func=lambda i: (
            f"Day {examples[i]['day_of_year']} ({examples[i]['season'].title()} "
            f"{'Wknd' if examples[i]['is_weekend'] else 'Wkdy'}) | "
            f"Delta: ${examples[i]['rev_delta']:+,.0f} | {examples[i]['mechanism']}"
        ),
    )
    ex = examples[ex_idx]
    st.info(ex["explanation"])

    a_steps, b_steps = pd.DataFrame(ex["agent_traj"]["steps"]), pd.DataFrame(ex["base_traj"]["steps"])
    fig_tr = make_subplots(specs=[[{"secondary_y": True}]])
    traces = [
        (a_steps["days_to_check_in"], a_steps["price"], f"{results[sel_agent_k]['metrics']['policy_name']} Price", dict(color=POLICY_COLORS[sel_agent_k], width=3), False, "lines+markers"),
        (b_steps["days_to_check_in"], b_steps["price"], f"{results[sel_base_k]['metrics']['policy_name']} Price", dict(color=POLICY_COLORS[sel_base_k], width=2.5, dash="dash"), False, "lines+markers"),
        (a_steps["days_to_check_in"], a_steps["competitor_price"], "Live Competitor Price", dict(color="#94A3B8", width=1.8, dash="dot"), False, "lines"),
        (a_steps["days_to_check_in"], a_steps["occupancy"] * 100.0, "Local Occupancy (%)", dict(color="#6366F1", width=1.8), True, "lines"),
    ]
    for x, y, name, line, sec_y, mode in traces:
        fig_tr.add_trace(go.Scatter(x=x, y=y, mode=mode, name=name, line=line), secondary_y=sec_y)
    fig_tr.update_xaxes(autorange="reversed", title="Days to Check-In (30 → 1)")
    fig_tr.update_yaxes(title_text="Price (CAD)", secondary_y=False)
    fig_tr.update_yaxes(title_text="Market Occupancy (%)", secondary_y=True, range=[0, 105])
    fig_tr.update_layout(height=370)
    st.plotly_chart(fig_tr, width="stretch")


def render_tab_six_year(eval_bundle: Dict[str, Any], results: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    horizon_title = (
        "Historical Toronto 6-Year Cycle (2021 → 2026)"
        if cfg["horizon_mode"] == "historical_2021_2026"
        else "Forward 6-Year Projection (2026 → 2031)"
    )
    st.subheader(f"6-Year Airbnb Yield Decay, Rent Shift & Profit Attribution — {horizon_title}")
    st.caption(
        "Accounts explicitly for (1) annual Airbnb yield/saturation decay, (2) Toronto's real 6-year "
        "long-term rental rate shifts (Rentals.ca / TRREB: 0.83x in 2021 → 1.14x peak in 2023 → 1.00x in 2026), "
        "(3) Toronto MAT tax hikes (4% → 8.5% → 6%), and (4) utilities/cleaning inflation."
    )

    c1, c2 = st.columns(2)
    sel_my_agent = c1.selectbox(
        "RL Agent for 6-Year Attribution",
        [k for k in ("dqn_revmax", "dqn_risk_averse", "fuzzy_q", "tabular_q") if k in results],
        format_func=lambda k: results[k]["metrics"]["policy_name"],
        key="my_agent_sel",
    )
    sel_my_base = c2.selectbox(
        "Baseline for 6-Year Attribution",
        [k for k in ("static", "seasonal") if k in results],
        format_func=lambda k: results[k]["metrics"]["policy_name"],
        key="my_base_sel",
    )

    my_res = compute_multi_year_arbitrage_attribution(
        eval_bundle=eval_bundle,
        cost_config=ArbitrageCostConfig(
            airbnb_fee_rate=cfg["airbnb_fee_rate"],
            cleaning_fee_per_stay=cfg["cleaning_fee_per_stay"],
            avg_stay_nights=cfg["avg_stay_nights"],
            include_utilities_ops=cfg["include_utilities_ops"],
        ),
        dynamics=MultiYearDynamicsConfig(
            horizon_mode=cfg["horizon_mode"],
            n_years=6,
            airbnb_yield_decay_rate=cfg["yield_decay_rate"],
            rent_curve_mode=cfg["rent_curve_mode"],
            custom_rent_growth_rate=cfg["custom_rent_growth_rate"],
            include_toronto_mat_shifts=cfg["include_mat_shifts"],
        ),
        agent_key=sel_my_agent,
        baseline_key=sel_my_base,
    )
    ydf, adf, msdf = my_res["yearly_df"], my_res["attribution_df"], my_res["multi_summary_df"]
    yr0, yr_end = my_res["years"][0], my_res["years"][-1]
    end = adf.iloc[-1]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"{yr0} Baseline Profit", f"${end['baseline_y0_profit']:+,.0f}")
    k2.metric(
        f"Airbnb Yield Decay ({yr0}→{yr_end})",
        f"${end['str_yield_decay_effect']:+,.0f}/yr",
        delta=f"{adf['str_yield_index'].iloc[0]:.2f}x → {adf['str_yield_index'].iloc[-1]:.2f}x",
        delta_color="off",
    )
    k3.metric(
        f"Long-Term Rent Shift ({yr0}→{yr_end})",
        f"${end['long_term_rent_shift_effect']:+,.0f}/yr",
        delta=f"{adf['rent_index'].iloc[0]:.2f}x → {adf['rent_index'].iloc[-1]:.2f}x",
        delta_color="off",
    )
    k4.metric(
        f"MAT & Ops Shift ({yr0}→{yr_end})",
        f"${(end['mat_tax_shift_effect'] + end['ops_inflation_shift_effect']):+,.0f}/yr",
        delta=f"MAT {adf['mat_rate_pct'].iloc[0]:.1f}% → {adf['mat_rate_pct'].iloc[-1]:.1f}%",
        delta_color="off",
    )
    k5.metric(
        f"RL Pricing Alpha ({yr_end})",
        f"${end['rl_policy_alpha']:+,.0f}/yr",
        delta=f"Net {yr_end} Profit: ${end['agent_year_profit']:+,.0f}",
    )

    mc1, mc2 = st.columns([1.35, 1.0])
    with mc1:
        fig_6y = go.Figure()
        for pk in ("static", "seasonal", "fuzzy_q", "dqn_revmax", "dqn_risk_averse", "oracle"):
            sub = ydf[ydf["policy_key"] == pk]
            if len(sub):
                fig_6y.add_trace(
                    go.Scatter(
                        x=sub["year"],
                        y=sub["net_profit"],
                        mode="lines+markers",
                        name=str(sub["policy_name"].iloc[0]),
                        line=_line_style(pk),
                    )
                )
        fig_6y.add_hline(y=0, line_dash="dash", line_color="#EF4444")
        fig_6y.update_layout(
            title=f"Annual Net Arbitrage Profit Trajectory ({yr0} → {yr_end})",
            xaxis_title="Year",
            yaxis_title="Annual Net Profit (CAD)",
            height=400,
            margin=dict(t=65, b=85),
            legend=BOTTOM_LEGEND,
        )
        st.plotly_chart(fig_6y, width="stretch")

    with mc2:
        fig_idx = make_subplots(specs=[[{"secondary_y": True}]])
        fig_idx.add_trace(
            go.Scatter(x=adf["year"], y=adf["str_yield_index"] * 100.0, mode="lines+markers", name="Airbnb Yield Index (2026=100)", line=dict(color="#10B981", width=3)),
            secondary_y=False,
        )
        fig_idx.add_trace(
            go.Scatter(x=adf["year"], y=adf["rent_index"] * 100.0, mode="lines+markers", name="Long-Term Rent Index (2026=100)", line=dict(color="#F59E0B", width=3)),
            secondary_y=False,
        )
        fig_idx.add_trace(
            go.Bar(x=adf["year"], y=adf["mat_rate_pct"], name="Toronto MAT Rate (%)", marker_color="rgba(239, 68, 68, 0.35)"),
            secondary_y=True,
        )
        fig_idx.update_yaxes(title_text="Index (2026 = 100)", secondary_y=False)
        fig_idx.update_yaxes(title_text="MAT Tax Rate (%)", secondary_y=True, range=[0, 12])
        fig_idx.update_layout(
            title="Macro Market Drivers: STR Decay vs. Rent Shift vs. MAT",
            height=400,
            margin=dict(t=65, b=85),
            legend=BOTTOM_LEGEND,
        )
        st.plotly_chart(fig_idx, width="stretch")

    ma1, ma2 = st.columns(2)
    bridge_vals = [
        end["baseline_y0_profit"],
        end["str_yield_decay_effect"],
        end["long_term_rent_shift_effect"],
        end["mat_tax_shift_effect"],
        end["ops_inflation_shift_effect"],
        end["rl_policy_alpha"],
        end["agent_year_profit"],
    ]
    ma1.plotly_chart(
        _waterfall_fig(
            labels=[
                f"{yr0} {results[sel_my_base]['metrics']['policy_name'].split()[0]}",
                "STR Yield Decay",
                "Long-Term Rent Shift",
                "MAT Tax Shift",
                "Ops/Clean Inflation",
                "RL Policy Alpha",
                f"{yr_end} Agent Profit",
            ],
            values=bridge_vals,
            measures=["absolute"] + ["relative"] * 5 + ["total"],
            text=[f"${v:+,.0f}" for v in bridge_vals],
            title=f"Exact 6-Year Profit Attribution Bridge ({yr0} Baseline → {yr_end} RL Agent)",
            yaxis_title="Annual Net Profit (CAD)",
            height=390,
        ),
        width="stretch",
    )

    with ma2:
        fig_stk = go.Figure(
            [
                go.Bar(x=adf["year"], y=adf[col], name=lbl, marker_color=hex_c)
                for col, lbl, hex_c in (
                    ("str_yield_decay_effect", "STR Yield Decay", "#EF4444"),
                    ("long_term_rent_shift_effect", "Long-Term Rent Shift", "#F59E0B"),
                    ("mat_tax_shift_effect", "MAT Tax Shift", "#A855F7"),
                    ("ops_inflation_shift_effect", "Ops/Clean Inflation", "#64748B"),
                    ("rl_policy_alpha", "RL Policy Alpha vs Baseline", "#10B981"),
                )
            ]
        )
        fig_stk.add_hline(y=0, line_color="#94A3B8", line_width=1)
        fig_stk.update_layout(
            barmode="relative",
            title=f"Year-by-Year Profit Shift Attribution vs. {yr0} Baseline (CAD)",
            xaxis_title="Year",
            yaxis_title="Profit Change vs Yr0 Baseline (CAD)",
            height=390,
            margin=dict(t=65, b=85),
            legend=BOTTOM_LEGEND,
        )
        st.plotly_chart(fig_stk, width="stretch")

    st.subheader("6-Year Cumulative Profit & Multi-Year Sharpe Leaderboard")
    p0_col, pend_col = f"profit_{yr0}", f"profit_{yr_end}"
    rename_map = {
        "policy_name": "Policy",
        p0_col: f"{yr0} Profit",
        pend_col: f"{yr_end} Profit",
        "profit_change_y0_to_end": f"Shift ({yr0}→{yr_end})",
        "cumulative_6yr_profit": "6-Yr Cumulative Profit",
        "profitable_years": "Profitable Yrs",
        "multi_year_rev_sharpe": "6-Yr Rev Sharpe",
        "multi_year_profit_sharpe": "6-Yr Profit Sharpe",
    }
    st.dataframe(
        msdf[list(rename_map.keys())]
        .rename(columns=rename_map)
        .style.format(
            {
                f"{yr0} Profit": "${:+,.0f}",
                f"{yr_end} Profit": "${:+,.0f}",
                f"Shift ({yr0}→{yr_end})": "${:+,.0f}",
                "6-Yr Cumulative Profit": "${:+,.0f}",
                "6-Yr Rev Sharpe": "{:.2f}",
                "6-Yr Profit Sharpe": "{:+.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_tab_portfolio(offline: Dict[str, Any]) -> None:
    st.subheader("Toronto Rental Arbitrage Screener — 42 Unseen Held-Out Listings")
    if "portfolio" not in offline:
        st.info("Run `scripts/run_evaluation.py` to populate the portfolio arbitrage screener.")
        return

    pdf = offline["portfolio"].copy()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Profitable under Static", f"{(pdf['static_profit'] > 0).sum()} / {len(pdf)}")
    k2.metric("Profitable under DQN Rev-Max", f"{(pdf['dqn_revmax_profit'] > 0).sum()} / {len(pdf)}")
    k3.metric("Arbitrage Flips (Loss → Profit)", f"{int(pdf['flipped_profitable_vs_static'].sum())} listings")
    k4.metric("Median Profit Lift vs Static", f"+${pdf['profit_lift_vs_static'].median():,.0f}/yr")

    pdf["Status"] = np.where(
        pdf["flipped_profitable_vs_static"] == 1,
        "Flipped Unprofitable → Profitable by RL",
        np.where(pdf["dqn_revmax_profit"] > 0, "Profitable Arbitrage", "Unprofitable Arbitrage"),
    )
    fig_sc = px.scatter(
        pdf,
        x="static_profit",
        y="dqn_revmax_profit",
        color="Status",
        size="estimated_monthly_rent",
        hover_data=[
            "name",
            "neighbourhood",
            "room_type",
            "base_price",
            "estimated_monthly_rent",
            "dqn_revmax_profit_sharpe",
            "dqn_risk_profit_sharpe",
        ],
        color_discrete_map={
            "Flipped Unprofitable → Profitable by RL": "#10B981",
            "Profitable Arbitrage": "#3B82F6",
            "Unprofitable Arbitrage": "#EF4444",
        },
        title="Static vs. Double DQN Annual Net Arbitrage Profit (CAD)",
    )
    lo = min(pdf["static_profit"].min(), pdf["dqn_revmax_profit"].min()) - 1000
    hi = max(pdf["static_profit"].max(), pdf["dqn_revmax_profit"].max()) + 1000
    fig_sc.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="#64748B"))
    fig_sc.add_hline(y=0, line_dash="dot", line_color="#DC2626")
    fig_sc.add_vline(x=0, line_dash="dot", line_color="#DC2626")
    fig_sc.update_layout(height=440)
    st.plotly_chart(fig_sc, width="stretch")

    st.dataframe(
        pdf[
            [
                "neighbourhood",
                "room_type",
                "bedrooms",
                "base_price",
                "estimated_monthly_rent",
                "static_profit",
                "dqn_revmax_profit",
                "dqn_risk_profit",
                "dqn_revmax_profit_sharpe",
                "dqn_risk_profit_sharpe",
                "flipped_profitable_vs_static",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def render_tab_stress_training(offline: Dict[str, Any]) -> None:
    st.subheader("Anti-Circularity Multi-Regime Stress Tests & Training Diagnostics")
    if "evaluation" in offline:
        rdf = pd.DataFrame(
            [
                {"regime": SHORT_REGIME_LABELS.get(rk, rinfo["label"].split(" (")[0]), **p}
                for rk, rinfo in offline["evaluation"]["regimes"].items()
                for p in rinfo["policies"]
            ]
        )
        s1, s2 = st.columns(2)
        for col_box, y_col, y_lbl, title, y_range in (
            (s1, "mean_oracle_capture_pct", "Oracle Capture (%)", "Oracle Revenue Capture (%) Across Stress Regimes", [60, 105]),
            (s2, "mean_nightly_rev_sharpe", "Nightly Revenue Sharpe", "Nightly Revenue Sharpe Ratio Across Stress Regimes", None),
        ):
            fig = px.bar(
                rdf,
                x="regime",
                y=y_col,
                color="policy_name",
                barmode="group",
                title=title,
                labels={y_col: y_lbl, "regime": "", "policy_name": ""},
            )
            if y_range:
                fig.update_yaxes(range=y_range)
            fig.update_xaxes(tickangle=0)
            fig.update_layout(height=440, margin=dict(t=60, b=110), legend=BOTTOM_LEGEND)
            col_box.plotly_chart(fig, width="stretch")

    if "training" in offline:
        tr = offline["training"]
        fuzzy_hist = tr.get("fuzzy_q_history") or offline.get("fuzzy", {}).get("fuzzy_q_history", [])
        t1, t2 = st.columns(2)
        with t1:
            fig_lc = go.Figure()
            for lbl, hist, col in (
                ("Crisp Tabular Q", tr.get("tabular_q_history", []), POLICY_COLORS["tabular_q"]),
                ("Fuzzy Q-Learning (FQL)", fuzzy_hist, POLICY_COLORS["fuzzy_q"]),
                ("Double DQN (Rev-Max)", tr.get("double_dqn_revmax_history", []), POLICY_COLORS["dqn_revmax"]),
                ("Double DQN (Risk-Averse)", tr.get("double_dqn_risk_averse_history", []), POLICY_COLORS["dqn_risk_averse"]),
            ):
                if hist:
                    fig_lc.add_trace(
                        go.Scatter(
                            x=np.linspace(0, 100, len(hist)),
                            y=[h["mean_norm_revenue"] for h in hist],
                            mode="lines+markers",
                            name=lbl,
                            line=dict(color=col, width=2.5),
                        )
                    )
            fig_lc.update_layout(
                title="Validation Learning Curves (Unseen Listings)",
                xaxis_title="Training Progress (%)",
                yaxis_title="Mean Normalized Revenue",
                height=360,
            )
            st.plotly_chart(fig_lc, width="stretch")

        with t2:
            sweep = pd.DataFrame(tr.get("lambda_sweep", []))
            if len(sweep):
                fig_sw = px.scatter(
                    sweep,
                    x="std_norm_revenue",
                    y="mean_norm_revenue",
                    color="episode_rev_sharpe",
                    text=sweep["lambda"].apply(lambda x: f"λ={x:.2f}"),
                    size_max=18,
                    title=f"Mean-Variance λ Pareto Frontier (Selected λ* = {tr['selected_risk_aversion_lambda']:.2f})",
                    labels={
                        "std_norm_revenue": "Revenue Std Dev (Lower = Safer)",
                        "mean_norm_revenue": "Expected Normalized Revenue",
                        "episode_rev_sharpe": "Episode Sharpe",
                    },
                )
                fig_sw.update_traces(textposition="top center", marker=dict(size=14), cliponaxis=False)
                fig_sw.update_yaxes(
                    range=[float(sweep["mean_norm_revenue"].min()) - 0.008, float(sweep["mean_norm_revenue"].max()) + 0.012]
                )
                fig_sw.update_layout(height=370)
                st.plotly_chart(fig_sw, width="stretch")


def render_tab_area_dynamics(offline: Dict[str, Any]) -> None:
    st.subheader("Area-Level Long-Term vs. Short-Term Rate & Occupancy Velocity")
    if "area_districts" not in offline:
        st.info("Run `scripts/run_evaluation.py` to generate area dynamics statistics.")
        return

    macro = offline.get("evaluation", {}).get("area_dynamics", {}).get("city_macro_benchmarks", {})
    if macro:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("City STR Saturation Decay", f"{macro.get('str_saturation_decay_pct_yr', -4.5):+.1f}%/yr")
        m2.metric("City STR Same-Store Occ YoY", f"{macro.get('str_citywide_same_store_occ_yoy_pct', 0.0):+.2f}%")
        m3.metric("Toronto LTR 5-Yr CAGR (2021–26)", f"{macro.get('ltr_5yr_cagr_2021_2026_pct_yr', 3.84):+.2f}%/yr")
        m4.metric("Toronto LTR Post-2023 Pace", f"{macro.get('ltr_post_peak_pace_2023_2026_pct_yr', -4.33):+.2f}%/yr")

    granularity = st.radio(
        "Area Granularity",
        ["10 Toronto Rental Districts", "Top Neighbourhoods (>= 80 Active Listings)"],
        horizontal=True,
    )
    adf = (
        offline["area_districts"].copy()
        if granularity.startswith("10")
        else offline["area_neighbourhoods"].copy()
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_r = go.Figure(
            [
                go.Bar(
                    y=adf["area_label"],
                    x=adf["str_est_annual_yield_change_pct"],
                    name="STR Annual Yield Pace (%/yr)",
                    orientation="h",
                    marker_color="#10B981",
                ),
                go.Bar(
                    y=adf["area_label"],
                    x=adf["ltr_est_annual_rate_change_pct"],
                    name="LTR Annual Rent Pace (%/yr)",
                    orientation="h",
                    marker_color="#F59E0B",
                ),
            ]
        )
        fig_r.add_vline(x=0, line_color="#94A3B8")
        fig_r.update_layout(
            title="STR Yield vs. LTR Rent Change Pace by Area (%/yr)",
            xaxis_title="Annual Change (%/yr)",
            barmode="group",
            height=440,
            legend=BOTTOM_LEGEND,
            margin=dict(t=55, b=85),
        )
        st.plotly_chart(fig_r, width="stretch")

    with c2:
        fig_o = px.scatter(
            adf,
            x="str_same_store_occ_yoy_pct",
            y="str_occ_fill_accel_30_vs_90_pp",
            size="str_count",
            color="str_to_ltr_coverage_ratio",
            text="area_label",
            color_continuous_scale="RdYlGn",
            title="STR Same-Store Occupancy Growth YoY (%) vs. Near-Term Fill Speed (+pp)",
            labels={
                "str_same_store_occ_yoy_pct": "Same-Store Occ YoY (%)",
                "str_occ_fill_accel_30_vs_90_pp": "30d vs. 90d Fill Acceleration (+pp)",
                "str_to_ltr_coverage_ratio": "STR/LTR Ratio",
            },
        )
        fig_o.add_vline(x=0, line_dash="dash", line_color="#94A3B8")
        fig_o.update_traces(textposition="top center")
        fig_o.update_layout(height=440)
        st.plotly_chart(fig_o, width="stretch")

    disp_cols = [
        "area_label",
        "str_count",
        "str_median_rate_cad",
        "str_cohort_rate_spread_pct",
        "str_est_annual_yield_change_pct",
        "str_occ_l365d_pct",
        "str_same_store_occ_yoy_pct",
        "str_occ_fill_accel_30_vs_90_pp",
        "ltr_count",
        "ltr_median_est_rent_cad",
        "ltr_cohort_rate_spread_pct",
        "ltr_est_annual_rate_change_pct",
        "ltr_occ_90d_pct",
        "ltr_occ_fill_accel_30_vs_90_pp",
        "str_to_ltr_coverage_ratio",
    ]
    st.dataframe(adf[[c for c in disp_cols if c in adf.columns]], width="stretch", hide_index=True)


def main() -> None:
    showcase_df, all_df, priors = load_data()
    offline = load_offline_artifacts()
    agents = load_trained_agents()
    cfg = render_sidebar(showcase_df, all_df, priors, offline)

    eval_bundle = run_cached_listing_eval(
        listing_id=cfg["listing_id"],
        use_showcase=cfg["use_showcase"],
        regime_key=cfg["regime_key"],
        n_years=cfg["n_years"],
        airbnb_fee_rate=cfg["airbnb_fee_rate"],
        cleaning_fee_per_stay=cfg["cleaning_fee_per_stay"],
        avg_stay_nights=cfg["avg_stay_nights"],
        include_utilities_ops=cfg["include_utilities_ops"],
        lease_start_month=cfg["lease_start_month"],
        rent_scale_pct=cfg["rent_scale_pct"],
        seed=2026,
    )
    listing: ListingProfile = eval_bundle["listing"]
    results: Dict[str, Any] = eval_bundle["results"]

    st.title("Toronto Airbnb Dynamic Pricing RL & Arbitrage Dashboard")
    tags = [
        lbl
        for cond, lbl in (
            (listing.has_parking, "Parking"),
            (listing.has_in_unit_laundry, "In-Unit Laundry"),
            (listing.has_gym_or_pool, "Gym/Pool"),
            (listing.is_basement_suite, "Basement Suite"),
        )
        if cond
    ]
    st.markdown(
        f"**{listing.name}** — `{listing.neighbourhood}` ({listing.rental_district}) • "
        f"`{listing.room_type}` • `{listing.bedrooms:.0f} BR / {listing.bathrooms:.1f} BA` • "
        f"Sleeps `{listing.accommodates}` • *{', '.join(tags) or 'Standard Amenities'}*"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Host Static Base Price", f"${listing.base_price:,.0f}/night")
    c2.metric(
        "Local Peer Median",
        f"${listing.competitor_base_price:,.0f}/night",
        delta=f"{(listing.price_to_peer_ratio - 1)*100:+.0f}% vs peers",
        delta_color="inverse",
    )
    c3.metric(
        "Dynamic Long-Term Lease",
        f"${listing.estimated_monthly_rent:,.0f}/mo",
        delta=f"{listing.hedonic_property_factor:.2f}x district anchor (${listing.district_benchmark_rent:,.0f})",
        delta_color="off",
    )
    c4.metric(
        "Avg Monthly Utilities & Ops",
        f"${listing.monthly_ops_cost:,.0f}/mo" if cfg["include_utilities_ops"] else "$0/mo (off)",
    )
    c5.metric(
        "Historical Appeal / Tightness",
        f"{listing.listing_appeal_score:+.2f} / {listing.market_tightness_prior:.0%}",
    )

    tabs = st.tabs(
        [
            "1. Revenue, Profit & Sharpe",
            "2. Policy Lab (Rev-Max vs Risk-Averse & Fuzzy Q)",
            "3. Where the Agent Wins or Loses",
            "4. 6-Year Yield Decay & Rent Shift",
            "5. Portfolio Arbitrage Screener",
            "6. Stress Tests & Training Curves",
            "7. Area STR/LTR Rate & Occupancy Trends",
        ]
    )
    with tabs[0]:
        render_tab_overview(results, eval_bundle["summary_df"], cfg)
    with tabs[1]:
        render_tab_policy_lab(agents, listing)
    with tabs[2]:
        render_tab_attribution(results)
    with tabs[3]:
        render_tab_six_year(eval_bundle, results, cfg)
    with tabs[4]:
        render_tab_portfolio(offline)
    with tabs[5]:
        render_tab_stress_training(offline)
    with tabs[6]:
        render_tab_area_dynamics(offline)


if __name__ == "__main__":
    main()
