"""Train Tabular Q-Learning, Revenue-Max Double DQN, and Mean-Variance Risk-Averse Double DQN.

Enforces a strict train / validation / held-out-showcase split across Toronto's
7,768 active listings so every demo listing tests genuine zero-shot generalization.
Also runs a principled lambda sensitivity sweep on the validation split to choose
an optimal risk-aversion coefficient for the Mean-Variance Double DQN agent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.agents.baselines import (
    ClairvoyantDPOracle,
    PricingPolicy,
    SeasonalHeuristicPolicy,
    StaticBaselinePolicy,
)
from src.agents.double_dqn import DoubleDQNAgent, DoubleDQNConfig
from src.agents.tabular_q import FuzzyQLearningAgent, TabularQConfig, TabularQLearningAgent
from src.env.demand_model import DEMAND_REGIMES, ListingProfile
from src.env.pricing_env import ANNUAL_CALENDAR_SPECS, AirbnbPricingEnv, sample_market_path


def load_listing_splits(
    processed_dir: Path,
    val_size: int = 200,
    seed: int = 42,
) -> tuple[List[ListingProfile], List[ListingProfile], List[ListingProfile]]:
    """Split Toronto listings into disjoint (train, val, held-out showcase) sets."""
    clean_df = pd.read_parquet(processed_dir / "listings_clean.parquet")
    showcase_df = pd.read_parquet(processed_dir / "showcase_listings.parquet")
    priors = json.loads((processed_dir / "market_priors.json").read_text())

    showcase_ids = set(showcase_df["listing_id"].tolist())
    non_showcase = clean_df[~clean_df["listing_id"].isin(showcase_ids)].copy()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(non_showcase))
    val_df = non_showcase.iloc[perm[:val_size]].reset_index(drop=True)
    train_df = non_showcase.iloc[perm[val_size:]].reset_index(drop=True)

    train_profiles = [ListingProfile.from_row(r, priors) for _, r in train_df.iterrows()]
    val_profiles = [ListingProfile.from_row(r, priors) for _, r in val_df.iterrows()]
    showcase_profiles = [ListingProfile.from_row(r, priors) for _, r in showcase_df.iterrows()]
    return train_profiles, val_profiles, showcase_profiles


def evaluate_policy_on_paths(
    policy: PricingPolicy,
    listings: List[ListingProfile],
    paths_per_listing: List[List[Any]],
    regime_name: str = "base",
) -> Dict[str, float]:
    """Evaluate a policy on pre-sampled CRN episode paths (fast, apples-to-apples)."""
    regime = DEMAND_REGIMES[regime_name]
    env = AirbnbPricingEnv(listings, regime=regime, seed=0)
    norm_revs: List[float] = []
    revs: List[float] = []
    booked_flags: List[float] = []
    mults_booked: List[float] = []
    lead_booked: List[float] = []

    for prof, ep_paths in zip(listings, paths_per_listing):
        for path in ep_paths:
            s = env.reset(listing=prof, path=path)
            done = False
            ep_rev = 0.0
            ep_norm = 0.0
            ep_booked = 0.0
            while not done:
                a = policy.select_action(s)
                ns, r, done, info = env.step(a)
                ep_rev += r
                ep_norm += info["normalized_reward"]
                if info["booked"]:
                    ep_booked = 1.0
                    mults_booked.append(info["multiplier"])
                    lead_booked.append(info["days_to_check_in"])
                if ns is not None:
                    s = ns
            norm_revs.append(ep_norm)
            revs.append(ep_rev)
            booked_flags.append(ep_booked)

    nr = np.array(norm_revs, dtype=np.float64)
    rv = np.array(revs, dtype=np.float64)
    mean_nr = float(nr.mean())
    std_nr = float(nr.std())
    return {
        "mean_norm_revenue": round(mean_nr, 4),
        "std_norm_revenue": round(std_nr, 4),
        "var_norm_revenue": round(float(nr.var()), 4),
        "episode_rev_sharpe": round(mean_nr / max(std_nr, 1e-6), 4),
        "mean_nightly_revpar_cad": round(float(rv.mean()), 2),
        "occupancy_rate": round(float(np.mean(booked_flags)), 4),
        "avg_booked_multiplier": round(float(np.mean(mults_booked)) if mults_booked else 0.0, 4),
        "avg_days_before_checkin_booked": round(float(np.mean(lead_booked)) if lead_booked else 0.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL pricing agents and compare policies.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--tabular-episodes", type=int, default=160_000)
    parser.add_argument("--dqn-episodes", type=int, default=32_000)
    parser.add_argument("--sweep-episodes", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_profiles, val_profiles, showcase_profiles = load_listing_splits(
        args.processed_dir, val_size=200, seed=args.seed
    )
    print(
        f"Loaded splits -> train={len(train_profiles)}, val={len(val_profiles)}, "
        f"held-out showcase={len(showcase_profiles)}"
    )

    rng_val = np.random.default_rng(args.seed + 777)
    val_paths = []
    for prof in val_profiles:
        ep_list = []
        for k in range(12):
            doy, month, season, wknd = ANNUAL_CALENDAR_SPECS[(k * 30 + 7) % 365]
            ep_list.append(
                sample_market_path(prof, season, wknd, DEMAND_REGIMES["base"], rng_val, month=month, day_of_year=doy)
            )
        val_paths.append(ep_list)

    # 1a. Train Crisp Tabular Q-Learning
    print("\n=== 1/5 Training Crisp Tabular Q-Learning ===")
    tab_agent = TabularQLearningAgent()
    tab_hist = tab_agent.train(
        train_profiles,
        val_profiles,
        config=TabularQConfig(episodes=args.tabular_episodes, eval_every=20_000, seed=args.seed),
    )
    tab_agent.save(args.artifacts_dir / "tabular_q.npz")

    # 1b. Train Fuzzy Q-Learning (FQL) with 5-set Ruspini lead-time memberships
    print("\n=== 2/5 Training Fuzzy Q-Learning (FQL) ===")
    fuzzy_agent = FuzzyQLearningAgent()
    fuzzy_hist = fuzzy_agent.train(
        train_profiles,
        val_profiles,
        config=TabularQConfig(episodes=args.tabular_episodes + 40_000, eval_every=20_000, seed=args.seed),
    )
    fuzzy_agent.save(args.artifacts_dir / "fuzzy_q.npz")

    # 2. Train Risk-Neutral Double DQN (lambda = 0.0)
    print("\n=== 3/5 Training Double DQN (Revenue-Max, lambda=0.0) ===")
    dqn_rev = DoubleDQNAgent(hidden_dim=128, risk_aversion_lambda=0.0, seed=args.seed)
    dqn_rev_hist = dqn_rev.train(
        train_profiles,
        val_profiles,
        config=DoubleDQNConfig(
            episodes=args.dqn_episodes,
            risk_aversion_lambda=0.0,
            eval_every=4_000,
            seed=args.seed,
        ),
    )
    dqn_rev.save(args.artifacts_dir / "double_dqn_revmax.pt")

    # 3. Lambda Hyperparameter Sweep on Validation Split
    print("\n=== 4/5 Mean-Variance Lambda Sensitivity Sweep ===")
    candidate_lambdas = [0.25, 0.45, 0.70, 1.00]
    revmax_val = evaluate_policy_on_paths(dqn_rev, val_profiles, val_paths)
    sweep_results: List[Dict[str, Any]] = [
        {"lambda": 0.0, "source": "full_revmax", **revmax_val}
    ]
    for lam in candidate_lambdas:
        probe = DoubleDQNAgent(hidden_dim=128, risk_aversion_lambda=lam, seed=args.seed + int(lam * 100))
        probe.train(
            train_profiles,
            val_profiles,
            config=DoubleDQNConfig(
                episodes=args.sweep_episodes,
                risk_aversion_lambda=lam,
                eval_every=args.sweep_episodes,
                seed=args.seed + int(lam * 100),
            ),
        )
        metrics = evaluate_policy_on_paths(probe, val_profiles, val_paths)
        rel_rev = metrics["mean_norm_revenue"] / max(revmax_val["mean_norm_revenue"], 1e-6)
        var_red = 1.0 - metrics["var_norm_revenue"] / max(revmax_val["var_norm_revenue"], 1e-6)
        rec = {
            "lambda": lam,
            "rev_retention_vs_revmax": round(rel_rev, 4),
            "variance_reduction_vs_revmax": round(var_red, 4),
            **metrics,
        }
        sweep_results.append(rec)
        print(
            f"  [Sweep λ={lam:.2f}] rev={metrics['mean_norm_revenue']:.4f} "
            f"(ret={rel_rev:.1%}) | var_red={var_red:+.1%} | "
            f"ep_sharpe={metrics['episode_rev_sharpe']:.4f} | occ={metrics['occupancy_rate']:.1%}"
        )

    eligible = [
        r for r in sweep_results
        if r["lambda"] > 0 and r["rev_retention_vs_revmax"] >= 0.94
    ]
    if eligible:
        best_rec = max(eligible, key=lambda r: r["episode_rev_sharpe"])
    else:
        best_rec = max(
            [r for r in sweep_results if r["lambda"] > 0],
            key=lambda r: r["episode_rev_sharpe"],
        )
    best_lambda = float(best_rec["lambda"])
    print(f"--> Selected optimal risk-aversion coefficient: lambda* = {best_lambda:.2f}")

    # 4. Train Full Mean-Variance Risk-Averse Double DQN at lambda*
    print(f"\n=== 5/5 Training Double DQN (Risk-Averse, lambda={best_lambda:.2f}) ===")
    dqn_risk = DoubleDQNAgent(
        hidden_dim=128,
        risk_aversion_lambda=best_lambda,
        seed=args.seed + 500,
        name=f"Double DQN (Risk-Averse λ={best_lambda:.2f})",
    )
    dqn_risk_hist = dqn_risk.train(
        train_profiles,
        val_profiles,
        config=DoubleDQNConfig(
            episodes=args.dqn_episodes,
            risk_aversion_lambda=best_lambda,
            eval_every=4_000,
            seed=args.seed + 500,
        ),
    )
    dqn_risk.save(args.artifacts_dir / "double_dqn_risk_averse.pt")

    # CRN comparison across policies on held-out validation split
    print("\n=== HELD-OUT VALIDATION SUMMARY (200 unseen listings × 12 nights = 2,400 episodes) ===")
    policies: List[PricingPolicy] = [
        StaticBaselinePolicy(),
        SeasonalHeuristicPolicy(),
        tab_agent,
        fuzzy_agent,
        dqn_rev,
        dqn_risk,
        ClairvoyantDPOracle(regime=DEMAND_REGIMES["base"]),
    ]
    val_comparison: Dict[str, Any] = {}
    for pol in policies:
        m = evaluate_policy_on_paths(pol, val_profiles, val_paths)
        val_comparison[pol.name] = m
        print(
            f"  {pol.name:34s} | rev={m['mean_norm_revenue']:.4f} | "
            f"std={m['std_norm_revenue']:.4f} | sharpe={m['episode_rev_sharpe']:.4f} | "
            f"occ={m['occupancy_rate']:.1%} | mult={m['avg_booked_multiplier']:.2f}x | "
            f"lead={m['avg_days_before_checkin_booked']:.1f}d"
        )

    summary = {
        "train_listing_count": len(train_profiles),
        "val_listing_count": len(val_profiles),
        "showcase_listing_count": len(showcase_profiles),
        "selected_risk_aversion_lambda": best_lambda,
        "lambda_sweep": sweep_results,
        "tabular_q_history": tab_hist,
        "fuzzy_q_history": fuzzy_hist,
        "double_dqn_revmax_history": dqn_rev_hist,
        "double_dqn_risk_averse_history": dqn_risk_hist,
        "val_comparison": val_comparison,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    with (args.artifacts_dir / "training_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll models & training logs saved to {args.artifacts_dir}/ in {summary['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
