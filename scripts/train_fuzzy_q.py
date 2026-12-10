"""Train Fuzzy Q-Learning (FQL) on the exact same Toronto train/val split as Tabular Q-Learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.train_agents import evaluate_policy_on_paths, load_listing_splits
from src.agents.tabular_q import FuzzyQLearningAgent, TabularQConfig, TabularQLearningAgent
from src.env.demand_model import DEMAND_REGIMES
from src.env.pricing_env import ANNUAL_CALENDAR_SPECS, sample_market_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fuzzy Q-Learning (FQL) agent.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--episodes", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_profiles, val_profiles, _ = load_listing_splits(
        args.processed_dir, val_size=200, seed=args.seed
    )

    fuzzy_agent = FuzzyQLearningAgent()
    fuzzy_hist = fuzzy_agent.train(
        train_profiles,
        val_profiles,
        config=TabularQConfig(episodes=args.episodes, eval_every=20_000, seed=args.seed),
    )
    fuzzy_agent.save(args.artifacts_dir / "fuzzy_q.npz")

    # Apples-to-apples CRN comparison against Crisp Tabular Q-Learning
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

    fuzzy_metrics = evaluate_policy_on_paths(fuzzy_agent, val_profiles, val_paths)
    out = {
        "episodes": args.episodes,
        "fuzzy_q_history": fuzzy_hist,
        "val_metrics": fuzzy_metrics,
    }
    tab_path = args.artifacts_dir / "tabular_q.npz"
    if tab_path.exists():
        tab_agent = TabularQLearningAgent.load(tab_path)
        tab_metrics = evaluate_policy_on_paths(tab_agent, val_profiles, val_paths)
        out["crisp_tabular_val_metrics"] = tab_metrics
        print(
            f"\n[Crisp vs Fuzzy Ablation] Crisp Tabular Q: rev={tab_metrics['mean_norm_revenue']:.4f}, "
            f"sharpe={tab_metrics['episode_rev_sharpe']:.4f}, occ={tab_metrics['occupancy_rate']:.1%}"
        )
    print(
        f"[Crisp vs Fuzzy Ablation] Fuzzy Q-Learning: rev={fuzzy_metrics['mean_norm_revenue']:.4f}, "
        f"sharpe={fuzzy_metrics['episode_rev_sharpe']:.4f}, occ={fuzzy_metrics['occupancy_rate']:.1%}"
    )
    with (args.artifacts_dir / "fuzzy_q_history.json").open("w") as f:
        json.dump(out, f, indent=2)

    # Also integrate Fuzzy Q-Learning into training_summary.json if present
    summary_path = args.artifacts_dir / "training_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        summary["fuzzy_q_history"] = fuzzy_hist
        summary.setdefault("val_comparison", {})[fuzzy_agent.name] = fuzzy_metrics
        summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
