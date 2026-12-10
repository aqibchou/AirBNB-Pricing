"""Tabular Q-Learning agent over 1,920 discretized market + listing-position states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.agents.baselines import PricingPolicy
from src.env.demand_model import ACTION_MULTIPLIERS, DEMAND_REGIMES, DemandRegime, ListingProfile
from src.env.fuzzy import FUZZY_LEAD_LUT, active_fuzzy_memberships
from src.env.pricing_env import (
    AirbnbPricingEnv,
    DISCOUNT_GAMMA,
    NUM_ACTIONS,
    PricingState,
    TABULAR_STATE_SHAPE,
    discretize_state,
)


@dataclass(frozen=True)
class TabularQConfig:
    """Hyperparameters for Tabular Q-Learning."""

    episodes: int = 160_000
    gamma: float = DISCOUNT_GAMMA
    eps_start: float = 1.0
    eps_end: float = 0.04
    eps_decay_fraction: float = 0.75
    alpha_decay_c: float = 0.015
    alpha_power: float = 0.65
    q_init: float = 0.55
    eval_every: int = 10_000
    eval_episodes: int = 1_000
    seed: int = 42


def _quick_eval(
    policy: PricingPolicy,
    eval_listings: List[ListingProfile],
    regime: DemandRegime,
    n_episodes: int,
    seed: int,
) -> Dict[str, float]:
    env = AirbnbPricingEnv(eval_listings, regime=regime, seed=seed)
    norm_revs = np.empty(n_episodes, dtype=np.float64)
    booked = np.empty(n_episodes, dtype=np.float64)
    for ep in range(n_episodes):
        s = env.reset()
        done = False
        ep_norm = 0.0
        ep_booked = 0.0
        while not done:
            a = policy.select_action(s)
            ns, _, done, info = env.step(a)
            ep_norm += info["normalized_reward"]
            if info["booked"]:
                ep_booked = 1.0
            if ns is not None:
                s = ns
        norm_revs[ep] = ep_norm
        booked[ep] = ep_booked
    return {
        "mean_norm_revenue": round(float(norm_revs.mean()), 4),
        "booking_rate": round(float(booked.mean()), 4),
    }


class TabularQLearningAgent(PricingPolicy):
    """Interpretable Tabular Q-Learning agent trained on normalized pure revenue."""

    def __init__(self, q_init: float = 0.55) -> None:
        self.name = "Tabular Q-Learning"
        self.q_table = np.full(
            (*TABULAR_STATE_SHAPE, NUM_ACTIONS), q_init, dtype=np.float64
        )
        self.visit_counts = np.zeros(
            (*TABULAR_STATE_SHAPE, NUM_ACTIONS), dtype=np.int64
        )

    def action_values(self, state: PricingState) -> np.ndarray:
        idx = discretize_state(state)
        return self.q_table[idx].copy()

    def select_action(self, state: PricingState) -> int:
        idx = discretize_state(state)
        return int(np.argmax(self.q_table[idx]))

    def train(
        self,
        train_listings: List[ListingProfile],
        val_listings: List[ListingProfile],
        config: TabularQConfig = TabularQConfig(),
        regime: DemandRegime = DEMAND_REGIMES["base"],
    ) -> List[Dict[str, Any]]:
        """Train via off-policy Q-learning with adaptive Robbins-Monro step sizes."""
        env = AirbnbPricingEnv(train_listings, regime=regime, seed=config.seed)
        rng = np.random.default_rng(config.seed + 101)
        decay_episodes = max(1, int(config.episodes * config.eps_decay_fraction))
        history: List[Dict[str, Any]] = []

        for ep in range(1, config.episodes + 1):
            frac = min(1.0, (ep - 1) / decay_episodes)
            eps = config.eps_start + (config.eps_end - config.eps_start) * frac

            s = env.reset()
            s_idx = discretize_state(s)
            done = False

            while not done:
                if rng.random() < eps:
                    a = int(rng.integers(0, NUM_ACTIONS))
                else:
                    a = int(np.argmax(self.q_table[s_idx]))

                ns, _, done, info = env.step(a)
                r_norm = float(info["normalized_reward"])

                self.visit_counts[s_idx][a] += 1
                n_sa = self.visit_counts[s_idx][a]
                alpha = 1.0 / ((1.0 + config.alpha_decay_c * n_sa) ** config.alpha_power)

                if done or ns is None:
                    target = r_norm
                else:
                    ns_idx = discretize_state(ns)
                    target = r_norm + config.gamma * float(np.max(self.q_table[ns_idx]))

                self.q_table[s_idx][a] += alpha * (target - self.q_table[s_idx][a])

                if not done and ns is not None:
                    s_idx = ns_idx

            if ep % config.eval_every == 0 or ep == config.episodes:
                val_metrics = _quick_eval(
                    self, val_listings, regime, config.eval_episodes, seed=config.seed + 999
                )
                visited_states = int((self.visit_counts.sum(axis=-1) > 0).sum())
                total_states = int(np.prod(TABULAR_STATE_SHAPE))
                record = {
                    "episode": ep,
                    "epsilon": round(float(eps), 4),
                    "visited_states_pct": round(visited_states / total_states, 4),
                    "mean_q_max": round(float(np.max(self.q_table, axis=-1).mean()), 4),
                    **val_metrics,
                }
                history.append(record)
                print(
                    f"[TabularQ] ep={ep:6d}/{config.episodes} | eps={eps:.3f} | "
                    f"val_norm_rev={val_metrics['mean_norm_revenue']:.4f} | "
                    f"val_occ={val_metrics['booking_rate']:.3f} | "
                    f"coverage={record['visited_states_pct']:.1%}"
                )

        return history

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            q_table=self.q_table,
            visit_counts=self.visit_counts,
            action_multipliers=ACTION_MULTIPLIERS,
        )

    @classmethod
    def load(cls, path: Path) -> "TabularQLearningAgent":
        data = np.load(path)
        agent = cls()
        agent.q_table = data["q_table"].astype(np.float64)
        agent.visit_counts = data["visit_counts"].astype(np.int64)
        return agent


class FuzzyQLearningAgent(PricingPolicy):
    """Fuzzy Q-Learning (FQL) using smooth Ruspini fuzzy memberships on days_to_check_in.

    Eliminates hard discretization cliffs across lead-time bucket boundaries while
    keeping the exact same (4, 2, 5, 4, 4, 3, 7) parameter count as crisp Tabular Q:
      Q_fuzzy(s, a) = sum_k mu_k(d) * Q(s_other, k, a)
      Q(s_other, k, a) += alpha_k * (mu_k(d) / sum_j mu_j(d)^2) * delta_TD
    """

    def __init__(self, q_init: float = 0.55) -> None:
        self.name = "Fuzzy Q-Learning (FQL)"
        self.q_table = np.full(
            (*TABULAR_STATE_SHAPE, NUM_ACTIONS), q_init, dtype=np.float64
        )
        self.visit_counts = np.zeros(
            (*TABULAR_STATE_SHAPE, NUM_ACTIONS), dtype=np.float64
        )

    def _other_indices(self, state: PricingState) -> tuple[int, int, int, int, int]:
        s_idx, wknd_idx, _, occ_idx, comp_idx, pos_idx = discretize_state(state)
        return (s_idx, wknd_idx, occ_idx, comp_idx, pos_idx)

    def action_values(self, state: PricingState) -> np.ndarray:
        s_idx, wknd_idx, occ_idx, comp_idx, pos_idx = self._other_indices(state)
        d = int(np.clip(state.days_to_check_in, 0, 30))
        mu = FUZZY_LEAD_LUT[d]
        q_slice = self.q_table[s_idx, wknd_idx, :, occ_idx, comp_idx, pos_idx, :]
        return mu @ q_slice

    def select_action(self, state: PricingState) -> int:
        return int(np.argmax(self.action_values(state)))

    def train(
        self,
        train_listings: List[ListingProfile],
        val_listings: List[ListingProfile],
        config: TabularQConfig = TabularQConfig(),
        regime: DemandRegime = DEMAND_REGIMES["base"],
    ) -> List[Dict[str, Any]]:
        """Train via Fuzzy Q-Learning with normalized LMS membership-weighted TD updates."""
        env = AirbnbPricingEnv(train_listings, regime=regime, seed=config.seed)
        rng = np.random.default_rng(config.seed + 303)
        decay_episodes = max(1, int(config.episodes * config.eps_decay_fraction))
        history: List[Dict[str, Any]] = []

        for ep in range(1, config.episodes + 1):
            frac = min(1.0, (ep - 1) / decay_episodes)
            eps = config.eps_start + (config.eps_end - config.eps_start) * frac

            s = env.reset()
            done = False

            while not done:
                s_idx, wknd_idx, occ_idx, comp_idx, pos_idx = self._other_indices(s)
                d_cur = int(np.clip(s.days_to_check_in, 0, 30))
                active_cur = active_fuzzy_memberships(d_cur)

                q_slice = self.q_table[s_idx, wknd_idx, :, occ_idx, comp_idx, pos_idx, :]
                q_cur = FUZZY_LEAD_LUT[d_cur] @ q_slice

                if rng.random() < eps:
                    a = int(rng.integers(0, NUM_ACTIONS))
                else:
                    a = int(np.argmax(q_cur))

                ns, _, done, info = env.step(a)
                r_norm = float(info["normalized_reward"])

                if done or ns is None:
                    target = r_norm
                else:
                    ns_i, nw_i, no_i, nc_i, np_i = self._other_indices(ns)
                    d_nxt = int(np.clip(ns.days_to_check_in, 0, 30))
                    q_nxt = FUZZY_LEAD_LUT[d_nxt] @ self.q_table[ns_i, nw_i, :, no_i, nc_i, np_i, :]
                    target = r_norm + config.gamma * float(np.max(q_nxt))

                td_error = target - float(q_cur[a])
                mu_sq_sum = sum(w * w for _, w in active_cur)
                for k_lead, mu_k in active_cur:
                    self.visit_counts[s_idx, wknd_idx, k_lead, occ_idx, comp_idx, pos_idx, a] += mu_k
                    n_eff = self.visit_counts[s_idx, wknd_idx, k_lead, occ_idx, comp_idx, pos_idx, a]
                    alpha = 1.0 / ((1.0 + config.alpha_decay_c * n_eff) ** config.alpha_power)
                    self.q_table[s_idx, wknd_idx, k_lead, occ_idx, comp_idx, pos_idx, a] += (
                        alpha * (mu_k / mu_sq_sum) * td_error
                    )

                if not done and ns is not None:
                    s = ns

            if ep % config.eval_every == 0 or ep == config.episodes:
                val_metrics = _quick_eval(
                    self, val_listings, regime, config.eval_episodes, seed=config.seed + 999
                )
                visited_states = int((self.visit_counts.sum(axis=-1) > 0).sum())
                total_states = int(np.prod(TABULAR_STATE_SHAPE))
                record = {
                    "episode": ep,
                    "epsilon": round(float(eps), 4),
                    "visited_states_pct": round(visited_states / total_states, 4),
                    "mean_q_max": round(float(np.max(self.q_table, axis=-1).mean()), 4),
                    **val_metrics,
                }
                history.append(record)
                print(
                    f"[FuzzyQ  ] ep={ep:6d}/{config.episodes} | eps={eps:.3f} | "
                    f"val_norm_rev={val_metrics['mean_norm_revenue']:.4f} | "
                    f"val_occ={val_metrics['booking_rate']:.3f} | "
                    f"coverage={record['visited_states_pct']:.1%}"
                )

        return history

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            q_table=self.q_table,
            visit_counts=self.visit_counts,
            action_multipliers=ACTION_MULTIPLIERS,
        )

    @classmethod
    def load(cls, path: Path) -> "FuzzyQLearningAgent":
        data = np.load(path)
        agent = cls()
        agent.q_table = data["q_table"].astype(np.float64)
        agent.visit_counts = data["visit_counts"].astype(np.float64)
        return agent
