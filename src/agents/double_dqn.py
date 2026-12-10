"""PyTorch Dueling Double DQN supporting both Risk-Neutral and Mean-Variance Risk-Averse RL.

Because a single-night booking-window episode yields at most ONE non-zero terminal
reward r_norm in {0, m_a}, the episode return G_t satisfies an exact Bellman
recursion for BOTH its first and second moments:
    Q_1(s, a) = E[G_t | s, a]   = r + (1 - done) * gamma   * Q_1(s', a*)
    Q_2(s, a) = E[G_t^2 | s, a] = r^2 + (1 - done) * gamma^2 * Q_2(s', a*)
with exact conditional variance:
    Var(G_t | s, a) = max(0, Q_2(s, a) - Q_1(s, a)^2)
and Mean-Variance utility:
    U_lambda(s, a) = Q_1(s, a) - lambda * Var(G_t | s, a).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.baselines import PricingPolicy
from src.env.demand_model import DEMAND_REGIMES, DemandRegime, ListingProfile
from src.env.pricing_env import (
    AirbnbPricingEnv,
    DISCOUNT_GAMMA,
    DQN_STATE_DIM,
    NUM_ACTIONS,
    PricingState,
    encode_dqn_state,
)


class MomentQNetwork(nn.Module):
    """Dueling MLP jointly estimating first moment Q_1 = E[G] and second moment Q_2 = E[G^2]."""

    def __init__(
        self,
        state_dim: int = DQN_STATE_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.v1_head = nn.Linear(hidden_dim, 1)
        self.a1_head = nn.Linear(hidden_dim, num_actions)
        self.v2_head = nn.Linear(hidden_dim, 1)
        self.a2_head = nn.Linear(hidden_dim, num_actions)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        v1 = self.v1_head(h)
        a1 = self.a1_head(h)
        q1 = v1 + (a1 - a1.mean(dim=-1, keepdim=True))

        v2 = self.v2_head(h)
        a2 = self.a2_head(h)
        q2 = F.softplus(v2 + (a2 - a2.mean(dim=-1, keepdim=True)))
        return q1, q2


class ReplayBuffer:
    """Fast pre-allocated NumPy ring buffer for off-policy transitions."""

    def __init__(self, capacity: int, state_dim: int) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = 1.0 if done else 0.0
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


@dataclass(frozen=True)
class DoubleDQNConfig:
    """Hyperparameters for Risk-Neutral (lambda=0) or Mean-Variance (lambda>0) Double DQN."""

    episodes: int = 32_000
    gamma: float = DISCOUNT_GAMMA
    risk_aversion_lambda: float = 0.0
    lr_start: float = 1.2e-3
    lr_end: float = 1.5e-4
    batch_size: int = 256
    buffer_capacity: int = 200_000
    warmup_steps: int = 4_000
    train_every_steps: int = 8
    tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.04
    eps_decay_fraction: float = 0.72
    hidden_dim: int = 128
    eval_every: int = 4_000
    eval_episodes: int = 1_200
    seed: int = 42


def compute_mean_variance_utility(
    q1: torch.Tensor,
    q2: torch.Tensor,
    risk_aversion_lambda: float,
) -> torch.Tensor:
    """Compute U_lambda = Q_1 - lambda * max(0, Q_2 - Q_1^2)."""
    if risk_aversion_lambda <= 0.0:
        return q1
    var = torch.clamp(q2 - q1.pow(2), min=0.0)
    return q1 - risk_aversion_lambda * var


class DoubleDQNAgent(PricingPolicy):
    """Dueling Double DQN agent supporting pure revenue or mean-variance utility."""

    def __init__(
        self,
        hidden_dim: int = 128,
        risk_aversion_lambda: float = 0.0,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.risk_aversion_lambda = float(risk_aversion_lambda)
        if name is not None:
            self.name = name
        elif self.risk_aversion_lambda > 0.0:
            self.name = f"Double DQN (Risk-Averse λ={self.risk_aversion_lambda:.2f})"
        else:
            self.name = "Double DQN (Revenue-Max)"

        self.device = torch.device("cpu")
        torch.manual_seed(seed)
        self.online_net = MomentQNetwork(DQN_STATE_DIM, NUM_ACTIONS, hidden_dim).to(self.device)
        self.target_net = MomentQNetwork(DQN_STATE_DIM, NUM_ACTIONS, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self._np_weights: Dict[str, np.ndarray] | None = None

    def sync_numpy_inference_weights(self) -> None:
        """Cache PyTorch weights as float64 NumPy arrays for faster single-state inference."""
        sd = self.online_net.state_dict()
        self._np_weights = {
            "w0": sd["backbone.0.weight"].detach().cpu().numpy().astype(np.float64),
            "b0": sd["backbone.0.bias"].detach().cpu().numpy().astype(np.float64),
            "ln0_w": sd["backbone.1.weight"].detach().cpu().numpy().astype(np.float64),
            "ln0_b": sd["backbone.1.bias"].detach().cpu().numpy().astype(np.float64),
            "w1": sd["backbone.3.weight"].detach().cpu().numpy().astype(np.float64),
            "b1": sd["backbone.3.bias"].detach().cpu().numpy().astype(np.float64),
            "ln1_w": sd["backbone.4.weight"].detach().cpu().numpy().astype(np.float64),
            "ln1_b": sd["backbone.4.bias"].detach().cpu().numpy().astype(np.float64),
            "v1_w": sd["v1_head.weight"].detach().cpu().numpy().astype(np.float64),
            "v1_b": sd["v1_head.bias"].detach().cpu().numpy().astype(np.float64),
            "a1_w": sd["a1_head.weight"].detach().cpu().numpy().astype(np.float64),
            "a1_b": sd["a1_head.bias"].detach().cpu().numpy().astype(np.float64),
            "v2_w": sd["v2_head.weight"].detach().cpu().numpy().astype(np.float64),
            "v2_b": sd["v2_head.bias"].detach().cpu().numpy().astype(np.float64),
            "a2_w": sd["a2_head.weight"].detach().cpu().numpy().astype(np.float64),
            "a2_b": sd["a2_head.bias"].detach().cpu().numpy().astype(np.float64),
        }

    def _forward_numpy(self, vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self._np_weights is not None
        w = self._np_weights
        x = vec.astype(np.float64)

        h = w["w0"] @ x + w["b0"]
        h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
        h = h * w["ln0_w"] + w["ln0_b"]
        h = np.maximum(0.0, h)

        h = w["w1"] @ h + w["b1"]
        h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
        h = h * w["ln1_w"] + w["ln1_b"]
        h = np.maximum(0.0, h)

        v1 = w["v1_w"] @ h + w["v1_b"]
        a1 = w["a1_w"] @ h + w["a1_b"]
        q1 = v1 + (a1 - a1.mean())

        v2 = w["v2_w"] @ h + w["v2_b"]
        a2 = w["a2_w"] @ h + w["a2_b"]
        raw2 = v2 + (a2 - a2.mean())
        q2 = np.where(raw2 > 20.0, raw2, np.log1p(np.exp(np.clip(raw2, -40.0, 20.0))))
        return q1, q2

    @torch.no_grad()
    def action_moments(self, state: PricingState) -> Dict[str, np.ndarray]:
        """Return predicted Q1 (E[R/p0]), std (sqrt(Var)), and U_lambda per action."""
        vec = encode_dqn_state(state)
        if self._np_weights is not None:
            q1, q2 = self._forward_numpy(vec)
        else:
            t = torch.from_numpy(vec).unsqueeze(0).to(self.device)
            q1_t, q2_t = self.online_net(t)
            q1 = q1_t.squeeze(0).cpu().numpy().astype(np.float64)
            q2 = q2_t.squeeze(0).cpu().numpy().astype(np.float64)
        var = np.maximum(0.0, q2 - q1 ** 2)
        utility = q1 - self.risk_aversion_lambda * var
        return {
            "q1_mean": q1,
            "q2_second_moment": q2,
            "variance": var,
            "std": np.sqrt(var),
            "utility": utility,
        }

    def action_values(self, state: PricingState) -> np.ndarray:
        """Return the decision score (U_lambda for risk-averse, Q_1 for risk-neutral)."""
        return self.action_moments(state)["utility"]

    def select_action(self, state: PricingState) -> int:
        return int(np.argmax(self.action_values(state)))

    def _quick_eval(
        self,
        eval_listings: List[ListingProfile],
        regime: DemandRegime,
        n_episodes: int,
        seed: int,
    ) -> Dict[str, float]:
        self.online_net.eval()
        env = AirbnbPricingEnv(eval_listings, regime=regime, seed=seed)
        norm_revs = np.empty(n_episodes, dtype=np.float64)
        booked = np.empty(n_episodes, dtype=np.float64)
        for ep in range(n_episodes):
            s = env.reset()
            done = False
            ep_norm = 0.0
            ep_booked = 0.0
            while not done:
                a = self.select_action(s)
                ns, _, done, info = env.step(a)
                ep_norm += info["normalized_reward"]
                if info["booked"]:
                    ep_booked = 1.0
                if ns is not None:
                    s = ns
            norm_revs[ep] = ep_norm
            booked[ep] = ep_booked
        self.online_net.train()
        mean_r = float(norm_revs.mean())
        std_r = float(norm_revs.std())
        return {
            "mean_norm_revenue": round(mean_r, 4),
            "std_norm_revenue": round(std_r, 4),
            "episode_sharpe": round(mean_r / max(std_r, 1e-6), 4),
            "booking_rate": round(float(booked.mean()), 4),
        }

    def train(
        self,
        train_listings: List[ListingProfile],
        val_listings: List[ListingProfile],
        config: DoubleDQNConfig = DoubleDQNConfig(),
        regime: DemandRegime = DEMAND_REGIMES["base"],
    ) -> List[Dict[str, Any]]:
        """Train Dueling Double DQN on exact first and second revenue moments."""
        self.risk_aversion_lambda = float(config.risk_aversion_lambda)
        self._np_weights = None
        torch.manual_seed(config.seed)
        rng = np.random.default_rng(config.seed + 202)
        env = AirbnbPricingEnv(train_listings, regime=regime, seed=config.seed)
        buf = ReplayBuffer(config.buffer_capacity, DQN_STATE_DIM)

        optimizer = torch.optim.AdamW(
            self.online_net.parameters(), lr=config.lr_start, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.episodes, eta_min=config.lr_end
        )

        decay_episodes = max(1, int(config.episodes * config.eps_decay_fraction))
        total_steps = 0
        has_updated = False
        recent_losses: List[float] = []
        history: List[Dict[str, Any]] = []
        zero_state = np.zeros(DQN_STATE_DIM, dtype=np.float32)
        gamma_sq = config.gamma ** 2

        self.online_net.train()
        for ep in range(1, config.episodes + 1):
            frac = min(1.0, (ep - 1) / decay_episodes)
            eps = config.eps_start + (config.eps_end - config.eps_start) * frac

            s = env.reset()
            s_vec = encode_dqn_state(s)
            done = False

            while not done:
                if rng.random() < eps:
                    a = int(rng.integers(0, NUM_ACTIONS))
                else:
                    with torch.no_grad():
                        t = torch.from_numpy(s_vec).unsqueeze(0)
                        q1_t, q2_t = self.online_net(t)
                        util = compute_mean_variance_utility(
                            q1_t, q2_t, self.risk_aversion_lambda
                        )
                        a = int(torch.argmax(util, dim=-1).item())

                ns, _, done, info = env.step(a)
                r_norm = float(info["normalized_reward"])
                ns_vec = encode_dqn_state(ns) if (not done and ns is not None) else zero_state
                buf.push(s_vec, a, r_norm, ns_vec, done)
                total_steps += 1

                if buf.size >= config.warmup_steps and total_steps % config.train_every_steps == 0:
                    sb, ab, rb, nsb, db = buf.sample(config.batch_size, rng)
                    sb_t = torch.from_numpy(sb)
                    ab_t = torch.from_numpy(ab).unsqueeze(1)
                    rb_t = torch.from_numpy(rb)
                    nsb_t = torch.from_numpy(nsb)
                    db_t = torch.from_numpy(db)

                    q1_all, q2_all = self.online_net(sb_t)
                    q1_pred = q1_all.gather(1, ab_t).squeeze(1)
                    q2_pred = q2_all.gather(1, ab_t).squeeze(1)

                    with torch.no_grad():
                        on_q1_next, on_q2_next = self.online_net(nsb_t)
                        next_util = compute_mean_variance_utility(
                            on_q1_next, on_q2_next, self.risk_aversion_lambda
                        )
                        next_actions = next_util.argmax(dim=1, keepdim=True)

                        targ_q1_next, targ_q2_next = self.target_net(nsb_t)
                        next_q1 = targ_q1_next.gather(1, next_actions).squeeze(1)
                        next_q2 = targ_q2_next.gather(1, next_actions).squeeze(1)

                        y1 = rb_t + (1.0 - db_t) * config.gamma * next_q1
                        y2 = rb_t.pow(2) + (1.0 - db_t) * gamma_sq * next_q2

                    loss = F.smooth_l1_loss(q1_pred, y1) + 0.5 * F.smooth_l1_loss(q2_pred, y2)
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
                    optimizer.step()
                    has_updated = True
                    recent_losses.append(float(loss.item()))

                    with torch.no_grad():
                        for p_targ, p_on in zip(
                            self.target_net.parameters(), self.online_net.parameters()
                        ):
                            p_targ.data.mul_(1.0 - config.tau).add_(p_on.data, alpha=config.tau)

                if not done:
                    s_vec = ns_vec

            if has_updated:
                scheduler.step()

            if ep % config.eval_every == 0 or ep == config.episodes:
                val_metrics = self._quick_eval(
                    val_listings, regime, config.eval_episodes, seed=config.seed + 999
                )
                mean_loss = float(np.mean(recent_losses[-500:])) if recent_losses else 0.0
                record = {
                    "episode": ep,
                    "total_steps": total_steps,
                    "epsilon": round(float(eps), 4),
                    "lr": round(float(scheduler.get_last_lr()[0]), 6),
                    "huber_loss": round(mean_loss, 5),
                    "risk_aversion_lambda": self.risk_aversion_lambda,
                    **val_metrics,
                }
                history.append(record)
                tag = f"DQN(λ={self.risk_aversion_lambda:.2f})"
                print(
                    f"[{tag:12s}] ep={ep:5d}/{config.episodes} | eps={eps:.3f} | "
                    f"loss={mean_loss:.5f} | rev={val_metrics['mean_norm_revenue']:.4f} | "
                    f"std={val_metrics['std_norm_revenue']:.4f} | "
                    f"ep_sharpe={val_metrics['episode_sharpe']:.4f} | "
                    f"occ={val_metrics['booking_rate']:.3f}"
                )

        self.online_net.eval()
        self.sync_numpy_inference_weights()
        return history

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.online_net.state_dict(),
                "hidden_dim": self.hidden_dim,
                "risk_aversion_lambda": self.risk_aversion_lambda,
                "name": self.name,
                "state_dim": DQN_STATE_DIM,
                "num_actions": NUM_ACTIONS,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "DoubleDQNAgent":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(
            hidden_dim=int(ckpt["hidden_dim"]),
            risk_aversion_lambda=float(ckpt.get("risk_aversion_lambda", 0.0)),
            name=ckpt.get("name"),
        )
        agent.online_net.load_state_dict(ckpt["state_dict"])
        agent.target_net.load_state_dict(ckpt["state_dict"])
        agent.online_net.eval()
        agent.target_net.eval()
        agent.sync_numpy_inference_weights()
        return agent
