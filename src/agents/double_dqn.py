"""Double DQN dynamic pricing agent skeleton."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from src.agents.baselines import PricingPolicy
from src.env.demand_model import DEMAND_REGIMES, DemandRegime, ListingProfile
from src.env.pricing_env import DISCOUNT_GAMMA, PricingState


@dataclass(frozen=True)
class DoubleDQNConfig:
    """Hyperparameters for Double DQN."""

    episodes: int = 32_000
    gamma: float = DISCOUNT_GAMMA
    risk_aversion_lambda: float = 0.0
    hidden_dim: int = 128
    seed: int = 42


class DoubleDQNAgent(PricingPolicy):
    """Deep Q-Network pricing agent over continuous state representations."""

    def __init__(
        self,
        hidden_dim: int = 128,
        risk_aversion_lambda: float = 0.0,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.risk_aversion_lambda = risk_aversion_lambda
        self.seed = seed
        self.name = name or "Double DQN (Revenue-Max)"

    def select_action(self, state: PricingState) -> int:
        raise NotImplementedError("Double DQN inference will be implemented in training step.")

    def train(
        self,
        train_listings: List[ListingProfile],
        val_listings: List[ListingProfile],
        config: DoubleDQNConfig = DoubleDQNConfig(),
        regime: DemandRegime = DEMAND_REGIMES["base"],
    ) -> List[Dict[str, Any]]:
        """Train Double DQN on normalized nightly revenue."""
        raise NotImplementedError("Double DQN training will be implemented in training step.")

    def save(self, path: Path) -> None:
        raise NotImplementedError("Model persistence will be implemented in training step.")

    @classmethod
    def load(cls, path: Path) -> "DoubleDQNAgent":
        raise NotImplementedError("Model loading will be implemented in training step.")
