"""Tabular Q-Learning pricing agent skeleton."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.agents.baselines import PricingPolicy
from src.env.demand_model import DEMAND_REGIMES, DemandRegime, ListingProfile
from src.env.pricing_env import DISCOUNT_GAMMA, NUM_ACTIONS, PricingState, TABULAR_STATE_SHAPE


@dataclass(frozen=True)
class TabularQConfig:
    """Hyperparameters for Tabular Q-Learning."""

    episodes: int = 160_000
    gamma: float = DISCOUNT_GAMMA
    eps_start: float = 1.0
    eps_end: float = 0.04
    seed: int = 42


class TabularQLearningAgent(PricingPolicy):
    """Discretized Tabular Q-Learning agent."""

    def __init__(self, q_init: float = 0.55) -> None:
        self.name = "Tabular Q-Learning"
        self.q_table = np.full((*TABULAR_STATE_SHAPE, NUM_ACTIONS), q_init, dtype=np.float64)

    def select_action(self, state: PricingState) -> int:
        raise NotImplementedError("Tabular Q-Learning action selection will be implemented in training step.")

    def train(
        self,
        train_listings: List[ListingProfile],
        val_listings: List[ListingProfile],
        config: TabularQConfig = TabularQConfig(),
        regime: DemandRegime = DEMAND_REGIMES["base"],
    ) -> List[Dict[str, Any]]:
        """Train tabular Q-values via off-policy TD updates."""
        raise NotImplementedError("Tabular Q-Learning training will be implemented in training step.")

    def save(self, path: Path) -> None:
        raise NotImplementedError("Model persistence will be implemented in training step.")

    @classmethod
    def load(cls, path: Path) -> "TabularQLearningAgent":
        raise NotImplementedError("Model loading will be implemented in training step.")
