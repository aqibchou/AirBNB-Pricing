"""Baseline pricing policies and DP upper-bound interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from src.env.demand_model import ACTION_MULTIPLIERS, DEMAND_REGIMES, DemandRegime
from src.env.pricing_env import DISCOUNT_GAMMA, PricingState


class PricingPolicy(ABC):
    """Common interface for all baseline, RL, and oracle pricing policies."""

    name: str

    @abstractmethod
    def select_action(self, state: PricingState) -> int:
        """Return discrete action index in 0..len(ACTION_MULTIPLIERS)-1."""

    def action_values(self, state: PricingState) -> Optional[np.ndarray]:
        """Return normalized expected Q-values per action when available."""
        return None


class StaticBaselinePolicy(PricingPolicy):
    """Always charges the listing's fixed base price (1.00x multiplier)."""

    def __init__(self) -> None:
        self.name = "Static Baseline (1.00x)"
        self._action_idx = int(np.argmin(np.abs(ACTION_MULTIPLIERS - 1.00)))

    def select_action(self, state: PricingState) -> int:
        return self._action_idx


class SeasonalHeuristicPolicy(PricingPolicy):
    """Rule-based seasonal + weekend + last-minute pricing heuristic."""

    def __init__(self) -> None:
        self.name = "Seasonal + Weekend Heuristic"

    def select_action(self, state: PricingState) -> int:
        raise NotImplementedError("Seasonal heuristic will be implemented with policy training.")


class ClairvoyantDPOracle(PricingPolicy):
    """Exact backward-induction DP upper bound under known regime dynamics."""

    def __init__(
        self,
        regime: DemandRegime = DEMAND_REGIMES["base"],
        gamma: float = DISCOUNT_GAMMA,
    ) -> None:
        self.name = "Clairvoyant DP Oracle"
        self.regime = regime
        self.gamma = gamma

    def select_action(self, state: PricingState) -> int:
        raise NotImplementedError("DP Oracle solver will be implemented with policy training.")
