"""30-day booking-window MDP environment for Airbnb dynamic pricing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.env.demand_model import (
    ACTION_MULTIPLIERS,
    CalibratedDemandModel,
    DEMAND_REGIMES,
    DemandRegime,
    ListingProfile,
)


HORIZON_DAYS = 30
DISCOUNT_GAMMA = 0.995
NUM_ACTIONS = len(ACTION_MULTIPLIERS)
DQN_STATE_DIM = 14
TABULAR_STATE_SHAPE = (4, 2, 5, 4, 4, 3)


@dataclass
class PricingState:
    """Observable pricing state on a given day before check-in."""

    season: str
    is_weekend: int
    days_to_check_in: int
    occupancy: float
    occupancy_delta: float
    competitor_price: float
    listing: ListingProfile
    month: int = 1
    day_of_year: int = 1
    event_shock: float = 0.0


def discretize_state(state: PricingState) -> Tuple[int, int, int, int, int, int]:
    """Map PricingState into discrete Tabular Q-Learning indices."""
    raise NotImplementedError("State discretization will be implemented with the MDP environment.")


def encode_dqn_state(state: PricingState) -> np.ndarray:
    """Encode PricingState into a continuous feature vector for Double DQN."""
    raise NotImplementedError("State encoding will be implemented with the MDP environment.")


class AirbnbPricingEnv:
    """Finite-horizon H=30 booking-window environment for a single stay night."""

    def __init__(
        self,
        listings: List[ListingProfile],
        regime: DemandRegime = DEMAND_REGIMES["base"],
        seed: int = 42,
    ) -> None:
        self.listings = listings
        self.regime = regime
        self.demand_model = CalibratedDemandModel(regime=regime)
        self.rng = np.random.default_rng(seed)
        self.current_state: Optional[PricingState] = None

    def reset(self, listing: Optional[ListingProfile] = None) -> PricingState:
        """Start a new 30-day booking episode."""
        raise NotImplementedError("Environment reset will be implemented with the demand model.")

    def step(self, action_idx: int) -> Tuple[Optional[PricingState], float, bool, Dict[str, Any]]:
        """Apply price multiplier action_idx and advance one day toward check-in."""
        raise NotImplementedError("Environment step will be implemented with the demand model.")
