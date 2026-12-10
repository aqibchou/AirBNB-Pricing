"""Calibrated booking demand model and market regime definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


SEASONS = ("winter", "spring", "summer", "fall")
SEASON_TO_IDX = {s: i for i, s in enumerate(SEASONS)}

# 7 discrete relative price multipliers around each listing's base price
ACTION_MULTIPLIERS = np.array(
    [0.70, 0.80, 0.90, 1.00, 1.15, 1.30, 1.50], dtype=np.float64
)


@dataclass(frozen=True)
class ListingProfile:
    """Static and empirical attributes of a single Toronto Airbnb listing."""

    listing_id: int
    name: str
    neighbourhood: str
    room_type: str
    accommodates: int
    bedrooms: float
    price_tier: str
    base_price: float
    competitor_base_price: float
    price_to_peer_ratio: float
    market_tightness_prior: float
    listing_appeal_score: float
    seasonal_indices: Dict[str, float]

    @classmethod
    def from_row(cls, row: pd.Series, market_priors: Dict) -> "ListingProfile":
        """Build a ListingProfile from a processed listing row."""
        raise NotImplementedError("ListingProfile loading will be implemented with the demand model.")


@dataclass(frozen=True)
class DemandRegime:
    """Parameterization of a simulated market demand regime."""

    name: str
    label: str
    elasticity_scale: float = 1.0
    demand_intercept_shift: float = 0.0
    occ_drift_scale: float = 1.0
    comp_volatility_scale: float = 1.0
    event_prob: float = 0.14


DEMAND_REGIMES: Dict[str, DemandRegime] = {
    "base": DemandRegime(name="base", label="Base Toronto Market"),
}


class CalibratedDemandModel:
    """Logit booking probability simulator conditioned on state and quoted price."""

    def __init__(self, regime: DemandRegime = DEMAND_REGIMES["base"]) -> None:
        self.regime = regime

    def booking_probability(self, state: object, quoted_price: float) -> float:
        """Compute daily P(book | state, quoted_price)."""
        raise NotImplementedError("Demand model will be implemented in the demand simulator step.")
