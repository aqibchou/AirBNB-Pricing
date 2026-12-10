"""Common-Random-Number (CRN) backtesting engine skeleton."""

from __future__ import annotations

from typing import Any, Dict

from src.agents.baselines import PricingPolicy
from src.env.demand_model import DEMAND_REGIMES, DemandRegime, ListingProfile


def evaluate_policies_for_listing(
    policies: Dict[str, PricingPolicy],
    listing: ListingProfile,
    regime: DemandRegime = DEMAND_REGIMES["base"],
    n_years: int = 6,
    seed: int = 1000,
) -> Dict[str, Any]:
    """Evaluate pricing policies on identical CRN market paths."""
    raise NotImplementedError("CRN backtesting will be implemented in evaluation step.")
