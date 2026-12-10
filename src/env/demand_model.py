"""Calibrated logit booking demand model and stress-test market regimes.

Models daily booking probability P(book | state, price) for Toronto Airbnb
listings using empirical priors extracted from Inside Airbnb (24-month review
seasonality, 0-90d calendar fill curve, peer competitor benchmarks, and listing
appeal scores), plus perturbed stress-test regimes to prevent circular evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict

import numpy as np
import pandas as pd


SEASONS = ("winter", "spring", "summer", "fall")
SEASON_TO_IDX = {s: i for i, s in enumerate(SEASONS)}

# Empirical Toronto seasonal multipliers on willingness-to-pay
SEASON_PRICE_PREMIUM = {
    "winter": 0.86,
    "spring": 0.98,
    "summer": 1.18,
    "fall": 1.00,
}

# Initial occupancy anchor at d=30 by season (calibrated to Toronto calendar + review curve)
SEASON_BASE_OCC_30 = {
    "winter": 0.24,
    "spring": 0.36,
    "summer": 0.52,
    "fall": 0.38,
}

# Target occupancy drift over 30 -> 1 days by season
SEASON_OCC_DRIFT_TOTAL = {
    "winter": 0.22,
    "spring": 0.34,
    "summer": 0.40,
    "fall": 0.35,
}

PRICE_TIER_ELASTICITY_OFFSET = {
    "budget": 0.35,
    "midrange": 0.0,
    "premium": -0.30,
}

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
    rental_district: str
    room_type: str
    accommodates: int
    bedrooms: float
    bathrooms: float
    price_tier: str
    base_price: float
    competitor_base_price: float
    price_to_peer_ratio: float
    market_tightness_prior: float
    listing_appeal_score: float
    district_benchmark_rent: float
    hedonic_property_factor: float
    estimated_monthly_rent: float
    monthly_base_ops_cost: float
    monthly_base_utilities_cost: float
    monthly_ops_cost: float
    monthly_fixed_cost: float
    spatial_rent_index: float
    seasonal_indices: Dict[str, float]
    seasonal_utilities_multiplier: Dict[int, float]
    seasonal_lease_asking_index: Dict[int, float]
    has_parking: int = 0
    has_in_unit_laundry: int = 0
    has_gym_or_pool: int = 0
    is_basement_suite: int = 0

    @classmethod
    def from_row(
        cls,
        row: pd.Series,
        market_priors: Dict,
    ) -> "ListingProfile":
        """Build a ListingProfile from a row of listings_clean.parquet."""
        neigh = str(row["neighbourhood_cleansed"])
        rev_priors = market_priors["review_seasonality"]
        neigh_map = rev_priors.get("neighbourhood_seasonal_index", {})
        seasonal_indices = dict(
            neigh_map.get(neigh, rev_priors["seasonal_demand_index"])
        )
        rent_info = market_priors.get("rent_interpolation", {})
        util_curve = {
            int(k): float(v)
            for k, v in rent_info.get("seasonal_utilities_multiplier", {}).items()
        }
        lease_curve = {
            int(k): float(v)
            for k, v in rent_info.get("seasonal_lease_asking_index", {}).items()
        }
        return cls(
            listing_id=int(row["listing_id"]),
            name=str(row["name"]),
            neighbourhood=neigh,
            rental_district=str(row.get("rental_district", "C01_WATERFRONT_DOWNTOWN")),
            room_type=str(row["room_type"]),
            accommodates=int(row["accommodates"]),
            bedrooms=float(row["bedrooms"]),
            bathrooms=float(row.get("bathrooms", 1.0)),
            price_tier=str(row["price_tier"]),
            base_price=float(row["base_price"]),
            competitor_base_price=float(row["competitor_base_price"]),
            price_to_peer_ratio=float(row["price_to_peer_ratio"]),
            market_tightness_prior=float(row["market_tightness_prior"]),
            listing_appeal_score=float(row["listing_appeal_score"]),
            district_benchmark_rent=float(
                row.get("district_benchmark_rent", row.get("estimated_monthly_rent", 2400.0))
            ),
            hedonic_property_factor=float(row.get("hedonic_property_factor", 1.0)),
            estimated_monthly_rent=float(row.get("estimated_monthly_rent", 2400.0)),
            monthly_base_ops_cost=float(
                row.get("monthly_base_ops_cost", row.get("monthly_ops_cost", 300.0) * 0.6)
            ),
            monthly_base_utilities_cost=float(
                row.get("monthly_base_utilities_cost", row.get("monthly_ops_cost", 300.0) * 0.4)
            ),
            monthly_ops_cost=float(row.get("monthly_ops_cost", 300.0)),
            monthly_fixed_cost=float(row.get("monthly_fixed_cost", 2700.0)),
            spatial_rent_index=float(row.get("spatial_rent_index", 1.0)),
            seasonal_indices=seasonal_indices,
            seasonal_utilities_multiplier=util_curve,
            seasonal_lease_asking_index=lease_curve,
            has_parking=int(row.get("has_parking", 0)),
            has_in_unit_laundry=int(row.get("has_in_unit_laundry", 0)),
            has_gym_or_pool=int(row.get("has_gym_or_pool", 0)),
            is_basement_suite=int(row.get("is_basement_suite", 0)),
        )


@dataclass(frozen=True)
class ArbitrageCostConfig:
    """Transparent Toronto short-term rental arbitrage cost breakdown.

    Monthly Net Profit =
      Gross Revenue
      - Airbnb Fee (airbnb_fee_rate * Gross Revenue)
      - Cleaning & Turnover Fees (booked_nights / avg_stay_nights * cleaning_fee_per_stay)
      - Dynamic Long-Term Lease Rent (TRREB/CMHC + Hedonic GBDT)
      - Optional Monthly Utilities & Operations (hydro/heating/AC/Wi-Fi/insurance)
    """

    airbnb_fee_rate: float = 0.15
    cleaning_fee_per_stay: float = 85.0
    avg_stay_nights: float = 2.5
    include_utilities_ops: bool = True
    risk_free_annual_rate: float = 0.04
    working_capital_months: float = 2.0

    @property
    def cleaning_cost_per_booked_night(self) -> float:
        return self.cleaning_fee_per_stay / max(self.avg_stay_nights, 1.0)


@dataclass(frozen=True)
class DemandRegime:
    """Parameters defining base or perturbed market stress-test regimes."""

    name: str
    label: str
    description: str
    elasticity_scale: float = 1.0
    demand_logit_shift: float = 0.0
    occ_drift_scale: float = 1.0
    comp_volatility_scale: float = 1.0
    event_shock_prob: float = 0.14
    comp_bias: float = 0.0


DEMAND_REGIMES: Dict[str, DemandRegime] = {
    "base": DemandRegime(
        name="base",
        label="Base Toronto Market",
        description="Calibrated to 2026 Toronto Inside Airbnb seasonality, calendar fill curve, and peer comps.",
        elasticity_scale=1.0,
        demand_logit_shift=0.0,
        occ_drift_scale=1.0,
        comp_volatility_scale=1.0,
        event_shock_prob=0.14,
        comp_bias=0.0,
    ),
    "price_sensitive": DemandRegime(
        name="price_sensitive",
        label="High Price Sensitivity (1.4x Elasticity)",
        description="Guests react 40% more strongly to price markups; tests whether policies avoid overpricing.",
        elasticity_scale=1.40,
        demand_logit_shift=-0.05,
        occ_drift_scale=0.95,
        comp_volatility_scale=1.0,
        event_shock_prob=0.12,
        comp_bias=-0.03,
    ),
    "demand_slump": DemandRegime(
        name="demand_slump",
        label="Demand Slump / Soft Market",
        description="Lower travel volume and slower occupancy fill; tests downside protection and discounting speed.",
        elasticity_scale=1.15,
        demand_logit_shift=-0.45,
        occ_drift_scale=0.75,
        comp_volatility_scale=1.1,
        event_shock_prob=0.06,
        comp_bias=-0.06,
    ),
    "volatile_market": DemandRegime(
        name="volatile_market",
        label="Volatile Competitors & Event Surges",
        description="2.2x competitor price swings and more frequent local demand shocks; tests competitor-aware adaptation.",
        elasticity_scale=1.05,
        demand_logit_shift=0.05,
        occ_drift_scale=1.05,
        comp_volatility_scale=2.20,
        event_shock_prob=0.26,
        comp_bias=0.0,
    ),
}


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable logistic sigmoid."""
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class CalibratedDemandModel:
    """Logit daily booking demand model calibrated to Toronto Inside Airbnb priors."""

    def __init__(self, regime: DemandRegime = DEMAND_REGIMES["base"]) -> None:
        self.regime = regime

    def fair_reference_price(
        self,
        listing: ListingProfile,
        season: str,
        is_weekend: int,
    ) -> float:
        """Market-implied intrinsic fair nightly value (independent of host mispricing)."""
        intrinsic_base = 0.65 * listing.competitor_base_price + 0.35 * listing.base_price
        appeal_mult = 1.0 + 0.08 * listing.listing_appeal_score
        season_mult = SEASON_PRICE_PREMIUM[season]
        wknd_mult = 1.12 if is_weekend else 0.96
        return max(25.0, intrinsic_base * appeal_mult * season_mult * wknd_mult)

    def effective_elasticity(
        self,
        listing: ListingProfile,
        season: str,
        is_weekend: int,
        days_to_check_in: int,
        occupancy: float,
    ) -> float:
        """Compute state-dependent price sensitivity beta(s)."""
        season_idx = listing.seasonal_indices.get(season, 1.0)
        tier_offset = PRICE_TIER_ELASTICITY_OFFSET.get(listing.price_tier, 0.0)

        if days_to_check_in >= 15:
            lead_offset = 0.30
        elif days_to_check_in >= 5:
            lead_offset = 0.0
        else:
            if occupancy >= 0.70:
                lead_offset = -0.60
            elif occupancy <= 0.45:
                lead_offset = 0.55
            else:
                lead_offset = 0.0

        beta_raw = (
            3.70
            - 0.85 * math.log(max(season_idx, 0.25))
            - 0.45 * float(is_weekend)
            - 1.35 * (occupancy - 0.50)
            + tier_offset
            + lead_offset
        )
        beta = beta_raw * self.regime.elasticity_scale
        return float(np.clip(beta, 1.4, 7.0))

    def lead_time_arrival_effect(self, days_to_check_in: int) -> float:
        """Relative daily booking search intensity across the 30-day window."""
        return float(0.45 * math.exp(-0.5 * ((days_to_check_in - 10.0) / 8.5) ** 2) - 0.18)

    def booking_probability(
        self,
        listing: ListingProfile,
        season: str,
        is_weekend: int,
        days_to_check_in: int,
        occupancy: float,
        competitor_price: float,
        price: float,
    ) -> float:
        """Return daily booking probability P(book | state, price) in (0, 1)."""
        season_idx = max(listing.seasonal_indices.get(season, 1.0), 0.25)
        p_fair = self.fair_reference_price(listing, season, is_weekend)
        beta = self.effective_elasticity(
            listing, season, is_weekend, days_to_check_in, occupancy
        )

        gap_fair = (price - p_fair) / max(p_fair, 1.0)
        gap_comp = (price - competitor_price) / max(competitor_price, 1.0)
        effective_gap = 0.55 * gap_fair + 0.45 * gap_comp
        overprice_extra = 0.85 * max(0.0, effective_gap - 0.15) ** 2

        base_logit = (
            -3.98
            + 0.85 * math.log(season_idx)
            + 0.30 * float(is_weekend)
            + 1.15 * (occupancy - 0.50)
            + self.lead_time_arrival_effect(days_to_check_in)
            + 0.16 * listing.listing_appeal_score
            + self.regime.demand_logit_shift
        )

        logit = base_logit - beta * effective_gap - beta * overprice_extra
        return float(np.clip(sigmoid(logit), 0.0005, 0.92))
