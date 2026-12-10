"""Booking-window MDP environment (H=30 days) for Airbnb dynamic pricing.

Each episode tracks one target stay night counting down from days_to_check_in=30
to 1. If the night books on step d, the agent earns pure nightly revenue p_d and
the episode terminates. If unbooked through d=1, the perishable night expires
with 0 revenue.
"""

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
    SEASON_BASE_OCC_30,
    SEASON_OCC_DRIFT_TOTAL,
    SEASON_PRICE_PREMIUM,
    SEASON_TO_IDX,
)


HORIZON_DAYS = 30
DISCOUNT_GAMMA = 0.995
NUM_ACTIONS = len(ACTION_MULTIPLIERS)
DQN_STATE_DIM = 14
TABULAR_STATE_SHAPE = (4, 2, 5, 4, 4, 3)  # 1,920 discrete states


@dataclass
class PricingState:
    """Full observable state on a given day before check-in."""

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

    @property
    def comp_to_base_ratio(self) -> float:
        return self.competitor_price / max(self.listing.base_price, 1.0)


def discretize_state(state: PricingState) -> Tuple[int, int, int, int, int, int]:
    """Map continuous PricingState into 1,920 compact Tabular Q-Learning bins."""
    s_idx = SEASON_TO_IDX[state.season]
    wknd_idx = int(state.is_weekend)

    # 5 lead-time buckets: 22-30, 15-21, 8-14, 4-7, 1-3
    d = state.days_to_check_in
    if d >= 22:
        lead_idx = 0
    elif d >= 15:
        lead_idx = 1
    elif d >= 8:
        lead_idx = 2
    elif d >= 4:
        lead_idx = 3
    else:
        lead_idx = 4

    # 4 market occupancy buckets
    occ = state.occupancy
    if occ < 0.35:
        occ_idx = 0
    elif occ < 0.55:
        occ_idx = 1
    elif occ < 0.75:
        occ_idx = 2
    else:
        occ_idx = 3

    # 4 live competitor_price / base_price buckets
    comp_ratio = state.comp_to_base_ratio
    if comp_ratio < 0.85:
        comp_idx = 0
    elif comp_ratio < 1.00:
        comp_idx = 1
    elif comp_ratio < 1.15:
        comp_idx = 2
    else:
        comp_idx = 3

    # 3 static listing peer-positioning buckets (underpriced / fair / overpriced)
    p2p = state.listing.price_to_peer_ratio
    if p2p < 0.88:
        pos_idx = 0
    elif p2p <= 1.12:
        pos_idx = 1
    else:
        pos_idx = 2

    return (s_idx, wknd_idx, lead_idx, occ_idx, comp_idx, pos_idx)


def encode_dqn_state(state: PricingState) -> np.ndarray:
    """Encode PricingState into a 14-dimensional normalized vector for Double DQN."""
    vec = np.zeros(DQN_STATE_DIM, dtype=np.float32)
    vec[SEASON_TO_IDX[state.season]] = 1.0  # 0..3: one-hot season
    vec[4] = float(state.is_weekend)
    vec[5] = float(state.days_to_check_in) / float(HORIZON_DAYS)
    vec[6] = float(state.occupancy)
    vec[7] = float(np.clip(state.occupancy_delta * 10.0, -1.0, 1.0))
    vec[8] = float(np.clip(state.comp_to_base_ratio - 1.0, -0.8, 1.5))
    vec[9] = float(np.clip(state.listing.price_to_peer_ratio - 1.0, -0.8, 1.5))
    vec[10] = float(np.clip(state.listing.listing_appeal_score / 1.5, -1.0, 1.0))
    vec[11] = 1.0 if state.listing.room_type == "Entire home/apt" else 0.0
    vec[12] = float(np.clip(state.listing.accommodates / 8.0, 0.0, 1.5))
    season_idx_val = state.listing.seasonal_indices.get(state.season, 1.0)
    vec[13] = float(np.clip(season_idx_val / 2.0, 0.1, 1.5))
    return vec


@dataclass(frozen=True)
class EpisodePath:
    """Pre-sampled exogenous market trajectory for one stay night (for fair CRN backtests)."""

    season: str
    month: int
    day_of_year: int
    is_weekend: int
    event_shock: float
    occupancies: np.ndarray          # shape (HORIZON_DAYS,), index 0 -> d=30 .. index 29 -> d=1
    competitor_prices: np.ndarray    # shape (HORIZON_DAYS,)
    booking_uniforms: np.ndarray     # shape (HORIZON_DAYS,) in [0, 1)


def sample_market_path(
    listing: ListingProfile,
    season: str,
    is_weekend: int,
    regime: DemandRegime,
    rng: np.random.Generator,
    month: int = 1,
    day_of_year: int = 1,
    horizon: int = HORIZON_DAYS,
) -> EpisodePath:
    """Generate exogenous market occupancy & competitor price trajectory for d=H..1."""
    has_event = rng.random() < regime.event_shock_prob
    event_shock = float(rng.uniform(0.10, 0.24)) if has_event else 0.0

    neigh_adj = 0.35 * (listing.market_tightness_prior - 0.38)
    wknd_adj = 0.07 if is_weekend else -0.02
    occ_init = (
        SEASON_BASE_OCC_30[season]
        + neigh_adj
        + wknd_adj
        + event_shock
        + float(rng.normal(0.0, 0.06))
    )
    if regime.demand_logit_shift < 0:
        occ_init += 0.15 * regime.demand_logit_shift
    occ_init = float(np.clip(occ_init, 0.06, 0.92))

    total_drift = (
        SEASON_OCC_DRIFT_TOTAL[season]
        * (1.08 if is_weekend else 0.96)
        * regime.occ_drift_scale
    )
    days_arr = np.arange(horizon, 0, -1, dtype=np.float64)
    step_weights = 0.7 + 0.6 * (1.0 - (days_arr - 1.0) / max(horizon - 1, 1))
    step_weights /= step_weights.sum()

    occupancies = np.empty(horizon, dtype=np.float64)
    occ_noises = rng.normal(0.0, 0.014, size=horizon)
    occ = occ_init
    for idx in range(horizon):
        occupancies[idx] = occ
        headroom = max(0.02, 0.97 - occ)
        scale = min(1.0, headroom / 0.35)
        occ = float(np.clip(occ + total_drift * step_weights[idx] * scale + occ_noises[idx], 0.05, 0.98))

    comp_anchor = (
        listing.competitor_base_price
        * SEASON_PRICE_PREMIUM[season]
        * (1.11 if is_weekend else 0.96)
        * (1.0 + 0.65 * event_shock + regime.comp_bias)
    )
    comp_mult = float(
        np.clip(
            1.0 + rng.normal(0.0, 0.06 * regime.comp_volatility_scale),
            0.72,
            1.40,
        )
    )
    competitor_prices = np.empty(horizon, dtype=np.float64)
    comp_shocks = rng.normal(0.0, 0.016 * regime.comp_volatility_scale, size=horizon)
    for idx in range(horizon):
        d = horizon - idx
        curr_occ = occupancies[idx]
        competitor_prices[idx] = max(25.0, comp_anchor * comp_mult)
        scarcity_push = 0.012 * (curr_occ - 0.58)
        last_min_cut = -0.014 if (d <= 6 and curr_occ < 0.50) else 0.0
        mean_revert = -0.08 * (comp_mult - 1.0)
        comp_mult = float(
            np.clip(
                comp_mult + scarcity_push + last_min_cut + mean_revert + comp_shocks[idx],
                0.65,
                1.55,
            )
        )

    booking_uniforms = rng.random(horizon)
    return EpisodePath(
        season=season,
        month=month,
        day_of_year=day_of_year,
        is_weekend=is_weekend,
        event_shock=event_shock,
        occupancies=occupancies,
        competitor_prices=competitor_prices,
        booking_uniforms=booking_uniforms,
    )


def build_annual_calendar_specs() -> List[Tuple[int, int, str, int]]:
    """Return 365 (day_of_year, month, season, is_weekend) tuples for a full Toronto year."""
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    month_to_season = {
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "fall", 10: "fall", 11: "fall",
    }
    specs: List[Tuple[int, int, str, int]] = []
    doy = 0
    for month, n_days in enumerate(month_days, start=1):
        season = month_to_season[month]
        for _ in range(n_days):
            doy += 1
            dow = (doy + 2) % 7
            is_weekend = 1 if dow in (4, 5) else 0
            specs.append((doy, month, season, is_weekend))
    return specs


ANNUAL_CALENDAR_SPECS = build_annual_calendar_specs()


class AirbnbPricingEnv:
    """Single-night booking-window MDP (H=30 -> 1) supporting multi-listing training."""

    def __init__(
        self,
        listings: List[ListingProfile],
        regime: DemandRegime = DEMAND_REGIMES["base"],
        horizon: int = HORIZON_DAYS,
        seed: int = 42,
    ) -> None:
        if not listings:
            raise ValueError("AirbnbPricingEnv requires at least one ListingProfile.")
        self.listings = listings
        self.regime = regime
        self.demand_model = CalibratedDemandModel(regime=regime)
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)

        self._listing: ListingProfile = listings[0]
        self._path: Optional[EpisodePath] = None
        self._step_idx: int = 0
        self._done: bool = True

    def reset(
        self,
        listing: Optional[ListingProfile] = None,
        season: Optional[str] = None,
        is_weekend: Optional[int] = None,
        path: Optional[EpisodePath] = None,
    ) -> PricingState:
        """Start a new 30-day booking-window episode."""
        if listing is None:
            idx = int(self.rng.integers(0, len(self.listings)))
            self._listing = self.listings[idx]
        else:
            self._listing = listing

        if path is not None:
            self._path = path
        else:
            if season is None or is_weekend is None:
                doy, month, cal_season, cal_wknd = ANNUAL_CALENDAR_SPECS[
                    int(self.rng.integers(0, len(ANNUAL_CALENDAR_SPECS)))
                ]
                season = season if season is not None else cal_season
                is_weekend = is_weekend if is_weekend is not None else cal_wknd
            else:
                month = {"winter": 1, "spring": 4, "summer": 7, "fall": 10}[season]
                doy = month * 28
            self._path = sample_market_path(
                listing=self._listing,
                season=season,
                is_weekend=int(is_weekend),
                regime=self.regime,
                rng=self.rng,
                month=month,
                day_of_year=doy,
                horizon=self.horizon,
            )

        self._step_idx = 0
        self._done = False
        return self._current_state()

    def _current_state(self) -> PricingState:
        assert self._path is not None
        idx = min(self._step_idx, self.horizon - 1)
        occ = float(self._path.occupancies[idx])
        prev_occ = float(self._path.occupancies[idx - 1]) if idx > 0 else occ
        return PricingState(
            season=self._path.season,
            is_weekend=self._path.is_weekend,
            days_to_check_in=self.horizon - idx,
            occupancy=occ,
            occupancy_delta=occ - prev_occ,
            competitor_price=float(self._path.competitor_prices[idx]),
            listing=self._listing,
            month=self._path.month,
            day_of_year=self._path.day_of_year,
            event_shock=self._path.event_shock,
        )

    def step(self, action: int) -> Tuple[Optional[PricingState], float, bool, Dict[str, Any]]:
        """Apply discrete multiplier action, sample booking, and return pure revenue reward."""
        if self._done or self._path is None:
            raise RuntimeError("Environment must be reset before stepping.")

        state = self._current_state()
        multiplier = float(ACTION_MULTIPLIERS[action])
        price = self._listing.base_price * multiplier
        p_book = self.demand_model.booking_probability(
            listing=self._listing,
            season=state.season,
            is_weekend=state.is_weekend,
            days_to_check_in=state.days_to_check_in,
            occupancy=state.occupancy,
            competitor_price=state.competitor_price,
            price=price,
        )

        booked = bool(self._path.booking_uniforms[self._step_idx] < p_book)
        reward = float(price) if booked else 0.0

        info = {
            "days_to_check_in": state.days_to_check_in,
            "action": int(action),
            "multiplier": multiplier,
            "price": round(price, 2),
            "competitor_price": round(state.competitor_price, 2),
            "occupancy": round(state.occupancy, 4),
            "booking_prob": round(p_book, 4),
            "booked": booked,
            "revenue": round(reward, 2),
            "normalized_reward": reward / max(self._listing.base_price, 1.0),
        }

        if booked:
            self._done = True
            return None, reward, True, info

        self._step_idx += 1
        if self._step_idx >= self.horizon:
            self._done = True
            return None, 0.0, True, info

        return self._current_state(), 0.0, False, info
