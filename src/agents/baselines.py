"""Baseline pricing policies and exact backward-induction DP Clairvoyant Oracle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np

from src.env.demand_model import (
    ACTION_MULTIPLIERS,
    CalibratedDemandModel,
    DEMAND_REGIMES,
    DemandRegime,
    ListingProfile,
    SEASON_OCC_DRIFT_TOTAL,
    SEASON_PRICE_PREMIUM,
)
from src.env.pricing_env import DISCOUNT_GAMMA, HORIZON_DAYS, NUM_ACTIONS, PricingState


class PricingPolicy(ABC):
    """Common interface for all baseline, RL, and oracle pricing policies."""

    name: str

    @abstractmethod
    def select_action(self, state: PricingState) -> int:
        """Return discrete action index in 0..NUM_ACTIONS-1."""

    def action_values(self, state: PricingState) -> Optional[np.ndarray]:
        """Return normalized expected Q-values per action (if available)."""
        return None


class StaticBaselinePolicy(PricingPolicy):
    """Always charges the listing's static base price (1.00x multiplier)."""

    def __init__(self) -> None:
        self.name = "Static Baseline (1.00x)"
        self._action_idx = int(np.argmin(np.abs(ACTION_MULTIPLIERS - 1.00)))

    def select_action(self, state: PricingState) -> int:
        return self._action_idx


class SeasonalHeuristicPolicy(PricingPolicy):
    """Rule-based host pricing heuristic using season, weekend, and last-minute discount.

    Rules:
      - Seasonal base: winter=0.80x, spring=0.95x, summer=1.20x, fall=0.95x
      - Weekend boost (Fri/Sat): x 1.10
      - Last-minute clearance (days_to_check_in <= 5): x 0.85
    Snapped to the nearest multiplier on the 7-action pricing grid.
    """

    SEASON_MULT = {
        "winter": 0.80,
        "spring": 0.95,
        "summer": 1.20,
        "fall": 0.95,
    }

    def __init__(self) -> None:
        self.name = "Seasonal + Weekend Heuristic"

    def target_multiplier(self, state: PricingState) -> float:
        mult = self.SEASON_MULT[state.season]
        if state.is_weekend:
            mult *= 1.10
        if state.days_to_check_in <= 5:
            mult *= 0.85
        return mult

    def select_action(self, state: PricingState) -> int:
        target = self.target_multiplier(state)
        return int(np.argmin(np.abs(ACTION_MULTIPLIERS - target)))


class ClairvoyantDPOracle(PricingPolicy):
    """Exact backward-induction Dynamic Programming upper bound under known regime dynamics.

    Solves the finite-horizon Bellman equation backward from d=1 to d=30 over a
    2D grid of (occupancy, competitor_price_multiplier) for any specific
    (listing, season, is_weekend, regime) using bilinear interpolation for
    next-state expected continuation values.
    """

    def __init__(
        self,
        regime: DemandRegime = DEMAND_REGIMES["base"],
        gamma: float = DISCOUNT_GAMMA,
        n_occ_grid: int = 23,
        n_comp_grid: int = 19,
    ) -> None:
        self.name = "Clairvoyant DP Oracle"
        self.regime = regime
        self.gamma = gamma
        self.demand_model = CalibratedDemandModel(regime=regime)
        self.occ_grid = np.linspace(0.06, 0.97, n_occ_grid, dtype=np.float64)
        self.comp_mult_grid = np.linspace(0.65, 1.55, n_comp_grid, dtype=np.float64)
        self._cache: Dict[Tuple[int, str, int, float], np.ndarray] = {}

    def _comp_anchor(
        self,
        listing: ListingProfile,
        season: str,
        is_weekend: int,
        event_shock: float,
    ) -> float:
        return max(
            25.0,
            listing.competitor_base_price
            * SEASON_PRICE_PREMIUM[season]
            * (1.11 if is_weekend else 0.96)
            * (1.0 + 0.65 * event_shock + self.regime.comp_bias),
        )

    def _bilinear_interp(
        self,
        value_grid: np.ndarray,
        occ_next: np.ndarray,
        cm_next: np.ndarray,
    ) -> np.ndarray:
        """Vectorized bilinear interpolation on (occ_grid, comp_mult_grid)."""
        n_o, n_c = value_grid.shape
        o_min, o_max = self.occ_grid[0], self.occ_grid[-1]
        c_min, c_max = self.comp_mult_grid[0], self.comp_mult_grid[-1]

        o_pos = np.clip((occ_next - o_min) / (o_max - o_min), 0.0, 1.0) * (n_o - 1)
        c_pos = np.clip((cm_next - c_min) / (c_max - c_min), 0.0, 1.0) * (n_c - 1)

        o0 = np.floor(o_pos).astype(np.int64)
        c0 = np.floor(c_pos).astype(np.int64)
        o1 = np.minimum(o0 + 1, n_o - 1)
        c1 = np.minimum(c0 + 1, n_c - 1)

        wo = o_pos - o0
        wc = c_pos - c0

        v00 = value_grid[o0, c0]
        v01 = value_grid[o0, c1]
        v10 = value_grid[o1, c0]
        v11 = value_grid[o1, c1]
        return (
            (1.0 - wo) * (1.0 - wc) * v00
            + (1.0 - wo) * wc * v01
            + wo * (1.0 - wc) * v10
            + wo * wc * v11
        )

    def _solve_q_table(
        self,
        listing: ListingProfile,
        season: str,
        is_weekend: int,
        event_shock_bucket: float,
    ) -> np.ndarray:
        """Compute Q*(d, o_idx, c_idx, a) for d=1..HORIZON_DAYS via backward induction."""
        key = (listing.listing_id, season, int(is_weekend), event_shock_bucket)
        if key in self._cache:
            return self._cache[key]

        n_o = len(self.occ_grid)
        n_c = len(self.comp_mult_grid)
        q_table = np.zeros((HORIZON_DAYS + 1, n_o, n_c, NUM_ACTIONS), dtype=np.float64)
        v_next = np.zeros((n_o, n_c), dtype=np.float64)

        comp_anchor = self._comp_anchor(listing, season, is_weekend, event_shock_bucket)
        total_drift = (
            SEASON_OCC_DRIFT_TOTAL[season]
            * (1.08 if is_weekend else 0.96)
            * self.regime.occ_drift_scale
        )
        days_arr = np.arange(HORIZON_DAYS, 0, -1, dtype=np.float64)
        step_weights = 0.7 + 0.6 * (1.0 - (days_arr - 1.0) / max(HORIZON_DAYS - 1, 1))
        step_weights /= step_weights.sum()

        occ_mesh, cm_mesh = np.meshgrid(self.occ_grid, self.comp_mult_grid, indexing="ij")
        comp_prices_mesh = np.maximum(25.0, comp_anchor * cm_mesh)

        p_fair = self.demand_model.fair_reference_price(listing, season, is_weekend)
        season_idx = max(listing.seasonal_indices.get(season, 1.0), 0.25)
        prices_a = listing.base_price * ACTION_MULTIPLIERS
        gap_fair_a = (prices_a - p_fair) / max(p_fair, 1.0)

        # 3-point Gauss-Hermite quadrature nodes/weights for next-step stochastic transitions
        gh_nodes = np.array([-1.22474487, 0.0, 1.22474487], dtype=np.float64)
        gh_weights = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], dtype=np.float64)
        sigma_o = 0.014
        sigma_c = 0.016 * self.regime.comp_volatility_scale

        for d in range(1, HORIZON_DAYS + 1):
            step_idx = HORIZON_DAYS - d
            headroom = np.maximum(0.02, 0.97 - occ_mesh)
            drift_o = total_drift * step_weights[step_idx] * np.minimum(1.0, headroom / 0.35)
            mean_o_next = occ_mesh + drift_o

            scarcity_push = 0.012 * (occ_mesh - 0.58)
            last_min_cut = np.where((d <= 6) & (occ_mesh < 0.50), -0.014, 0.0)
            mean_c_next = cm_mesh + scarcity_push + last_min_cut - 0.08 * (cm_mesh - 1.0)

            if d == 1:
                cont_val = np.zeros((n_o, n_c), dtype=np.float64)
            else:
                cont_val = np.zeros((n_o, n_c), dtype=np.float64)
                for no, wo in zip(gh_nodes, gh_weights):
                    o_q = np.clip(mean_o_next + no * sigma_o, 0.05, 0.98)
                    for nc, wc in zip(gh_nodes, gh_weights):
                        c_q = np.clip(mean_c_next + nc * sigma_c, 0.65, 1.55)
                        cont_val += (wo * wc) * self._bilinear_interp(v_next, o_q, c_q)

            lead_eff = self.demand_model.lead_time_arrival_effect(d)
            if d >= 15:
                lead_beta = np.full_like(occ_mesh, 0.30)
            elif d >= 5:
                lead_beta = np.zeros_like(occ_mesh)
            else:
                lead_beta = np.where(
                    occ_mesh >= 0.70, -0.60, np.where(occ_mesh <= 0.45, 0.55, 0.0)
                )

            tier_off = {"budget": 0.35, "midrange": 0.0, "premium": -0.30}.get(
                listing.price_tier, 0.0
            )
            beta_mesh = np.clip(
                (
                    3.70
                    - 0.85 * np.log(season_idx)
                    - 0.45 * float(is_weekend)
                    - 1.35 * (occ_mesh - 0.50)
                    + tier_off
                    + lead_beta
                )
                * self.regime.elasticity_scale,
                1.4,
                7.0,
            )

            base_logit = (
                -3.98
                + 0.85 * np.log(season_idx)
                + 0.30 * float(is_weekend)
                + 1.15 * (occ_mesh - 0.50)
                + lead_eff
                + 0.16 * listing.listing_appeal_score
                + self.regime.demand_logit_shift
            )

            gap_comp = (prices_a[None, None, :] - comp_prices_mesh[:, :, None]) / comp_prices_mesh[:, :, None]
            eff_gap = 0.55 * gap_fair_a[None, None, :] + 0.45 * gap_comp
            extra = 0.85 * np.maximum(0.0, eff_gap - 0.15) ** 2
            logits = base_logit[:, :, None] - beta_mesh[:, :, None] * (eff_gap + extra)
            probs = np.clip(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), 0.0005, 0.92)

            q_d = probs * ACTION_MULTIPLIERS[None, None, :] + (1.0 - probs) * (
                self.gamma * cont_val[:, :, None]
            )
            q_table[d] = q_d
            v_next = np.max(q_d, axis=-1)

        self._cache[key] = q_table
        return q_table

    def action_values(self, state: PricingState) -> np.ndarray:
        shock_bucket = round(state.event_shock / 0.04) * 0.04
        q_table = self._solve_q_table(
            state.listing, state.season, state.is_weekend, shock_bucket
        )
        comp_anchor = self._comp_anchor(
            state.listing, state.season, state.is_weekend, shock_bucket
        )
        cm = state.competitor_price / comp_anchor
        o_min, o_max = float(self.occ_grid[0]), float(self.occ_grid[-1])
        c_min, c_max = float(self.comp_mult_grid[0]), float(self.comp_mult_grid[-1])
        n_o, n_c = len(self.occ_grid), len(self.comp_mult_grid)

        o_pos = min(max((state.occupancy - o_min) / (o_max - o_min), 0.0), 1.0) * (n_o - 1)
        c_pos = min(max((cm - c_min) / (c_max - c_min), 0.0), 1.0) * (n_c - 1)
        o0 = int(o_pos)
        c0 = int(c_pos)
        o1 = min(o0 + 1, n_o - 1)
        c1 = min(c0 + 1, n_c - 1)
        wo = o_pos - o0
        wc = c_pos - c0

        d = min(max(int(state.days_to_check_in), 1), HORIZON_DAYS)
        qd = q_table[d]
        return (
            (1.0 - wo) * (1.0 - wc) * qd[o0, c0]
            + (1.0 - wo) * wc * qd[o0, c1]
            + wo * (1.0 - wc) * qd[o1, c0]
            + wo * wc * qd[o1, c1]
        )

    def select_action(self, state: PricingState) -> int:
        return int(np.argmax(self.action_values(state)))
