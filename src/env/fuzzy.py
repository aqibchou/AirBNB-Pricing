"""Triangular/trapezoidal Ruspini fuzzy membership functions for days_to_check_in.

Provides a smooth partition of unity (sum_k mu_k(d) == 1 for all d in [1, 30])
across 5 linguistic lead-time sets:
  0: Last-Minute  (peak at perishable boundary d = 1, fades to 0 at d = 4)
  1: Urgent       (rises 1 -> 4, fades 4 -> 9)
  2: Mid-Window   (rises 4 -> 9, fades 9 -> 17)
  3: Early-Mid    (rises 9 -> 17, fades 17 -> 27)
  4: Early-Bird   (rises 17 -> 27, plateau 1.0 for d >= 27)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


FUZZY_LEAD_LABELS: Tuple[str, ...] = (
    "Last-Minute",
    "Urgent",
    "Mid-Window",
    "Early-Mid",
    "Early-Bird",
)
FUZZY_LEAD_CENTERS = np.array([1.0, 4.0, 9.0, 17.0, 27.0], dtype=np.float64)
NUM_FUZZY_LEAD_SETS = len(FUZZY_LEAD_CENTERS)


def compute_lead_time_memberships(days_to_check_in: float) -> np.ndarray:
    """Return 5-element fuzzy membership vector summing to 1.0 (Ruspini partition)."""
    d = float(days_to_check_in)
    mu = np.zeros(NUM_FUZZY_LEAD_SETS, dtype=np.float64)
    c = FUZZY_LEAD_CENTERS

    if d <= c[0]:
        mu[0] = 1.0
        return mu
    if d >= c[-1]:
        mu[-1] = 1.0
        return mu

    k = int(np.searchsorted(c, d, side="right")) - 1
    k = min(max(k, 0), NUM_FUZZY_LEAD_SETS - 2)
    span = c[k + 1] - c[k]
    w_right = (d - c[k]) / span
    mu[k] = 1.0 - w_right
    mu[k + 1] = w_right
    return mu


# Precomputed lookup table for integer days 0..30 (fast O(1) access in FQL training)
FUZZY_LEAD_LUT = np.vstack(
    [compute_lead_time_memberships(d) for d in range(31)]
)


def active_fuzzy_memberships(days_to_check_in: int) -> List[Tuple[int, float]]:
    """Return list of (set_idx, weight) pairs with non-zero firing strength."""
    d_clamped = int(np.clip(days_to_check_in, 0, 30))
    row = FUZZY_LEAD_LUT[d_clamped]
    return [(k, float(row[k])) for k in range(NUM_FUZZY_LEAD_SETS) if row[k] > 1e-9]


def format_lead_time_fuzzy(days_to_check_in: int) -> str:
    """Human-readable linguistic description, e.g. '67% Urgent + 33% Last-Minute'."""
    active = sorted(
        active_fuzzy_memberships(days_to_check_in), key=lambda x: x[1], reverse=True
    )
    parts = [f"{w * 100:.0f}% {FUZZY_LEAD_LABELS[k]}" for k, w in active]
    return " + ".join(parts)
