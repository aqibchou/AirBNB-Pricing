"""Data cleaning, short-term filtering, peer benchmarking, and market priors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


@dataclass(frozen=True)
class PreprocessConfig:
    """Filtering and feature engineering thresholds."""

    max_minimum_nights: int = 7
    price_upper_quantile: float = 0.99
    min_price: float = 25.0
    max_blocked_rate: float = 0.98
    min_peer_group_size: int = 5
    near_term_horizon_days: int = 90
    review_window_start: str = "2024-09-01"
    review_window_end: str = "2026-09-01"


def preprocess_toronto_data(
    raw_dir: Path,
    processed_dir: Path,
    config: PreprocessConfig = PreprocessConfig(),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run cleaning, filtering, peer benchmarking, and empirical signal extraction."""
    raise NotImplementedError("Data filtering and preprocessing will be implemented next.")
