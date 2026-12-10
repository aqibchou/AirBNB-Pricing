"""Win/loss attribution and policy comparison skeleton."""

from __future__ import annotations

from typing import Any, Dict


def compute_win_loss_attribution(
    agent_result: Dict[str, Any],
    baseline_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Decompose paired CRN outcomes between an RL agent and a baseline."""
    raise NotImplementedError("Win/loss attribution will be implemented in evaluation step.")
