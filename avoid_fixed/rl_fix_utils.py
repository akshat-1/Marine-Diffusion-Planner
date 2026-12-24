"""Isolated learning-signal fixes for :mod:`avoid_fixed.train_rl_fix`.

The production ``train_rl2.py`` and its loss implementation intentionally stay
unchanged.  This module contains the small, testable policy-selection pieces
used only by the fixed trainer:

* hard static-safety eligibility with geodesic-aware fallback,
* a DP cost-to-go bonus on top of the complete maritime reward,
* deterministic anchor inclusion when it has materially lower cost-to-go, and
* explicit diagnostics for every way a group can carry or lose gradient.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


DEFAULT_TIE_THRESHOLDS = (1.0e-5, 1.0e-3, 1.0e-2, 5.0e-2)


def _require_group_shape(name: str, value: torch.Tensor, shape: tuple[int, int]) -> None:
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")


def compose_dp_ranking_rewards(
    maritime_rewards: torch.Tensor,
    geodesic_progress: torch.Tensor,
    geodesic_query_valid: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    geodesic_bonus: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ranking rewards and the effective eligibility mask.

    ``maritime_rewards`` retains land clearance, traffic, COLREGS, stability,
    goal, comfort, and kinematic terms.  ``geodesic_progress`` is the existing
    normalized reduction in free-space cost-to-go.  The fixed ranking adds a
    strong bonus to that DP potential instead of replacing the other terms.

    Static-land crossing, out-of-raster, and non-finite candidates have already
    been removed by ``eligible_mask``.  If at least one eligible candidate in a
    group has a valid geodesic query, eligible candidates without a valid query
    are also excluded.  If none has a valid query, all otherwise-eligible
    candidates remain usable and ranking falls back to the maritime reward.
    """

    if maritime_rewards.ndim != 2:
        raise ValueError("maritime_rewards must have shape [B, N]")
    shape = tuple(maritime_rewards.shape)
    _require_group_shape("geodesic_progress", geodesic_progress, shape)
    _require_group_shape("geodesic_query_valid", geodesic_query_valid, shape)
    _require_group_shape("eligible_mask", eligible_mask, shape)
    if not math.isfinite(float(geodesic_bonus)) or float(geodesic_bonus) < 0.0:
        raise ValueError("geodesic_bonus must be finite and non-negative")
    if not torch.isfinite(maritime_rewards).all():
        raise ValueError("maritime_rewards must be finite")

    eligible = eligible_mask.to(device=maritime_rewards.device, dtype=torch.bool)
    query_valid = geodesic_query_valid.to(
        device=maritime_rewards.device, dtype=torch.bool
    )
    progress = geodesic_progress.to(
        device=maritime_rewards.device, dtype=maritime_rewards.dtype
    )
    finite_progress = torch.isfinite(progress)
    query_valid = query_valid & finite_progress

    group_has_dp = (eligible & query_valid).any(dim=1, keepdim=True)
    effective_eligible = eligible & (~group_has_dp | query_valid)
    dp_bonus = torch.where(query_valid, progress, torch.zeros_like(progress))
    ranking_rewards = maritime_rewards + float(geodesic_bonus) * dp_bonus
    if not torch.isfinite(ranking_rewards).all():
        raise ValueError("DP ranking rewards must be finite")
    return ranking_rewards, effective_eligible


def choose_anchor_training_mask(
    safe_mask: torch.Tensor,
    anchor_exists: torch.Tensor,
    geodesic_end_m: torch.Tensor,
    geodesic_query_valid: torch.Tensor,
    random_inject: torch.Tensor,
    *,
    policy_slots: int,
    inject_when_needed: bool = True,
    capped_scale: float = 0.5,
    better_margin_m: float = 25.0,
) -> Dict[str, torch.Tensor]:
    """Choose anchor inclusion and influence for one candidate group.

    The final column is the anchor.  It is included when randomly selected,
    when no policy candidate is safe, or when it improves the best safe policy
    endpoint's geodesic cost by at least ``better_margin_m``.  Needed and
    DP-better anchors receive scale 1.  Other randomly included anchors retain
    ``capped_scale`` so they cannot dominate ordinary policy exploration.
    """

    if safe_mask.ndim != 2:
        raise ValueError("safe_mask must have shape [B, policy_slots + 1]")
    batch, slots = safe_mask.shape
    if int(policy_slots) < 1 or slots != int(policy_slots) + 1:
        raise ValueError("safe_mask must contain policy_slots plus one anchor slot")
    shape = (batch, slots)
    _require_group_shape("geodesic_end_m", geodesic_end_m, shape)
    _require_group_shape("geodesic_query_valid", geodesic_query_valid, shape)
    if tuple(anchor_exists.shape) != (batch,):
        raise ValueError(f"anchor_exists must have shape {(batch,)}")
    if tuple(random_inject.shape) != (batch,):
        raise ValueError(f"random_inject must have shape {(batch,)}")
    if not math.isfinite(float(capped_scale)) or float(capped_scale) < 0.0:
        raise ValueError("capped_scale must be finite and non-negative")
    if not math.isfinite(float(better_margin_m)) or float(better_margin_m) < 0.0:
        raise ValueError("better_margin_m must be finite and non-negative")

    device = safe_mask.device
    safe = safe_mask.to(dtype=torch.bool)
    exists = anchor_exists.to(device=device, dtype=torch.bool)
    chance = random_inject.to(device=device, dtype=torch.bool)
    query_valid = geodesic_query_valid.to(device=device, dtype=torch.bool)
    end_cost = geodesic_end_m.to(device=device)
    finite_cost = torch.isfinite(end_cost)
    query_valid = query_valid & finite_cost

    policy_safe = safe[:, :policy_slots]
    policy_safe_count = policy_safe.sum(dim=1)
    anchor_safe = safe[:, policy_slots] & exists
    comparable_policy = policy_safe & query_valid[:, :policy_slots]
    policy_cost = torch.where(
        comparable_policy,
        end_cost[:, :policy_slots],
        torch.full_like(end_cost[:, :policy_slots], float("inf")),
    )
    best_policy_end_m = policy_cost.min(dim=1).values
    anchor_end_m = end_cost[:, policy_slots]
    has_comparable_policy = comparable_policy.any(dim=1)
    anchor_dp_better = (
        anchor_safe
        & has_comparable_policy
        & query_valid[:, policy_slots]
        & (anchor_end_m + float(better_margin_m) <= best_policy_end_m)
    )
    needed = (
        policy_safe_count == 0
        if inject_when_needed
        else torch.zeros(batch, dtype=torch.bool, device=device)
    )
    needed = needed & anchor_safe
    inject = anchor_safe & (chance | needed | anchor_dp_better)
    full_strength = inject & (needed | anchor_dp_better)
    anchor_scale = torch.where(
        full_strength,
        torch.ones(batch, device=device, dtype=end_cost.dtype),
        torch.full(
            (batch,), float(capped_scale), device=device, dtype=end_cost.dtype
        ),
    )
    weight_scale = torch.ones_like(end_cost)
    weight_scale[:, policy_slots] = anchor_scale

    valid_mask = safe.clone()
    valid_mask[:, policy_slots] = inject
    return {
        "valid_mask": valid_mask,
        "weight_scale": weight_scale,
        "policy_safe_count": policy_safe_count,
        "anchor_safe": anchor_safe,
        "anchor_inject": inject,
        "anchor_needed": needed,
        "anchor_dp_better": anchor_dp_better,
        "anchor_full_strength": full_strength,
        "best_policy_end_m": best_policy_end_m,
    }


@torch.no_grad()
def group_signal_diagnostics(
    rewards: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    min_group_std: float,
    thresholds: tuple[float, ...] = DEFAULT_TIE_THRESHOLDS,
) -> Dict[str, torch.Tensor]:
    """Count why groups are active or inactive under relative weighting.

    Threshold counters form a small empirical CDF of multi-candidate group
    standard deviation.  They make it possible to distinguish lack of a safe
    candidate from an overly broad reward-tie threshold without another run.
    """

    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [B, N]")
    shape = tuple(rewards.shape)
    _require_group_shape("eligible_mask", eligible_mask, shape)
    if not math.isfinite(float(min_group_std)) or float(min_group_std) < 0.0:
        raise ValueError("min_group_std must be finite and non-negative")
    clean_thresholds = tuple(float(value) for value in thresholds)
    if any((not math.isfinite(value)) or value < 0.0 for value in clean_thresholds):
        raise ValueError("diagnostic thresholds must be finite and non-negative")

    valid = eligible_mask.to(device=rewards.device, dtype=torch.bool)
    valid_f = valid.to(dtype=rewards.dtype)
    count = valid_f.sum(dim=1)
    denominator = count.clamp_min(1.0)
    mean = (rewards * valid_f).sum(dim=1) / denominator
    variance = (
        ((rewards - mean[:, None]).square() * valid_f).sum(dim=1) / denominator
    )
    std = variance.sqrt()
    multi = count >= 2.0
    no_eligible = count == 0.0
    solo = count == 1.0
    tie = multi & (std <= float(min_group_std))
    active_expected = solo | (multi & ~tie)

    dtype = rewards.dtype
    result: Dict[str, torch.Tensor] = {
        "no_eligible_groups": no_eligible.sum().to(dtype),
        "solo_eligible_groups": solo.sum().to(dtype),
        "multi_eligible_groups": multi.sum().to(dtype),
        "tie_groups": tie.sum().to(dtype),
        "expected_active_groups": active_expected.sum().to(dtype),
        "multi_std_sum": torch.where(multi, std, torch.zeros_like(std)).sum(),
    }
    for threshold in clean_thresholds:
        key = f"tie_groups_at_{threshold:.0e}"
        result[key] = (multi & (std <= threshold)).sum().to(dtype)
    return result


__all__ = [
    "DEFAULT_TIE_THRESHOLDS",
    "choose_anchor_training_mask",
    "compose_dp_ranking_rewards",
    "group_signal_diagnostics",
]
