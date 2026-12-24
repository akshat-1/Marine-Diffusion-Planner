"""Small, on-policy RL helpers for the diffusion action head.

The trainer intentionally does not use the replay buffer below: rollout
groups are sampled and optimized on-policy in the same update.  The legacy
buffer remains exported for callers that import it from ``model``.
"""

from __future__ import annotations

import os
import random
from collections import deque
from typing import Any, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F


class ReplayBuffer:
    """Compatibility container retained for the public model API."""

    def __init__(self, maxsize: Optional[int] = None):
        self.sample_queue = deque(maxlen=maxsize)
        self.current_epoch = 0

    def full(self) -> bool:
        return len(self.sample_queue) >= self.sample_queue.maxlen if self.sample_queue.maxlen else False

    def put(self, *items) -> None:
        self.sample_queue.append(items)

    def get(self, size: int) -> List[Union[torch.Tensor, List[str]]]:
        if not self.sample_queue:
            raise ValueError("sample requested from an empty replay buffer")
        item_list = random.choices(tuple(self.sample_queue), k=size)
        return [
            torch.cat(list(row), dim=0) if isinstance(row[0], torch.Tensor) else list(row)
            for row in zip(*item_list)
        ]

    def clear(self) -> None:
        self.sample_queue.clear()

    def __len__(self) -> int:
        return len(self.sample_queue)


class CacheExtractor:
    """Extract cached encoder features when an older caller requests them."""

    def __init__(self, data_list: List[str], cache_path: str, unique_name: str = "dp_vla_rl_feature"):
        self.cache_path = cache_path
        self.unique_name = unique_name
        self.data_path_dict = {p.split("/")[-1]: p for p in data_list}

    def get_feature_from_tokens(self, token_list: List[str]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        feature_eo_list = []
        feature_pr_list = []
        for token in token_list:
            cache_file = os.path.join(
                self.cache_path,
                self.data_path_dict.get(token, token),
                f"{self.unique_name}.gz",
            )
            if os.path.exists(cache_file):
                try:
                    feature = torch.load(
                        cache_file, map_location="cpu", weights_only=True
                    )
                except TypeError:
                    # PyTorch < 2.0 has no weights_only argument. Cache files
                    # are package-local tensor dictionaries, never checkpoints.
                    feature = torch.load(cache_file, map_location="cpu")
                if not isinstance(feature, dict):
                    raise ValueError(f"Malformed feature cache: {cache_file}")
                feature_eo_list.append(feature["encoder_output"])
                feature_pr_list.append(feature["meta_status"][:, :3].reshape(-1).unsqueeze(0))
            else:
                feature_eo_list.append(torch.zeros((1, 20, 512)))
                feature_pr_list.append(torch.zeros((1, 12)))
        return feature_eo_list, feature_pr_list


def _detached_integral(value: torch.Tensor, window: int) -> torch.Tensor:
    # Keep this local so importing model.rl_utils cannot create a model/utils
    # circular import.  The implementation matches utils.detached_integral.
    if window <= 0:
        raise ValueError("detached integration window must be positive")
    cum_detach = torch.cumsum(value.detach(), dim=-2)
    cum_normal = torch.cumsum(value, dim=-2)
    shifted = torch.roll(cum_normal, shifts=window, dims=-2)
    shifted[..., :window, :] = 0
    recent = cum_normal - shifted
    detached_shifted = torch.roll(cum_detach, shifts=window, dims=-2)
    detached_shifted[..., :window, :] = 0
    return detached_shifted + recent


def _physical_waypoints(
    actions: torch.Tensor,
    state_normalizer: Any,
    dt: float | torch.Tensor,
    detach_window_size: int,
) -> torch.Tensor:
    """Convert normalized velocity actions and integrate from the origin."""
    # Import the shared conversion lazily.  A fallback keeps this utility
    # usable in small unit tests where only model.rl_utils is imported.
    try:
        from ..utils import normalized_velocity_to_physical_waypoints

        return normalized_velocity_to_physical_waypoints(
            actions, state_normalizer, dt, detach_window_size=detach_window_size
        )
    except (ImportError, AttributeError):
        velocity = actions[..., :2].float()
        mean = state_normalizer.mean[2:4].to(device=velocity.device, dtype=velocity.dtype)
        std = state_normalizer.std[2:4].to(device=velocity.device, dtype=velocity.dtype)
        velocity = velocity * std + mean
        integrated = _detached_integral(velocity, detach_window_size)
        if torch.is_tensor(dt):
            dt_t = dt.to(device=velocity.device, dtype=velocity.dtype)
            if dt_t.ndim == 0:
                return integrated * dt_t
            return integrated * dt_t.reshape(-1, 1, 1)
        return integrated * float(dt)


def _validate_dt(dt: float | torch.Tensor, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(dt):
        dt_t = dt.to(device=device, dtype=dtype)
        if dt_t.ndim == 0:
            dt_t = dt_t.expand(batch)
        elif dt_t.ndim != 1 or dt_t.shape[0] != batch:
            raise ValueError(f"dt must be scalar or shape [{batch}], got {tuple(dt_t.shape)}")
    else:
        dt_t = torch.full((batch,), float(dt), device=device, dtype=dtype)
    if not torch.isfinite(dt_t).all() or (dt_t <= 0).any():
        raise ValueError("dt must be finite and strictly positive")
    return dt_t


def _per_sample_physical_waypoint_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    state_normalizer: Any,
    dt: float | torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Physical waypoint residuals, normalized by a 100 m-scale quantity."""
    if scale <= 0 or not torch.isfinite(torch.tensor(float(scale))):
        raise ValueError("physical waypoint scale must be finite and positive")
    dt_t = _validate_dt(dt, pred.shape[0], pred.device, pred.dtype)
    pred_wpt = _physical_waypoints(pred, state_normalizer, dt_t, window)
    target_wpt = _physical_waypoints(target, state_normalizer, dt_t, 1)
    residual = (pred_wpt - target_wpt) / float(scale)
    return residual.square().mean(dim=(-1, -2))


def _group_weights_2d(
    rewards: torch.Tensor,
    beta: float,
    discard_identical_groups: bool,
    valid_mask: Optional[torch.Tensor],
    min_group_std: float,
    solo_weight: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-group exponentiated-advantage weights with an optional safety mask.

    ``valid_mask`` ([B, G], True = eligible, e.g. "does not cross land") limits
    the group statistics and the training targets to eligible samples:

    * ineligible samples always get weight 0,
    * a group with no eligible sample contributes nothing,
    * a group with exactly one eligible sample trains toward it with
      ``solo_weight`` (this is the "a safe route was discovered" case and has
      no group-relative advantage to normalise),
    * a group with >= 2 eligible samples is z-scored among them, and is
      discarded when ``std <= min_group_std`` (a tie).

    With ``valid_mask=None`` and ``min_group_std=1e-5`` this reproduces the
    previous behaviour exactly.
    """
    if valid_mask is None:
        valid = torch.ones_like(rewards, dtype=torch.bool)
    else:
        if tuple(valid_mask.shape) != tuple(rewards.shape):
            raise ValueError("valid_mask must have the same shape as rewards")
        valid = valid_mask.to(device=rewards.device, dtype=torch.bool)
    valid_f = valid.to(rewards.dtype)
    count = valid_f.sum(dim=1, keepdim=True)
    count_safe = count.clamp_min(1.0)
    mean = (rewards * valid_f).sum(dim=1, keepdim=True) / count_safe
    variance = (((rewards - mean) ** 2) * valid_f).sum(dim=1, keepdim=True) / count_safe
    std = variance.sqrt()
    normalized = (rewards - mean) / (std + 1.0e-6)
    weights = torch.exp(torch.clamp(float(beta) * normalized, min=-20.0, max=20.0))
    weights = torch.where(valid, weights, torch.zeros_like(weights))
    if discard_identical_groups:
        tie = (count >= 2.0) & (std <= float(min_group_std))
        weights = torch.where(tie, torch.zeros_like(weights), weights)
    solo = (count == 1.0) & valid
    weights = torch.where(solo, torch.full_like(weights, float(solo_weight)), weights)
    return weights, valid


def _weight_stats(weights: torch.Tensor, valid: torch.Tensor, groups: int) -> dict:
    """Detached diagnostics: how much of the batch actually carries signal."""
    with torch.no_grad():
        w2 = weights.detach().reshape(groups, -1).float()
        group_sum = w2.sum(dim=1)
        active = group_sum > 0.0
        ess = group_sum.square() / w2.square().sum(dim=1).clamp_min(1.0e-12)
        active_f = active.float()
        ess_mean = torch.where(
            active.any(),
            (ess * active_f).sum() / active_f.sum().clamp_min(1.0),
            torch.zeros((), device=w2.device),
        )
        return {
            "weight_sum": w2.sum(),
            "active_groups": active_f.sum(),
            "groups": torch.tensor(float(groups), device=w2.device),
            "valid_fraction": valid.float().mean(),
            "ess_mean": ess_mean,
            "weights": w2,
        }


def reward_weighted_diffusion_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    rewards: torch.Tensor,
    beta: float = 1.0,
    W: int = 3,
    omega: float = 0.1,
    discard_identical_groups: bool = True,
    state_normalizer: Any = None,
    dt: float | torch.Tensor = 10.0,
    *,
    physical_scale: float = 100.0,
    valid_mask: Optional[torch.Tensor] = None,
    min_group_std: float = 1.0e-5,
    solo_weight: float = 1.0,
    weight_scale: Optional[torch.Tensor] = None,
    return_stats: bool = False,
):
    """Compute the on-policy reward-weighted diffusion objective.

    Reward groups use population standard deviation (``unbiased=False``),
    and exponentials are bounded to ``[-20, 20]`` before evaluation.  With
    the default ``discard_identical_groups=True``, a group with no reward
    variation (``std <= min_group_std``) contributes zero: there is no
    relative advantage to learn.  Set it to ``False`` to retain uniform
    exponential weights for such groups.

    ``valid_mask`` ([B, G], 2-D rewards only) is a safety gate; see
    :func:`_group_weights_2d`.  ``weight_scale`` ([B, G], 2-D rewards only) is
    a non-negative multiplier applied to the weights *after* normalisation,
    e.g. to cap the influence of an injected planner "anchor" candidate.
    When ``return_stats`` is True the function returns ``(loss, stats)``
    where ``stats`` holds detached diagnostics (including ``weights``).
    """
    if pred.ndim != 3 or target.shape != pred.shape:
        raise ValueError("pred and target must have identical shape [B*G, T, D]")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("pred and target must be finite")
    if not math_is_finite(beta):
        raise ValueError("beta must be finite")
    if not math_is_finite(physical_scale) or float(physical_scale) <= 0.0:
        raise ValueError("physical_scale must be finite and positive")
    if not math_is_finite(min_group_std) or float(min_group_std) < 0.0:
        raise ValueError("min_group_std must be finite and non-negative")
    if not math_is_finite(solo_weight) or float(solo_weight) < 0.0:
        raise ValueError("solo_weight must be finite and non-negative")

    if rewards.ndim == 2:
        group_batch, group_size = rewards.shape
        if group_size < 2:
            raise ValueError("group-relative reward normalization requires G >= 2")
        if pred.shape[0] != group_batch * group_size:
            raise ValueError("pred batch must equal rewards batch times group size")
        if not torch.isfinite(rewards).all():
            raise ValueError("rewards must be finite")
        weights_group, valid = _group_weights_2d(
            rewards, beta, discard_identical_groups, valid_mask,
            min_group_std, solo_weight,
        )
        if weight_scale is not None:
            if tuple(weight_scale.shape) != tuple(rewards.shape):
                raise ValueError("weight_scale must have the same shape as rewards")
            if not torch.isfinite(weight_scale).all() or (weight_scale < 0).any():
                raise ValueError("weight_scale must be finite and non-negative")
            weights_group = weights_group * weight_scale.to(
                device=weights_group.device, dtype=weights_group.dtype
            )
        weights = weights_group.reshape(-1)
        stat_groups = group_batch
    elif rewards.ndim == 1:
        if valid_mask is not None or weight_scale is not None:
            raise ValueError("valid_mask / weight_scale require 2-D [B, G] rewards")
        if rewards.shape[0] != pred.shape[0]:
            raise ValueError("one-dimensional rewards must match pred batch")
        if not torch.isfinite(rewards).all():
            raise ValueError("rewards must be finite")
        mean = rewards.mean()
        std = rewards.std(unbiased=False)
        normalized = (rewards - mean) / (std + 1.0e-6)
        weights = torch.exp(torch.clamp(float(beta) * normalized, min=-20.0, max=20.0))
        if discard_identical_groups and float(std.detach()) <= float(min_group_std):
            weights = torch.zeros_like(weights)
        valid = torch.ones_like(rewards, dtype=torch.bool)
        stat_groups = 1
    else:
        raise ValueError("rewards must have shape [B, G] or [B*G]")
    weights = weights.detach()

    per_sample_loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(-1, -2))
    if W > 0 and omega > 0:
        if state_normalizer is None:
            pred_wpt = _detached_integral(pred[..., :2], W)
            target_wpt = torch.cumsum(target[..., :2], dim=-2)
            waypoint_residual = (pred_wpt - target_wpt) / float(physical_scale)
            per_sample_wpt = waypoint_residual.square().mean(dim=(-1, -2))
        else:
            per_sample_wpt = _per_sample_physical_waypoint_loss(
                pred, target, state_normalizer, dt, W, physical_scale
            )
        per_sample_loss = per_sample_loss + float(omega) * per_sample_wpt

    weight_sum = weights.sum()
    # Deliberately preserve zero contribution for identical / fully gated
    # groups.  The small denominator prevents NaNs while leaving a zero
    # gradient/value.
    loss = (per_sample_loss * weights).sum() / weight_sum.clamp_min(1.0e-6)
    if return_stats:
        return loss, _weight_stats(weights, valid.reshape(-1), stat_groups)
    return loss


def math_is_finite(value: float) -> bool:
    return bool(torch.isfinite(torch.tensor(float(value))))
