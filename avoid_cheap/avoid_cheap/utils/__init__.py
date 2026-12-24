"""Small training utilities with lazy diffusion exports.

The diffusion classes live under :mod:`avoid_cheap.model`. Importing them eagerly
here creates a direct-import cycle through ``model.rl_utils``; the public names are
therefore resolved only when requested.
"""

import torch
import torch.nn.functional as F

from ..geometry_losses import (
    compute_ic_rcdl_obstacle_loss,
    physical_waypoint_loss,
    polygon_clearance,
)


_LAZY_DIFFUSION_EXPORTS = {
    "DPM_Solver": ("avoid_cheap.model.diffusion_utils.dpm_solver_pytorch", "DPM_Solver"),
    "NoiseScheduleVP": ("avoid_cheap.model.diffusion_utils.dpm_solver_pytorch", "NoiseScheduleVP"),
    "model_wrapper": ("avoid_cheap.model.diffusion_utils.dpm_solver_pytorch", "model_wrapper"),
    "DiffusionSDE": ("avoid_cheap.model.diffusion_utils.diffusion_sde", "DiffusionSDE"),
    "TimeSampler": ("avoid_cheap.model.diffusion_utils.diffusion_sde", "TimeSampler"),
}


def __getattr__(name):
    """Resolve diffusion classes on demand without importing ``model`` here."""
    target = _LAZY_DIFFUSION_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    from importlib import import_module

    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def detached_integral(u: torch.Tensor, detach_window_size: int = 1) -> torch.Tensor:
    """Official detached integral implementation from dp_vla_agent.py.
    u: (B, T, D)
    """
    cum_detach = torch.cumsum(u.detach(), dim=-2)
    cum_normal = torch.cumsum(u, dim=-2)

    shifted = torch.roll(cum_normal, shifts=detach_window_size, dims=-2)
    shifted[..., :detach_window_size, :] = 0
    sum_recent = cum_normal - shifted

    cum_detach_shifted = torch.roll(cum_detach, shifts=detach_window_size, dims=-2)
    cum_detach_shifted[..., :detach_window_size, :] = 0

    cumulative_sum = cum_detach_shifted + sum_recent
    return cumulative_sum


def normalize_xy(xy: torch.Tensor, state_normalizer) -> torch.Tensor:
    """Normalize physical x/y coordinates with the state position statistics."""
    mean = state_normalizer.mean[:2].to(device=xy.device, dtype=xy.dtype)
    std = state_normalizer.std[:2].to(device=xy.device, dtype=xy.dtype)
    eps = float(getattr(state_normalizer, "eps", 1e-6))
    return (xy - mean) / (std + eps)


def clamp_normalized_goal(goal: torch.Tensor, max_norm: float = 4.5) -> torch.Tensor:
    """Keep goal conditioning inside the configured in-distribution radius."""
    limit = float(max_norm)
    if not torch.isfinite(torch.as_tensor(limit)) or limit <= 0.0:
        raise ValueError("max_norm must be finite and positive")
    goal_tensor = goal if isinstance(goal, torch.Tensor) else torch.as_tensor(goal)
    if goal_tensor.ndim < 1:
        raise ValueError("goal must have a final feature dimension")
    norm = torch.linalg.vector_norm(goal_tensor.float(), dim=-1, keepdim=True)
    scale = torch.clamp(limit / norm.clamp_min(torch.finfo(norm.dtype).eps), max=1.0)
    return goal_tensor * scale.to(dtype=goal_tensor.dtype)


def normalized_velocity_to_physical_waypoints(
    actions: torch.Tensor,
    state_normalizer,
    dt,
    detach_window_size: int = 3,
    velocity_clip=None,
) -> torch.Tensor:
    """Integrate normalized velocity actions into physical metre waypoints.

    The model predicts normalized state channels.  Position losses must therefore
    use ``v_phys = z_v * sigma_v + mu_v`` before integrating with the scenario
    timestep.  ``dt`` may be a scalar or a tensor of shape ``[B]``.
    """
    if actions.ndim < 2 or actions.shape[-1] < 2:
        raise ValueError("actions must have at least two velocity channels")
    pred_v = actions[..., :2].float()
    # Clipping is available only as an explicit caller request.  In
    # particular, normalized model output is never silently clipped at +/-100.
    if velocity_clip is not None:
        clip_value = float(velocity_clip)
        if not torch.isfinite(torch.tensor(clip_value)) or clip_value <= 0.0:
            raise ValueError("velocity_clip must be finite and positive when supplied")
        pred_v = torch.clamp(pred_v, -clip_value, clip_value)
    mean = state_normalizer.mean[2:4].to(device=pred_v.device, dtype=pred_v.dtype)
    std = state_normalizer.std[2:4].to(device=pred_v.device, dtype=pred_v.dtype)
    eps = float(getattr(state_normalizer, "eps", 1e-6))
    physical_v = pred_v * (std + eps) + mean
    integrated = detached_integral(physical_v, detach_window_size=detach_window_size)
    dt = torch.as_tensor(dt, device=pred_v.device, dtype=pred_v.dtype)
    if dt.ndim > 1 or (dt.ndim == 1 and dt.numel() not in (1, pred_v.shape[0])):
        raise ValueError("dt must be a scalar or a tensor with one value per batch item")
    if not torch.isfinite(dt).all() or (dt <= 0).any():
        raise ValueError("dt must contain finite positive seconds")
    if dt.ndim == 1 and dt.numel() == 1:
        dt = dt.reshape(())
    if dt.ndim == 0:
        return integrated * dt
    return integrated * dt.reshape(-1, 1, 1)


def hybrid_loss(pred_actions: torch.Tensor, target_actions: torch.Tensor, W: int = 3, omega: float = 0.1) -> torch.Tensor:
    """Official hybrid loss calculation using detached_integral."""
    l_action = F.mse_loss(pred_actions, target_actions)
    pred_wpt = detached_integral(pred_actions[..., :2], detach_window_size=W)
    target_wpt = torch.cumsum(target_actions[..., :2], dim=-2)
    l_wpt = physical_waypoint_loss(pred_wpt, target_wpt)
    return l_action + omega * l_wpt


def reward_weighted_diffusion_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    rewards: torch.Tensor,
    beta: float = 1.0,
    W: int = 3,
    omega: float = 0.1,
) -> torch.Tensor:
    """Official reward-weighted diffusion loss for HDP RL posttraining (DpVlaRlAgent).

    Computes group-normalized exponential reward weights:
        weight = exp(beta * (r - mean) / (std + 1e-6))
    and applies them to the per-sample loss.
    """
    # Group-relative normalization if 2D (B, G), or standard normalization if 1D (B*G)
    if rewards.dim() == 2:
        r_norm = (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, keepdim=True) + 1e-6)
        r_norm = r_norm.reshape(-1)
    else:
        r_norm = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

    weights = torch.exp(beta * r_norm).detach()

    # Per-sample MSE
    per_sample_mse = F.mse_loss(pred, target, reduction="none").mean(dim=[-1, -2])

    if W > 0 and omega > 0:
        pred_wpt = detached_integral(pred[..., :2], detach_window_size=W)
        target_wpt = torch.cumsum(target[..., :2], dim=-2)
        per_sample_wpt = ((pred_wpt - target_wpt) / 100.0).square().mean(dim=[-1, -2])
        per_sample_loss = per_sample_mse + omega * per_sample_wpt
    else:
        per_sample_loss = per_sample_mse

    return (weights * per_sample_loss).mean()


def apply_maritime_augmentations(
    batch: dict,
    p_map_drop: float = 0.15,
    p_agent_drop: float = 0.15,
    p_flip: float = 0.0,
    jitter_std: float = 1.5,
) -> dict:
    """Applies online domain-specific data augmentations for maritime diffusion training.

    1. Coastline Dropout: Randomly masks map_mask with probability p_map_drop.
    2. Agent Dropout: Randomly masks surround agents to simulate AIS packet drops.
    3. Polyline Jitter: Adds Gaussian noise (1.5m) to coastline polyline vertices.
    4. Reflection Flip: Mirrors port/starboard coordinates (y, vy, theta, yaw_rate).
    """
    augmented = dict(batch)
    ego_hist = batch["ego_history"].clone()
    target_full = batch["ego_target"].clone()
    agents = batch["agents_history"].clone()
    agents_future = batch.get("agents_future")
    if agents_future is not None:
        agents_future = agents_future.clone()
    map_lines = batch["map_lines"].clone()
    agent_mask = batch["agent_mask"].clone()
    map_mask = batch["map_mask"].clone()
    map_point_mask = batch.get("map_point_mask")
    if map_point_mask is not None:
        map_point_mask = map_point_mask.clone()

    B = ego_hist.shape[0]
    device = ego_hist.device

    # 1. Coastline Dropout (Open Sea conditioning)
    map_drop = (torch.rand(B, device=device) < p_map_drop)
    map_mask[map_drop] = True

    # 2. Agent Dropout (AIS Packet Loss simulation)
    agent_drop_rand = torch.rand(agent_mask.shape, device=device)
    agent_mask = agent_mask | (agent_drop_rand < p_agent_drop)

    # 3. Polyline Vertex Jittering (Tide & Map Noise)
    if map_lines.numel() > 0 and jitter_std > 0:
        noise = torch.randn_like(map_lines) * jitter_std
        if map_point_mask is not None:
            valid_points = (~map_point_mask) & (~map_mask.unsqueeze(-1))
            noise = noise * valid_points.unsqueeze(-1).to(noise.dtype)
        map_lines = map_lines + noise

    # 4. Port/Starboard Reflection Flip.  This is opt-in because reflection
    # changes the port/starboard asymmetry used by COLREGS decisions.
    flip_mask = torch.rand(B, device=device) < p_flip
    if flip_mask.any():
        signed_channels = (1, 3, 4, 5, 6)
        for tensor in [ego_hist, target_full]:
            tensor[flip_mask, :, list(signed_channels)] *= -1.0

        agents[flip_mask, ..., list(signed_channels)] *= -1.0
        if agents_future is not None:
            agents_future[flip_mask, ..., list(signed_channels)] *= -1.0
        map_lines[flip_mask, ..., 1] *= -1.0
        for goal_key in ("local_goal", "goal"):
            if goal_key in batch and batch[goal_key] is not None:
                goal = batch[goal_key].clone()
                goal[flip_mask, ..., 1] *= -1.0
                augmented[goal_key] = goal
        if "action_target" in batch and batch["action_target"] is not None:
            action_target = batch["action_target"].clone()
            # Canonical action is [vx_anchor, vy_anchor,
            # relative_heading, yaw_rate].
            action_target[flip_mask, ..., (1, 2, 3)] *= -1.0
            augmented["action_target"] = action_target

    augmented.update({
        "ego_history": ego_hist,
        "ego_target": target_full,
        "agents_history": agents,
        "map_lines": map_lines,
        "agent_mask": agent_mask,
        "map_mask": map_mask,
    })
    if agents_future is not None:
        augmented["agents_future"] = agents_future
    if map_point_mask is not None:
        augmented["map_point_mask"] = map_point_mask
    return augmented


class ZScoreNormalizer(torch.nn.Module):
    """Z-Score Standard Normalizer: z = (x - mean) / (std + eps).
    Normalizes dataset feature tensors to zero mean and unit variance per HDP paper specification.
    """

    def __init__(self, mean, std, eps: float = 1e-6):
        super().__init__()
        mean_t = torch.tensor(mean, dtype=torch.float32) if not isinstance(mean, torch.Tensor) else mean
        std_t = torch.tensor(std, dtype=torch.float32) if not isinstance(std, torch.Tensor) else std
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t)
        self.eps = eps

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Z-Score normalization: (x - mean) / (std + eps)."""
        m = self.mean.to(device=x.device, dtype=x.dtype)
        s = self.std.to(device=x.device, dtype=x.dtype)
        return (x - m) / (s + self.eps)

    def unnormalize(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse Z-Score transform: z * std + mean."""
        m = self.mean.to(device=z.device, dtype=z.dtype)
        s = self.std.to(device=z.device, dtype=z.dtype)
        return z * (s + self.eps) + m


class ExponentialMovingAverage:
    """Exponential Moving Average (EMA) of model weights.
    Matches timm / HDP paper implementation (decay=0.999).
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup = {}

    def update(self, model: torch.nn.Module) -> None:
        """Update shadow weights after an optimizer step."""
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    new_val = param.detach()
                    self.shadow[name].copy_(
                        self.decay * self.shadow[name] + (1.0 - self.decay) * new_val
                    )

    def apply_shadow(self, model: torch.nn.Module, strict: bool = True) -> None:
        """Substitute model weights with EMA tensors, validating all parameters."""
        trainable = {
            name: param for name, param in model.named_parameters()
            if param.requires_grad
        }
        if strict:
            missing = sorted(set(trainable) - set(self.shadow))
            unexpected = sorted(set(self.shadow) - set(trainable))
            if missing or unexpected:
                raise RuntimeError(
                    "EMA shadow keys do not match model parameters: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            for name, param in trainable.items():
                value = self.shadow[name]
                if not torch.is_tensor(value) or value.shape != param.shape:
                    raise RuntimeError(f"EMA shadow tensor {name!r} does not match model shape")
        self.backup = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    param.copy_(self.shadow[name])

    def restore(self, model: torch.nn.Module) -> None:
        """Restore original training weights after eval."""
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.backup:
                    param.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        """Restore EMA tensors, rejecting architecture/key mismatches by default."""
        if not isinstance(state_dict, dict) or not isinstance(state_dict.get("shadow"), dict):
            raise ValueError("EMA state must contain a shadow tensor dictionary")
        incoming = state_dict["shadow"]
        if strict:
            expected_keys = set(self.shadow)
            incoming_keys = set(incoming)
            missing = sorted(expected_keys - incoming_keys)
            unexpected = sorted(incoming_keys - expected_keys)
            if missing or unexpected:
                raise RuntimeError(
                    "EMA state keys do not match the model: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            for name, expected in self.shadow.items():
                value = incoming[name]
                if not torch.is_tensor(value) or value.shape != expected.shape:
                    shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
                    raise RuntimeError(
                        f"EMA tensor {name!r} shape/type {shape} does not match "
                        f"expected {tuple(expected.shape)}"
                    )
        if "decay" not in state_dict:
            raise ValueError("EMA state must contain decay")
        try:
            decay = float(state_dict["decay"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("EMA decay must be a finite number between zero and one") from exc
        if not torch.isfinite(torch.tensor(decay)):
            raise ValueError("EMA decay must be finite")
        if not 0.0 <= decay <= 1.0:
            raise ValueError("EMA decay must be between zero and one")
        self.decay = decay
        restored = {}
        for name, value in incoming.items():
            if name not in self.shadow:
                if strict:
                    raise RuntimeError(f"Unexpected EMA tensor {name!r}")
                if not torch.is_tensor(value):
                    raise RuntimeError(f"EMA value {name!r} is not a tensor")
                restored[name] = value.detach().clone()
                continue
            if not torch.is_tensor(value):
                raise RuntimeError(f"EMA value {name!r} is not a tensor")
            restored[name] = value.detach().to(
                device=self.shadow[name].device,
                dtype=self.shadow[name].dtype,
            ).clone()
        self.shadow = restored


class ReplayBuffer:
    """Experience Replay Buffer for HDP RL Post-Training.
    Stores sampled rollout trajectories, scenario features, and evaluated rewards.
    Matches the official HDP implementation (deque-based with random sampling).
    """

    def __init__(self, maxsize: int = None):
        import random
        from collections import deque
        self.sample_queue = deque(maxlen=maxsize)
        self.current_epoch = 0

    def full(self):
        return len(self.sample_queue) >= self.sample_queue.maxlen if self.sample_queue.maxlen else False

    def put(self, *items):
        self.sample_queue.append(items)

    def get(self, size):
        import random
        if len(self.sample_queue) <= 0:
            raise ValueError("Sample size exceeds queue size")

        item_list = random.choices(tuple(self.sample_queue), k=size)
        return [
            torch.cat(list(row), dim=0) if isinstance(row[0], torch.Tensor) else list(row)
            for row in zip(*item_list)
        ]

    def clear(self):
        self.sample_queue.clear()

    def __len__(self):
        return len(self.sample_queue)


__all__ = [
    "DPM_Solver",
    "NoiseScheduleVP",
    "model_wrapper",
    "DiffusionSDE",
    "TimeSampler",
    "detached_integral",
    "normalize_xy",
    "clamp_normalized_goal",
    "normalized_velocity_to_physical_waypoints",
    "compute_ic_rcdl_obstacle_loss",
    "polygon_clearance",
    "physical_waypoint_loss",
    "hybrid_loss",
    "reward_weighted_diffusion_loss",
    "apply_maritime_augmentations",
    "ExponentialMovingAverage",
    "ZScoreNormalizer",
    "ReplayBuffer",
]
