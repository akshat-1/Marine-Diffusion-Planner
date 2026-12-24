"""train_goal's per-batch objective as a function, for train_scaling.py and the held-out loss probe.

It mirrors the inline block of train_goal.py's training loop (ego_target ... `loss = loss_vel + ...`) line for
line; tests/test_goal_loss.py runs that block, extracted from train_goal.py itself, on the same batch and RNG
state and requires identical numbers, so any drift between the two fails the test.

``t_cont``/``noise`` fix the diffusion time and noise (deterministic held-out probe); without them the draw is
diffusion_sde.sample(...), exactly as in training.
"""
from __future__ import annotations

import torch

# the same import path as train_goal (importing train_goal itself would patch print and open its live log)
from .utils import (clamp_normalized_goal, compute_ic_rcdl_obstacle_loss, normalize_xy,
                    normalized_velocity_to_physical_waypoints)


def goal_losses(raw_model, model, batch, *, config, state_normalizer, map_normalizer, diffusion_sde, device,
                use_amp, amp_dtype, device_type, obstacle_weight, boundary_factor, obstacle_norm,
                t_cont=None, noise=None):
    ego_target_phys = batch["ego_target"].to(device, non_blocking=True)
    target_wpt_phys = ego_target_phys[:, :, :2]
    local_goal_phys = batch.get("local_goal", ego_target_phys[:, -1, :2]).to(device, non_blocking=True)
    ego_length = batch.get("ego_length")
    if ego_length is None:
        ego_length = torch.full((ego_target_phys.shape[0],), 150.0, device=device)
    else:
        ego_length = ego_length.to(device, non_blocking=True).float()
    dt = batch.get("dt")
    if dt is None:
        dt = torch.full((ego_target_phys.shape[0],), 10.0, device=device)
    else:
        dt = dt.to(device, non_blocking=True).float()

    ego_hist = state_normalizer.normalize(batch["ego_history"].to(device, non_blocking=True))
    target_full = state_normalizer.normalize(batch["ego_target"].to(device, non_blocking=True))
    agents = state_normalizer.normalize(batch["agents_history"].to(device, non_blocking=True))
    map_lines_phys = batch["map_lines"].to(device, non_blocking=True)
    map_lines = map_normalizer.normalize(map_lines_phys)
    agent_mask = batch["agent_mask"].to(device, non_blocking=True)
    map_mask = batch["map_mask"].to(device, non_blocking=True)
    map_point_mask = batch.get("map_point_mask")
    if map_point_mask is None:
        map_point_mask = torch.zeros(map_lines.shape[:-1], dtype=torch.bool, device=device)
    else:
        map_point_mask = map_point_mask.to(device, non_blocking=True)

    finite_inputs = (
        torch.isfinite(ego_hist).all()
        and torch.isfinite(target_full).all()
        and torch.isfinite(ego_target_phys).all()
        and torch.isfinite(local_goal_phys).all()
        and torch.isfinite(ego_length).all()
    )

    model_actions = target_full[:, :, 2:6]
    goal_norm = clamp_normalized_goal(normalize_xy(local_goal_phys, state_normalizer), max_norm=4.5)

    if t_cont is None:
        action_with_noise, t_continuous, target_dict = diffusion_sde.sample(model_actions)
    else:
        sde = diffusion_sde.sde
        t_continuous = t_cont.to(model_actions.device)
        z = noise.to(model_actions.device)
        alpha_t, sigma_t = sde.marginal_alpha(t_continuous), sde.marginal_std(t_continuous)
        action_with_noise = alpha_t[:, None, None] * model_actions + sigma_t[:, None, None] * z
        target_dict = {"x_start": model_actions}
    t = diffusion_sde.model_input_time(t_continuous)

    dim_state = ego_hist.shape[-1]
    proprio = torch.cat([
        ego_hist[:, -1, :],
        torch.zeros((ego_hist.shape[0], max(0, config.dim_y - dim_state)), device=device)
    ], dim=-1)[:, :config.dim_y]

    enc_out = raw_model.fallback_encoder(
        ego_hist, agents, map_lines, agent_mask, map_mask,
        goal=goal_norm, map_point_mask=map_point_mask,
    )

    with torch.amp.autocast(device_type, enabled=use_amp, dtype=amp_dtype):
        output = model(
            action_with_noise=action_with_noise,
            time=t,
            proprio=proprio,
            encoder_hidden_states=enc_out.last_hidden_state,
            attention_mask=enc_out.attention_mask,
        )
        if "expert_clear" in batch:
            imit_w = batch["expert_clear"].to(device, non_blocking=True).float().reshape(-1)
        else:
            imit_w = torch.ones(output.prediction.shape[0], device=device)
        imit_den = imit_w.sum().clamp_min(1.0)

        per_vel = (output.prediction.float() - target_dict["x_start"].float()).square().mean(dim=(-1, -2))
        loss_vel = (per_vel * imit_w).sum() / imit_den
        out = {"finite_inputs": finite_inputs, "imit_w": imit_w, "per_vel": per_vel, "loss_vel": loss_vel}
        if config.kinematic_type == "diff":
            pred_wpt_phys = normalized_velocity_to_physical_waypoints(output.prediction.float(), state_normalizer, dt, detach_window_size=3)
            per_wpt = ((pred_wpt_phys - target_wpt_phys.float()) / 100.0).square().mean(dim=(-1, -2))
            loss_wpt = (per_wpt * imit_w).sum() / imit_den
            pred_endpoint = pred_wpt_phys[:, -1, :2]
            per_goal = ((pred_endpoint - local_goal_phys.float()) / 100.0).square().mean(dim=-1)
            loss_goal = (per_goal * imit_w).sum() / imit_den
            loss_obstacle = compute_ic_rcdl_obstacle_loss(
                pred_wpt_phys, target_wpt_phys.float(), map_lines_phys, map_mask,
                map_point_mask=map_point_mask, ship_length_m=ego_length, boundary_factor=boundary_factor,
            ) / obstacle_norm
            loss = loss_vel + 0.1 * loss_wpt + 1.0 * loss_goal + obstacle_weight * loss_obstacle
            out.update(per_wpt=per_wpt, per_goal=per_goal, loss_wpt=loss_wpt, loss_goal=loss_goal,
                       loss_obstacle=loss_obstacle)
        else:
            loss = loss_vel
        out["loss"] = loss
    return out


# ── constructors mirroring train_goal.py (also checked by test_goal_loss.py) ─────────────────────────────────
def make_config(hidden_size=512, depth=6, num_heads=8, pred_frames=15):
    from .model import DpVlaConfig
    return DpVlaConfig(with_encoder=False, hidden_size=hidden_size, depth=depth, num_heads=num_heads,
                       num_actions=pred_frames, dim_action=4, dim_y=12, dim_goal=2, model_type="x_start",
                       kinematic_type="diff")


def make_normalizers(device):
    from .utils import ZScoreNormalizer
    state = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
                             std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5]).to(device)
    mapn = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
    return state, mapn


def make_diffusion_sde():
    from .model import DiffusionSDE, NoiseScheduleVP, TimeSampler
    alphas_cumprod = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * 3.141592653589793 * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = torch.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 0.0001, 0.9999)
    return DiffusionSDE(sde=NoiseScheduleVP(schedule="discrete", betas=betas),
                        time_sampler=TimeSampler(sample_method="uniform", eps=1e-3), sample_order=2,
                        sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)


# train_goal defaults (--obstacle-loss-weight / --obstacle-boundary-factor / --obstacle-loss-normalization)
OBSTACLE_DEFAULTS = dict(obstacle_weight=0.5, boundary_factor=4.0, obstacle_norm=10000.0)
