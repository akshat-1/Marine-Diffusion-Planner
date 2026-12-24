#!/usr/bin/env python3
"""
HDP Reinforcement Learning Post-Training Engine for Goal-Conditioned Maritime Planner.

Implementation of Section 5 (Reinforcement Learning Post-training) of the HDP Paper:
  1. Loads pretrained goal model checkpoint (weights_goal/checkpoint_epoch_100.pt).
  2. Policy Rollout & Experience Sampling:
     Generates G candidate trajectories per scenario using model.generate().
  3. Safety & Goal Reward Evaluation:
     Computes reward r(s, a) using compute_maritime_rewards() (reward_fn.py).
  4. Group Normalization & Exponentiated Advantage Weights:
     r_norm = (r - mean_g) / (std_g + 1e-6)
     weights = exp(beta * r_norm)
  5. RL-Hybrid Loss Training:
     Computes reward_weighted_diffusion_loss() (L_RL-hybrid) and updates DiT parameters.
  6. Saves fine-tuned RL post-trained checkpoints to weights_rl/checkpoint_epoch_*.pt.
"""

import os
import sys
import glob
import math
import time
import logging
import torch
from torch.utils.data import DataLoader

# Force unbuffered stdout/stderr streams
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

TRAIN_RL_LIVE_LOG_PATH = os.path.join(SCRIPT_DIR, "train_rl_live.log")

def live_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    msg = sep.join(map(str, args))
    timestamp = time.strftime("[%H:%M:%S]")
    line = f"{timestamp}[INFO] {msg}"
    
    sys.stdout.write(line + end)
    sys.stdout.flush()
    try:
        with open(TRAIN_RL_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + end)
            f.flush()
    except Exception:
        pass

import builtins
builtins.print = live_print

# Configure logging to flush immediately
class UnbufferedFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

file_handler = UnbufferedFileHandler(TRAIN_RL_LIVE_LOG_PATH, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(file_handler)
if not any(isinstance(h, logging.StreamHandler) and h.stream == sys.stdout for h in root_logger.handlers):
    root_logger.addHandler(console_handler)

log = logging.getLogger("train_rl")

from preparedataset import AISScenarioDataset
from model import (
    DpVlaConfig,
    DpVlaModel,
    DiffusionSDE,
    NoiseScheduleVP,
    TimeSampler,
    reward_weighted_diffusion_loss,
)
from utils import (
    ExponentialMovingAverage,
    ZScoreNormalizer,
    normalize_xy,
    normalized_velocity_to_physical_waypoints,
)
from reward_fn import compute_maritime_rewards
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def _checkpoint_contract():
    """Load the shared checkpoint contract only when the trainer is run."""
    try:
        from checkpoint_contract import checkpoint_metadata, validate_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "checkpoint_contract.py is required for RL checkpoint loading/saving"
        ) from exc
    return checkpoint_metadata, validate_checkpoint


def _validate_checkpoint(checkpoint: dict, allow_legacy: bool) -> None:
    _, validate_checkpoint = _checkpoint_contract()
    validate_checkpoint(checkpoint, allow_legacy=allow_legacy)


def _cpu_state_dict(state_dict: dict) -> dict:
    return {
        key: value.detach().cpu().clone() if torch.is_tensor(value) else value
        for key, value in state_dict.items()
    }


def _cpu_ema_state(ema) -> dict:
    state = ema.state_dict()
    return {
        "decay": state["decay"],
        "shadow": _cpu_state_dict(state["shadow"]),
    }


def _raw_future_agents_to_reward_features(agents_future: torch.Tensor) -> torch.Tensor:
    """Convert raw future state features to the reward's six-channel contract."""
    if agents_future.ndim != 4 or agents_future.shape[-1] < 6:
        raise ValueError(
            "agents_future must have shape [B, N, T, >=6] with raw "
            "[x, y, vx, vy, heading, yaw_rate, ...] features"
        )
    return torch.cat(
        (
            agents_future[..., 0:4],
            torch.cos(agents_future[..., 4:5]),
            torch.sin(agents_future[..., 4:5]),
        ),
        dim=-1,
    )


def _physical_policy_actions(actions: torch.Tensor, state_normalizer) -> torch.Tensor:
    """Unnormalize canonical [vx, vy, relative_heading, yaw_rate] actions."""
    mean = state_normalizer.mean[2:6].to(device=actions.device, dtype=actions.dtype)
    std = state_normalizer.std[2:6].to(device=actions.device, dtype=actions.dtype)
    return actions * std + mean


def main():
    import argparse
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""  # no personal fallback
    default_scenario_dir = os.environ.get("SCENARIO_DIR")
    if not default_scenario_dir:
        for cand in [f"/scratch/{user}/generated_scenarios", f"/scratch/{user}/generated_scenarios", "/scratch/generated_scenarios", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_saved", "generated_scenarios"), "data/all_scenerios"]:
            if os.path.exists(cand):
                default_scenario_dir = cand
                break
    if not default_scenario_dir:
        default_scenario_dir = f"/scratch/{user}/generated_scenarios"

    parser = argparse.ArgumentParser(description="HDP RL Post-Training for Goal-Conditioned Maritime Planner")
    parser.add_argument("--scenario-dir", type=str, default=default_scenario_dir, help="Directory containing CommonOcean XML scenario files")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to pretrained goal model checkpoint")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per process")
    parser.add_argument("--group-size", type=int, default=4, help="Number of rollout candidates sampled per scenario for group-relative reward normalization (G)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of RL post-training epochs")
    parser.add_argument("--beta", type=float, default=1.0, help="RL reward exponentiation temperature beta")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for RL post-training")
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Explicitly permit checkpoints without the shared checkpoint contract",
    )
    args = parser.parse_args()

    SCENARIO_DIR = args.scenario_dir
    BATCH_SIZE = args.batch_size
    GROUP_SIZE = args.group_size
    if GROUP_SIZE < 2:
        raise ValueError("--group-size must be at least 2 for group-relative reward normalization")
    EPOCHS = args.epochs
    BETA = args.beta
    LR = args.lr

    OBS_FRAMES = 15
    PRED_FRAMES = 15
    MAX_AGENTS = 10
    MAX_POLYLINES = 20

    # Set weights_rl in main directory
    local_weight_dir = os.path.join(SCRIPT_DIR, "weights_rl")
    weight_dir = local_weight_dir
    os.makedirs(weight_dir, exist_ok=True)

    # Auto-detect latest pretrained goal checkpoint if not passed
    ckpt_path = args.checkpoint
    if not ckpt_path:
        search_dirs = [
            os.path.expanduser("~/scratch/weights_goal"),
            os.path.join(SCRIPT_DIR, "weights_goal"),
            "weights_goal",
        ]
        for d in search_dirs:
            if os.path.exists(d):
                for ep in [100, 90, 80, 70, 60, 50]:
                    cand = os.path.join(d, f"checkpoint_epoch_{ep}.pt")
                    if os.path.exists(cand):
                        ckpt_path = cand
                        break
            if ckpt_path:
                break

    # DDP & CPU/GPU Setup
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if is_distributed:
        backend = "gloo" if not torch.cuda.is_available() else "nccl"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if rank == 0:
        print(f"🚀 Initializing RL Post-Training Engine on device: {device} (World Size: {world_size})")
        print(f"📂 Scenario Dir: {SCENARIO_DIR}")
        print(f"💾 Pretrained Checkpoint: {ckpt_path}")
        print(f"⚙️ RL Group Size G: {GROUP_SIZE} | Reward Temperature Beta: {BETA}")

    # Build Data Loader
    dataset = AISScenarioDataset(
        scenario_dir=SCENARIO_DIR,
        obs_frames=OBS_FRAMES,
        pred_frames=PRED_FRAMES,
        max_agents=MAX_AGENTS,
        max_polylines=MAX_POLYLINES,
    )
    if is_distributed:
        sampler = DistributedSampler(dataset)
    else:
        sampler = None

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(len(dataset) >= BATCH_SIZE),
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    # Model Setup
    config = DpVlaConfig(
        with_encoder=False,
        hidden_size=512,
        depth=6,
        num_heads=8,
        num_actions=PRED_FRAMES,
        dim_action=4,
        dim_y=12,
        dim_goal=2,
        model_type="x_start",
        kinematic_type="diff",
    )
    model = DpVlaModel(config).to(device)

    if ckpt_path and os.path.exists(ckpt_path):
        if rank == 0:
            print(f"💾 Loading pretrained weights from '{ckpt_path}'...")
        checkpoint = torch.load(ckpt_path, map_location=device)
        _validate_checkpoint(checkpoint, allow_legacy=args.allow_legacy_checkpoint)
        model.load_state_dict(checkpoint["model"], strict=False)
        if rank == 0:
            print(f"✅ Pretrained Goal Model Loaded (Epoch {checkpoint.get('epoch')})")

    # Parameter Isolation: Freeze Context Encoder parameters during RL post-training
    for p in model.fallback_encoder.parameters():
        p.requires_grad = False

    if is_distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True)

    raw_model = model.module if is_distributed else model
    raw_model.fallback_encoder.eval()
    ema = ExponentialMovingAverage(raw_model, decay=0.999)

    # Auto-resume from existing RL fine-tuned checkpoint if available
    rl_checkpoint_path = None
    latest_rl_epoch = 0
    import re
    for d in [weight_dir, local_weight_dir]:
        if os.path.exists(d):
            for ckpt_file in sorted(glob.glob(os.path.join(d, "checkpoint_epoch_*.pt"))):
                m = re.search(r'checkpoint_epoch_(\d+)\.pt$', ckpt_file)
                if m:
                    ep = int(m.group(1))
                    if ep > latest_rl_epoch:
                        latest_rl_epoch = ep
                        rl_checkpoint_path = ckpt_file

    start_epoch = 1
    resume_checkpoint = None

    if rl_checkpoint_path and os.path.exists(rl_checkpoint_path):
        if rank == 0:
            print(f"🔄 Auto-resuming RL post-training from existing checkpoint: '{rl_checkpoint_path}'...")
        resume_checkpoint = torch.load(rl_checkpoint_path, map_location=device)
        _validate_checkpoint(resume_checkpoint, allow_legacy=args.allow_legacy_checkpoint)
        raw_model.load_state_dict(resume_checkpoint["model"], strict=False)
        if "ema" in resume_checkpoint:
            ema.load_state_dict(resume_checkpoint["ema"])
        start_epoch = resume_checkpoint.get("epoch", 0) + 1
        if rank == 0:
            print(f"✅ Resuming RL Post-Training from Epoch {start_epoch}")

    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
    ).to(device)
    map_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0],
        std=[2000.0, 2000.0],
    ).to(device)

    alphas_cumprod = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = torch.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 0.0001, 0.9999)
    sde = NoiseScheduleVP(schedule="discrete", betas=betas)
    time_sampler = TimeSampler(sample_method="uniform", eps=1e-3)
    diffusion_sde = DiffusionSDE(sde=sde, time_sampler=time_sampler, sample_order=2, sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)

    # Optimize ONLY trainable DiT Decoder parameters during RL fine-tuning
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
    if resume_checkpoint is not None and "optimizer" in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])

    if rank == 0:
        print(f"\n🎯 Starting RL Post-Training for {EPOCHS} Epochs (Starting Epoch {start_epoch})...")

    for epoch in range(start_epoch, EPOCHS + 1):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        model.train()
        # model.train() recursively changes every submodule; the frozen
        # context encoder must remain in eval mode so dropout cannot affect
        # either rollout features or the fixed conditioning representation.
        raw_model.fallback_encoder.eval()
        epoch_rl_loss = 0.0
        epoch_mean_reward = 0.0
        steps_count = 0

        for step, batch in enumerate(loader, 1):
            ego_target_phys = batch["ego_target"].to(device, non_blocking=True)
            local_goal = batch.get("local_goal", ego_target_phys[:, -1, :2]).to(device, non_blocking=True)
            dt = batch.get("dt")
            if dt is None:
                dt = torch.full((ego_target_phys.shape[0],), 10.0, device=device)
            else:
                dt = dt.to(device, non_blocking=True).float()
            if "agents_future" not in batch or "agent_future_mask" not in batch:
                raise KeyError("RL requires actual agents_future and agent_future_mask tensors")
            agents_future_raw = batch["agents_future"].to(device, non_blocking=True)
            agent_future_mask = batch["agent_future_mask"].to(device, non_blocking=True).bool()
            map_lines_raw = batch["map_lines"].to(device, non_blocking=True)
            initial_state_raw = batch["ego_history"][:, -1].to(device, non_blocking=True).float()
            initial_velocity = initial_state_raw[:, 2:4]
            initial_heading = initial_state_raw[:, 4]
            initial_yaw_rate = initial_state_raw[:, 5]
            agents_rep = _raw_future_agents_to_reward_features(agents_future_raw)

            ego_hist = state_normalizer.normalize(batch["ego_history"].to(device, non_blocking=True))
            target_full = state_normalizer.normalize(batch["ego_target"].to(device, non_blocking=True))
            agents = state_normalizer.normalize(batch["agents_history"].to(device, non_blocking=True))
            map_lines = map_normalizer.normalize(map_lines_raw)
            agent_mask = batch["agent_mask"].to(device, non_blocking=True)
            map_mask = batch["map_mask"].to(device, non_blocking=True)
            map_point_mask = batch.get("map_point_mask")
            if map_point_mask is None:
                map_point_mask = torch.zeros(map_lines.shape[:-1], dtype=torch.bool, device=device)
            else:
                map_point_mask = map_point_mask.to(device, non_blocking=True)

            if not (torch.isfinite(ego_hist).all() and torch.isfinite(target_full).all()):
                continue

            B = ego_hist.shape[0]
            goal_norm = normalize_xy(local_goal, state_normalizer)

            dim_state = ego_hist.shape[-1]
            proprio = torch.cat([
                ego_hist[:, -1, :],
                torch.zeros((B, max(0, config.dim_y - dim_state)), device=device)
            ], dim=-1)[:, :config.dim_y]

            # Context is frozen and evaluated without a graph.  This also
            # prevents encoder dropout from changing the on-policy context.
            raw_model.fallback_encoder.eval()
            with torch.no_grad():
                enc_out = raw_model.fallback_encoder(
                    ego_hist, agents, map_lines, agent_mask, map_mask,
                    goal=goal_norm, map_point_mask=map_point_mask,
                )

            # -------------------------------------------------------------
            # 1. Policy Rollout Phase (Sample G candidates per scenario)
            # -------------------------------------------------------------
            with torch.no_grad():
                enc_rep = enc_out.last_hidden_state.repeat_interleave(GROUP_SIZE, dim=0)
                prop_rep = proprio.repeat_interleave(GROUP_SIZE, dim=0)
                mask_rep = enc_out.attention_mask.repeat_interleave(GROUP_SIZE, dim=0)
                local_goal_rep = local_goal.repeat_interleave(GROUP_SIZE, dim=0)
                agent_mask_rep = agent_mask.repeat_interleave(GROUP_SIZE, dim=0)
                agent_future_mask_rep = agent_future_mask.repeat_interleave(GROUP_SIZE, dim=0)
                map_lines_rep = map_lines_raw.repeat_interleave(GROUP_SIZE, dim=0)
                map_mask_rep = map_mask.repeat_interleave(GROUP_SIZE, dim=0)
                map_point_mask_rep = map_point_mask.repeat_interleave(GROUP_SIZE, dim=0)
                agents_rep = agents_rep.repeat_interleave(GROUP_SIZE, dim=0)
                initial_velocity_rep = initial_velocity.repeat_interleave(GROUP_SIZE, dim=0)
                initial_heading_rep = initial_heading.repeat_interleave(GROUP_SIZE, dim=0)
                initial_yaw_rate_rep = initial_yaw_rate.repeat_interleave(GROUP_SIZE, dim=0)

                # Denoising is deterministic with respect to module state:
                # dropout is disabled for the rollout, while each candidate
                # still receives its own initial diffusion noise.
                model.eval()
                raw_model.fallback_encoder.eval()
                try:
                    gen_actions = raw_model.generate(
                        diffusion_sde=diffusion_sde,
                        encoder_hidden_states=enc_rep,
                        proprio=prop_rep,
                        attention_mask=mask_rep,
                        steps=6,
                    )
                finally:
                    model.train()
                    raw_model.fallback_encoder.eval()

                # Convert canonical actions to physical waypoints and retain
                # action channel 2 as heading (never velocity course).
                pred_wpt = normalized_velocity_to_physical_waypoints(
                    gen_actions, state_normalizer, dt.repeat_interleave(GROUP_SIZE), detach_window_size=3
                )
                physical_actions = _physical_policy_actions(gen_actions, state_normalizer)
                pred_traj_4d = torch.cat([pred_wpt, physical_actions[..., 2:4]], dim=-1)

                # -------------------------------------------------------------
                # 2. Safety & Goal Reward Evaluation
                # -------------------------------------------------------------
                raw_rewards = compute_maritime_rewards(
                    pred_trajectories=pred_traj_4d,
                    local_goals=local_goal_rep,
                    surrounding_agents=agents_rep,
                    agent_mask=agent_mask_rep,
                    agent_time_mask=agent_future_mask_rep,
                    static_map_lines=map_lines_rep,
                    static_map_mask=map_mask_rep,
                    static_map_point_mask=map_point_mask_rep,
                    dt=dt.repeat_interleave(GROUP_SIZE),
                    initial_velocity=initial_velocity_rep,
                    initial_heading=initial_heading_rep,
                    initial_yaw_rate=initial_yaw_rate_rep,
                )  # (B * G,)

                # Reshape to (B, G) for group-relative reward normalization
                rewards_2d = raw_rewards.reshape(B, GROUP_SIZE)

            # -------------------------------------------------------------
            # 3. RL Post-Training Step: Reward-Weighted Diffusion Loss
            # -------------------------------------------------------------
            action_with_noise, time_continuous, target_dict = diffusion_sde.sample(gen_actions)
            time_t = diffusion_sde.model_input_time(time_continuous)

            output = model(
                action_with_noise=action_with_noise,
                time=time_t,
                proprio=prop_rep,
                encoder_hidden_states=enc_rep,
                attention_mask=mask_rep,
            )

            # Compute Reward-Weighted Diffusion Loss (L_RL-hybrid)
            loss_rl = reward_weighted_diffusion_loss(
                pred=output.prediction.float(),
                target=target_dict["x_start"].float(),
                rewards=rewards_2d,
                beta=BETA,
                W=3,
                omega=0.1,
                state_normalizer=state_normalizer,
                dt=dt.repeat_interleave(GROUP_SIZE),
            )

            if not torch.isfinite(loss_rl):
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss_rl.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(raw_model)

            epoch_rl_loss += loss_rl.item()
            epoch_mean_reward += rewards_2d.mean().item()
            steps_count += 1

            if rank == 0 and step % 10 == 0:
                print(f"   [RL Epoch {epoch:02d}][Step {step:04d}/{len(loader)}] Loss: {loss_rl.item():.4f} | Mean Reward: {rewards_2d.mean().item():.3f} | Max Reward: {rewards_2d.max().item():.3f}")

        if rank == 0:
            avg_loss = epoch_rl_loss / max(steps_count, 1)
            avg_reward = epoch_mean_reward / max(steps_count, 1)
            print(f"🌟 Epoch {epoch:02d}/{EPOCHS} Finished | Avg RL Loss: {avg_loss:.4f} | Avg Reward: {avg_reward:.3f}")

        if epoch % 2 == 0 or epoch == EPOCHS:
            if is_distributed:
                dist.barrier()  # Synchronize all ranks before rank 0 saves checkpoint
            if rank == 0:
                os.makedirs(weight_dir, exist_ok=True)
                ckpt_save_path = os.path.join(weight_dir, f"checkpoint_epoch_{epoch}.pt")
                tmp_save_path = f"{ckpt_save_path}.tmp"
                try:
                    checkpoint_metadata, _ = _checkpoint_contract()
                    save_dict = {
                        "epoch": epoch,
                        # Keep online weights distinct from EMA weights.  No
                        # shadow swap is needed, so an exception cannot leave
                        # the optimizer attached to the wrong parameter set.
                        "model": _cpu_state_dict(raw_model.state_dict()),
                        "ema": _cpu_ema_state(ema),
                        "optimizer": optimizer.state_dict(),
                        "loss": avg_loss,
                        "reward": avg_reward,
                        "checkpoint_contract": checkpoint_metadata(),
                    }
                    torch.save(save_dict, tmp_save_path)
                    os.replace(tmp_save_path, ckpt_save_path)
                    print(f"💾 Saved RL Post-Trained Checkpoint to permanent storage: '{ckpt_save_path}'")
                except Exception as save_err:
                    print(f"⚠️ Error saving RL checkpoint at Epoch {epoch}: {save_err}")
            if is_distributed:
                dist.barrier()  # Synchronize all ranks after rank 0 finishes saving checkpoint


if __name__ == "__main__":
    main()
