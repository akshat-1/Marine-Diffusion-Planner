#!/usr/bin/env python3
"""
Diffusion Transformer Training for Trajectory Prediction (WITH WARMUP STAGES).
Aligned with official HDP-navsim DP-VLA base architecture and diffusion pipeline.

- Model: DpVlaModel (CustomDiT decoder + adaLN-zero blocks + CustomCrossAttention)
- Sampling: DiffusionSDE + NoiseScheduleVP + DPM_Solver
- Warmup Schedule: 5 Linear Warmup Epochs (1e-6 -> 5e-4), followed by Cosine Annealing to 1e-6
- Weights Storage: weights_warmup/
- Live Log: train_warmup_live.log
"""

import os
import sys
import time
import math
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

# Force unbuffered stdout/stderr streams
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_LIVE_LOG_PATH = os.path.join(SCRIPT_DIR, "train_warmup_live.log")

def live_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    msg = sep.join(map(str, args))
    timestamp = time.strftime("[%H:%M:%S]")
    line = f"{timestamp}[INFO] {msg}"
    
    sys.stdout.write(line + end)
    sys.stdout.flush()
    try:
        with open(TRAIN_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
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

file_handler = UnbufferedFileHandler(TRAIN_LIVE_LOG_PATH, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(file_handler)
if not any(isinstance(h, logging.StreamHandler) and h.stream == sys.stdout for h in root_logger.handlers):
    root_logger.addHandler(console_handler)

log = logging.getLogger("train_diffusion_warmup")

from preparedataset import AISScenarioDataset
from model import (
    DpVlaConfig,
    DpVlaModel,
    DiffusionSDE,
    NoiseScheduleVP,
    TimeSampler,
)
from utils import (
    ExponentialMovingAverage,
    apply_maritime_augmentations,
    ZScoreNormalizer,
    normalize_xy,
    normalized_velocity_to_physical_waypoints,
    physical_waypoint_loss,
)
from checkpoint_contract import checkpoint_metadata, validate_checkpoint
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def build_loader(scenario_dir, batch_size=32, obs_frames=15, pred_frames=15,
                 max_agents=10, max_polylines=20, num_workers=4, is_distributed=False,
                 use_stratified_sampling=True, wait_if_empty=True, existing_dataset=None):
    if existing_dataset is not None:
        dataset = existing_dataset
    else:
        dataset = AISScenarioDataset(
            scenario_dir=scenario_dir,
            obs_frames=obs_frames,
            pred_frames=pred_frames,
            max_agents=max_agents,
            max_polylines=max_polylines,
        )
    if wait_if_empty:
        import time
        first_log = True
        while len(dataset) == 0:
            if first_log:
                print(f"⏳ Waiting for initial CommonOcean XML scenario files in '{scenario_dir}'...")
                first_log = False
            time.sleep(10)
            dataset.refresh()

    if is_distributed:
        sampler = DistributedSampler(dataset)
    elif use_stratified_sampling and len(dataset) > 0:
        weights = []
        for item in dataset.index_map:
            cat = item.get('category', 'coastal')
            if cat == 'opensea':
                weights.append(2.0)   # Upweight rare open-sea scenarios
            elif cat == 'congested':
                weights.append(1.0)   # Standard weight for port scenarios
            else:
                weights.append(1.2)   # Coastal transit
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    else:
        sampler = None

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(len(dataset) >= batch_size),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader, sampler


def _dataset_snapshot(dataset):
    return {
        "scenario_files": list(dataset.scenario_files),
        "index_map": list(dataset.index_map),
    }


def _synchronize_dataset_snapshot(dataset, rank, is_distributed):
    """Make every rank use rank 0's manifest and index map for this epoch."""
    local_snapshot = _dataset_snapshot(dataset)
    if not is_distributed:
        return False
    payload = [local_snapshot if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    shared_snapshot = payload[0]
    dataset.scenario_files = list(shared_snapshot["scenario_files"])
    dataset.index_map = list(shared_snapshot["index_map"])
    return True


def _all_ranks_finite(value, device, is_distributed):
    flag = torch.tensor(1 if bool(value) else 0, device=device, dtype=torch.int32)
    if is_distributed:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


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

    parser = argparse.ArgumentParser(description="Train Maritime Diffusion Planner Model (WITH WARMUP)")
    parser.add_argument("--scenario-dir", type=str, default=default_scenario_dir, help="Directory containing CommonOcean XML scenario files")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per process")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Number of linear warmup epochs")
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Explicitly allow loading a legacy mathematical-contract checkpoint for fine-tuning",
    )
    args = parser.parse_args()

    SCENARIO_DIR = args.scenario_dir
    OBS_FRAMES = 15
    PRED_FRAMES = 15
    MAX_AGENTS = 10
    MAX_POLYLINES = 20
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    WARMUP_EPOCHS = args.warmup_epochs

    # DDP & CPU Cluster Configuration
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

    # 1. Build Data Pipeline
    dataset, loader, sampler = build_loader(
        SCENARIO_DIR,
        batch_size=BATCH_SIZE,
        obs_frames=OBS_FRAMES,
        pred_frames=PRED_FRAMES,
        max_agents=MAX_AGENTS,
        max_polylines=MAX_POLYLINES,
        is_distributed=is_distributed,
    )
    if is_distributed and _synchronize_dataset_snapshot(dataset, rank, is_distributed):
        _, loader, sampler = build_loader(
            SCENARIO_DIR,
            batch_size=BATCH_SIZE,
            obs_frames=OBS_FRAMES,
            pred_frames=PRED_FRAMES,
            max_agents=MAX_AGENTS,
            max_polylines=MAX_POLYLINES,
            is_distributed=is_distributed,
            wait_if_empty=False,
            existing_dataset=dataset,
        )

    # 2. Build Model & Diffusion SDE (matching official HDP / DP-VLA config)
    config = DpVlaConfig(
        with_encoder=False,      # Using lightweight context encoder for ego+agents+map
        hidden_size=512,
        depth=6,
        num_heads=8,
        num_actions=PRED_FRAMES,
        dim_action=4,
        dim_y=12,
        model_type="x_start",    # HDP Paper: tau0-prediction (x_start) with tau0-loss
        kinematic_type="diff",   # Velocity-based trajectory representation
    )

    model = DpVlaModel(config).to(device)

    if is_distributed:
        if device.type == "cuda":
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        else:
            model = DDP(model)

    raw_model = model.module if is_distributed else model
    ema = ExponentialMovingAverage(raw_model, decay=0.999)

    # Feature Z-Score Normalizers (7D state context; no force channels)
    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
    ).to(device)
    map_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0],
        std=[2000.0, 2000.0],
    ).to(device)

    # Official VP SDE & Noise Schedule setup
    alphas_cumprod = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * 3.141592653589793 * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999)

    sde = NoiseScheduleVP(schedule="discrete", betas=betas)
    time_sampler = TimeSampler(sample_method="uniform", eps=1e-3)
    diffusion_sde = DiffusionSDE(
        sde=sde,
        time_sampler=time_sampler,
        sample_order=2,
        sample_skip_type="time_uniform",
        sample_method="multistep",
        denoise_to_zero=False,
    )

    # 3. Optimizer & AMP Scaler
    BASE_LR = 5e-4
    MIN_LR = 1e-6
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MIN_LR,
        weight_decay=0.01,
    )

    use_amp = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    if rank == 0:
        print("=========================================================================")
        print("🚀 DDP TRAINING WITH 5-EPOCH WARMUP INITIALIZATION SUMMARY")
        print(f"   Distributed Mode:        {is_distributed} (Backend: {backend if is_distributed else 'N/A'})")
        print(f"   World Size (Total GPUs): {world_size}")
        print(f"   Warmup Schedule:         {WARMUP_EPOCHS} Warmup Epochs ({MIN_LR:.1e} -> {BASE_LR:.1e})")
        print(f"   Total Training Samples:  {len(dataset)}")
        print(f"   Batch Size per GPU:      {BATCH_SIZE}")
        print(f"   Effective Global Batch:  {BATCH_SIZE * world_size}")
        print(f"   Batches (Steps) / Epoch: {len(loader)}")
        print(f"   Model Parameters:        {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"   Kinematic type: {config.kinematic_type}, Model type: {config.model_type}, AMP: {use_amp} ({amp_dtype})")
        print(f"   Weights Directory:       weights_warmup/")
        print("=========================================================================")

    node_host = os.environ.get("HOSTNAME") or os.uname().nodename
    print(f"⚡ [Rank {rank}/{world_size} | Local GPU {local_rank} on {node_host}] DDP Process Active")

    # Auto-detect latest saved valid checkpoint in weights_warmup/ directory
    weight_dir = os.path.join(SCRIPT_DIR, "weights_warmup")
    os.makedirs(weight_dir, exist_ok=True)
    checkpoint_path = None
    latest_epoch = -1
    if os.path.exists(weight_dir):
        import glob, re
        for ckpt_file in sorted(glob.glob(os.path.join(weight_dir, "checkpoint_epoch_*.pt"))):
            m = re.search(r'checkpoint_epoch_(\d+)\.pt$', ckpt_file)
            if m:
                ep = int(m.group(1))
                if ep > latest_epoch:
                    latest_epoch = ep
                    checkpoint_path = ckpt_file

    start_epoch = 0

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading latest warmup checkpoint from '{checkpoint_path}'...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        except Exception as ckpt_err:
            print(f"⚠️ Notice reading checkpoint '{checkpoint_path}': {ckpt_err}. Starting training from scratch.")
            checkpoint = None
        if checkpoint is not None:
            validate_checkpoint(checkpoint, allow_legacy=args.allow_legacy_checkpoint)
            try:
                has_nan = any(torch.isnan(p).any() for p in checkpoint["model"].values() if isinstance(p, torch.Tensor))
                if has_nan or checkpoint.get("loss") == "nan" or (isinstance(checkpoint.get("loss"), float) and not torch.isfinite(torch.tensor(checkpoint["loss"]))):
                    print(f"⚠️ Notice: Checkpoint '{checkpoint_path}' contains NaN weights/loss. Discarding corrupted checkpoint and starting fresh.")
                    start_epoch = 0
                else:
                    raw_model.load_state_dict(checkpoint["model"], strict=False)
                    if "ema" in checkpoint:
                        ema.load_state_dict(checkpoint["ema"])
                    if "optimizer" in checkpoint:
                        try:
                            optimizer.load_state_dict(checkpoint["optimizer"])
                        except Exception:
                            pass
                    start_epoch = checkpoint.get("epoch", 0)
                    previous_loss = checkpoint.get("loss", "Unknown")
                    print(f"Resuming warmup training from epoch {start_epoch} with previous loss: {previous_loss}")
            except Exception as ckpt_err:
                print(f"⚠️ Notice reading checkpoint '{checkpoint_path}': {ckpt_err}. Starting training from scratch.")
                start_epoch = 0
    else:
        print("No valid warmup checkpoint found. Starting warmup training from scratch (Epoch 0).")

    # 4. Learning Rate Schedule with Warmup
    def get_lr_factor(epoch):
        if epoch < WARMUP_EPOCHS:
            target_lr = MIN_LR + (BASE_LR - MIN_LR) * epoch / float(max(1, WARMUP_EPOCHS))
        else:
            progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            target_lr = MIN_LR + (BASE_LR - MIN_LR) * cosine_decay
        return target_lr / MIN_LR

    for param_group in optimizer.param_groups:
        param_group.setdefault("initial_lr", MIN_LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=get_lr_factor,
        last_epoch=start_epoch - 1 if start_epoch > 0 else -1
    )

    for epoch in range(start_epoch, EPOCHS):
        if is_distributed:
            if rank == 0 and hasattr(dataset, "refresh"):
                dataset.refresh()
            dataset_changed = _synchronize_dataset_snapshot(dataset, rank, is_distributed)
        else:
            dataset_changed = bool(hasattr(dataset, "refresh") and dataset.refresh())
        if dataset_changed:
            _, loader, sampler = build_loader(
                SCENARIO_DIR,
                batch_size=BATCH_SIZE,
                obs_frames=OBS_FRAMES,
                pred_frames=PRED_FRAMES,
                max_agents=MAX_AGENTS,
                max_polylines=MAX_POLYLINES,
                is_distributed=is_distributed,
                wait_if_empty=False,
                existing_dataset=dataset,
            )
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0

        for step, raw_batch in enumerate(loader, 1):
            batch = apply_maritime_augmentations(raw_batch) if model.training else raw_batch

            ego_target_phys = batch["ego_target"].to(device, non_blocking=True)
            target_wpt_phys = ego_target_phys[:, :, :2]
            local_goal_phys = batch.get("local_goal", ego_target_phys[:, -1, :2]).to(device, non_blocking=True)
            dt = batch.get("dt")
            if dt is None:
                dt = torch.full((ego_target_phys.shape[0],), 10.0, device=device)
            else:
                dt = dt.to(device, non_blocking=True).float()

            # Apply Z-score Normalization (HDP Paper specification)
            ego_hist = state_normalizer.normalize(batch["ego_history"].to(device, non_blocking=True))
            target_full = state_normalizer.normalize(batch["ego_target"].to(device, non_blocking=True))
            agents = state_normalizer.normalize(batch["agents_history"].to(device, non_blocking=True))
            map_lines = map_normalizer.normalize(batch["map_lines"].to(device, non_blocking=True))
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
            )
            if not _all_ranks_finite(finite_inputs, device, is_distributed):
                continue

            model_actions = target_full[:, :, 2:6]   # Velocity actions [vx, vy, theta, yaw_rate]
            goal_norm = normalize_xy(local_goal_phys, state_normalizer)

            # Sample noise and timesteps via official DiffusionSDE
            action_with_noise, t_continuous, target_dict = diffusion_sde.sample(model_actions)
            t = diffusion_sde.model_input_time(t_continuous)

            # Construct proprioception conditioning
            dim_state = ego_hist.shape[-1]
            proprio = torch.cat([
                ego_hist[:, -1, :],
                torch.zeros((ego_hist.shape[0], max(0, config.dim_y - dim_state)), device=device)
            ], dim=-1)[:, :config.dim_y]

            # Encode context with Local Goal Injection
            enc_out = raw_model.fallback_encoder(
                ego_hist, agents, map_lines, agent_mask, map_mask,
                goal=goal_norm, map_point_mask=map_point_mask,
            )

            # Predict x_start directly with mixed precision
            with torch.amp.autocast(device_type, enabled=use_amp, dtype=amp_dtype):
                output = model(
                    action_with_noise=action_with_noise,
                    time=t,
                    proprio=proprio,
                    encoder_hidden_states=enc_out.last_hidden_state,
                    attention_mask=enc_out.attention_mask,
                )

                # 1. Supervised tau0 diffusion loss on velocity representation (HDP Paper Eq. 3)
                loss_vel = F.mse_loss(output.prediction.float(), target_dict["x_start"].float())

                # 2. Hybrid waypoint loss & Tri-Partite Goal Endpoint Loss (HDP Paper Eq. 3, 4 & Goal Anchoring)
                if config.kinematic_type == "diff":
                    pred_wpt_phys = normalized_velocity_to_physical_waypoints(
                        output.prediction.float(), state_normalizer, dt, detach_window_size=3
                    )
                    loss_wpt = physical_waypoint_loss(
                        pred_wpt_phys, target_wpt_phys.float(), scale=100.0
                    )

                    # 3. Anchor Destination Penalty (MSE loss on predicted 15th-frame endpoint vs true local goal)
                    pred_endpoint = pred_wpt_phys[:, -1, :2]
                    loss_goal = physical_waypoint_loss(
                        pred_endpoint, local_goal_phys.float(), scale=100.0
                    )

                    loss = loss_vel + 0.1 * loss_wpt + 1.0 * loss_goal
                else:
                    loss = loss_vel

            if not _all_ranks_finite(torch.isfinite(loss), device, is_distributed):
                print(f"⚠️ Non-finite loss ({loss.item()}) detected at Warmup Epoch {epoch + 1}, Step {step}. Skipping step.")
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            ema.update(raw_model)

            epoch_loss += loss.item()
            if (step % 10 == 0 or step == len(loader)) and rank == 0:
                print(f"⚡ [Warmup 4-GPU Cluster] Epoch {epoch + 1}/{EPOCHS} | Step {step}/{len(loader)} | step_loss={loss.item():.6f} | avg_loss={epoch_loss/step:.6f} | lr={scheduler.get_last_lr()[0]:.6e}")

        avg_loss = epoch_loss / max(len(loader), 1)
        scheduler.step()
        if rank == 0:
            log.info(f"Warmup Epoch {epoch + 1}/{EPOCHS} | loss={avg_loss:.6f} | lr={scheduler.get_last_lr()[0]:.6e}")

        if (epoch + 1) % 10 == 0 and rank == 0:
            os.makedirs(weight_dir, exist_ok=True)
            checkpoint_path = os.path.join(weight_dir, f"checkpoint_epoch_{epoch + 1}.pt")
            torch.save({
                "epoch": epoch + 1,
                "model": raw_model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss": avg_loss,
                "checkpoint_contract": checkpoint_metadata(),
            }, checkpoint_path)
            log.info(f"💾 Saved warmup model checkpoint to permanent storage: {checkpoint_path}")

    log.info("🎉 Diffusion Transformer Training with Warmup Complete!")


if __name__ == "__main__":
    main()
