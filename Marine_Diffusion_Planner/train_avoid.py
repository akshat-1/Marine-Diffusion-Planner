#!/usr/bin/env python3
"""
Training script for Goal-Conditioned Maritime Diffusion Planner with IC-RCDL Obstacle Avoidance.

This script trains the DpVlaModel to predict vessel trajectories while incorporating
the Imitation-Consistent Relative Clearance Deficit (IC-RCDL) loss for obstacle avoidance.

This is the main training script to be used on a GPU cluster for obstacle avoidance training.
"""

import os
import sys
import time
import math
import glob
import re
import logging
import pickle
import traceback
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# Force unbuffered stdout/stderr streams
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_LIVE_LOG_PATH = os.environ.get(
    "TRAIN_LIVE_LOG", os.path.join(SCRIPT_DIR, "train_avoid_live.log")
)

# The avoidance trainer intentionally uses the isolated legacy runtime copied
# from Diffusion(1).  train_goal.py does not add this directory to sys.path and
# therefore continues to use the current 7D model/dataset contract.
LEGACY_RUNTIME_DIR = os.path.join(SCRIPT_DIR, "legacy_avoidance")
if not os.path.isdir(LEGACY_RUNTIME_DIR):
    raise RuntimeError(
        "Legacy avoidance runtime is missing. Expected the isolated "
        f"Diffusion(1) dependency tree at {LEGACY_RUNTIME_DIR!r}."
    )
sys.path.insert(0, LEGACY_RUNTIME_DIR)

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


def _live_excepthook(exc_type, exc_value, exc_traceback):
    """Persist uncaught rank failures in the same log used for progress."""
    try:
        with open(TRAIN_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write("[UNCAUGHT EXCEPTION]\n")
            traceback.print_exception(exc_type, exc_value, exc_traceback, file=f)
            f.flush()
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = _live_excepthook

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

log = logging.getLogger("train_avoid")

from legacy_preparedataset import AISScenarioDataset
from legacy_model import (
    DpVlaConfig,
    DpVlaModel,
    DiffusionSDE,
    NoiseScheduleVP,
    TimeSampler,
)
from legacy_utils import (
    detached_integral,
    ExponentialMovingAverage,
    apply_maritime_augmentations,
    ZScoreNormalizer,
)
from geometry_losses import compute_ic_rcdl_obstacle_loss, physical_waypoint_loss
import torch.distributed as dist


def normalize_xy(xy: torch.Tensor, state_normalizer) -> torch.Tensor:
    """Normalize a physical local goal using the legacy state contract."""
    mean = state_normalizer.mean[:2].to(device=xy.device, dtype=xy.dtype)
    std = state_normalizer.std[:2].to(device=xy.device, dtype=xy.dtype)
    return (xy - mean) / (std + float(getattr(state_normalizer, "eps", 1e-6)))


def normalized_velocity_to_physical_waypoints(
    actions: torch.Tensor,
    state_normalizer,
    dt,
    detach_window_size: int = 3,
) -> torch.Tensor:
    """Use legacy 10D statistics while keeping obstacle geometry in metres."""
    velocity = actions[..., :2].float()
    mean = state_normalizer.mean[2:4].to(device=velocity.device, dtype=velocity.dtype)
    std = state_normalizer.std[2:4].to(device=velocity.device, dtype=velocity.dtype)
    physical_velocity = velocity * (std + float(getattr(state_normalizer, "eps", 1e-6))) + mean
    integrated = detached_integral(physical_velocity, detach_window_size=detach_window_size)
    dt_tensor = torch.as_tensor(dt, device=velocity.device, dtype=velocity.dtype)
    if dt_tensor.ndim == 0:
        return integrated * dt_tensor
    if dt_tensor.ndim != 1 or dt_tensor.numel() not in (1, velocity.shape[0]):
        raise ValueError("dt must be a scalar or one value per batch item")
    if dt_tensor.numel() == 1:
        return integrated * dt_tensor.reshape(())
    return integrated * dt_tensor.reshape(-1, 1, 1)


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


def _dataset_from_snapshot(snapshot, scenario_dir, obs_frames, pred_frames,
                           max_agents, max_polylines):
    """Recreate a dataset without making every DDP rank scan Lustre XMLs."""
    dataset = AISScenarioDataset.__new__(AISScenarioDataset)
    Dataset.__init__(dataset)
    dataset.scenario_dir = os.path.abspath(os.path.expanduser(str(scenario_dir)))
    dataset.obs_frames = int(obs_frames)
    dataset.pred_frames = int(pred_frames)
    dataset.window_size = dataset.obs_frames + dataset.pred_frames
    dataset.max_agents = int(max_agents)
    dataset.max_polylines = int(max_polylines)
    dataset.max_scenarios = None
    dataset.cache_file = None
    dataset.cache_key = None
    dataset.scenario_files = list(snapshot["scenario_files"])
    dataset.index_map = list(snapshot["index_map"])
    return dataset


def _broadcast_dataset_snapshot(snapshot, rank, device):
    """Broadcast a pickled manifest without requiring NumPy."""
    if rank == 0:
        serialized = pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL)
        size = torch.tensor([len(serialized)], dtype=torch.long, device=device)
    else:
        serialized = None
        size = torch.empty(1, dtype=torch.long, device=device)
    dist.broadcast(size, src=0)
    if rank == 0:
        payload = torch.frombuffer(
            bytearray(serialized), dtype=torch.uint8
        ).clone().to(device=device)
    else:
        payload = torch.empty(int(size.item()), dtype=torch.uint8, device=device)
    dist.broadcast(payload, src=0)
    if rank == 0:
        return snapshot
    payload_cpu = payload.cpu().contiguous()
    return pickle.loads(bytes(payload_cpu.untyped_storage())[: int(size.item())])


def _synchronize_dataset_snapshot(dataset, rank, is_distributed, device):
    """Make every rank use rank 0's manifest and index map for this epoch."""
    local_snapshot = _dataset_snapshot(dataset)
    if not is_distributed:
        return False
    shared_snapshot = _broadcast_dataset_snapshot(local_snapshot, rank, device)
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

    parser = argparse.ArgumentParser(description="Train Goal-Conditioned Maritime Diffusion Planner Model")
    parser.add_argument("--scenario-dir", type=str, default=None, help="Directory containing CommonOcean XML scenario files")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per process")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Number of linear warmup epochs")
    parser.add_argument("--lr", type=float, default=5e-4, help="Base learning rate")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Minimum learning rate")
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Load model/EMA weights but discard checkpoint optimizer state and restart its schedule safely",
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
    LR = args.lr
    base_lr = LR
    min_lr = args.min_lr

    # DDP & CPU Cluster Configuration
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if is_distributed:
        live_print(
            f"[Avoid] DDP INIT BEGIN rank={rank}/{world_size} "
            f"local_rank={local_rank}"
        )
        backend = "gloo" if not torch.cuda.is_available() else "nccl"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        live_print(f"[Avoid] DDP INIT COMPLETE rank={rank} backend={backend}")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Build Data Pipeline. The compatible index cache is cheap to load on
    # each rank; avoid broadcasting a million-entry Python object through
    # NCCL, which is especially expensive when NumPy is unavailable.
    if rank == 0:
        live_print(f"[Avoid] DATASET BUILD BEGIN path={SCENARIO_DIR}")
    dataset, _, _ = build_loader(
        SCENARIO_DIR,
        batch_size=BATCH_SIZE,
        obs_frames=OBS_FRAMES,
        pred_frames=PRED_FRAMES,
        max_agents=MAX_AGENTS,
        max_polylines=MAX_POLYLINES,
        is_distributed=False,
        use_stratified_sampling=False,
    )
    if rank == 0:
        live_print(
            f"[Avoid] DATASET BUILD COMPLETE samples={len(dataset)} "
            f"index_entries={len(dataset.index_map)}"
        )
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

    # 2. Build Model & Diffusion SDE
    config = DpVlaConfig(
        with_encoder=False,      # Using lightweight context encoder for ego+agents+map
        hidden_size=512,
        depth=6,
        num_heads=8,
        num_actions=PRED_FRAMES,
        dim_action=4,
        dim_y=12,
        dim_goal=2,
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

    # Legacy Diffusion(1) feature contract: 10D state vectors with the
    # hydrodynamic force-residual channels expected by the legacy model.
    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 1.0, 1.0, 0.5, 0.5],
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

    # 3. Optimizer & AMP Scaler with IC-RCDL weight
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=min_lr,
        weight_decay=0.01,
    )

    use_amp = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    if rank == 0:
        print("=========================================================================")
        print("🚀 DDP TRAINING WITH IC-RCDL OBSTACLE AVOIDANCE")
        print(f"   Distributed Mode:        {is_distributed} (Backend: {backend if is_distributed else 'N/A'})")
        print(f"   World Size (Total GPUs): {world_size}")
        print(f"   Warmup Schedule:         {WARMUP_EPOCHS} Warmup Epochs ({min_lr:.1e} -> {base_lr:.1e})")
        print(f"   Total Training Samples:  {len(dataset)}")
        print(f"   Batch Size per GPU:      {BATCH_SIZE}")
        print(f"   Effective Global Batch:  {BATCH_SIZE * world_size}")
        print(f"   Batches (Steps) / Epoch: {len(loader)}")
        print(f"   Model Parameters:        {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"   Loss: Diffusion + IC-RCDL (0.5 weight)")
        print(f"   Legacy Runtime:          {LEGACY_RUNTIME_DIR}")
        print(f"   Live Log:                {TRAIN_LIVE_LOG_PATH}")
        print("=========================================================================")

    if rank == 0:
        live_print(
            f"[Avoid] RUN START job={os.environ.get('PBS_JOBID', 'local')} "
            f"pid={os.getpid()} log={TRAIN_LIVE_LOG_PATH}"
        )

    # Set weights_avoid in main directory
    scratch_weight_dir = os.path.expanduser("~/scratch/weights_avoid")
    local_weight_dir = os.path.join(SCRIPT_DIR, "weights_avoid")
    weight_dir = local_weight_dir
    os.makedirs(weight_dir, exist_ok=True)
    checkpoint_path = None
    latest_epoch = -1
    search_dirs = [local_weight_dir, scratch_weight_dir]
    for d in search_dirs:
        if os.path.exists(d):
            for ckpt_file in sorted(glob.glob(os.path.join(d, "checkpoint_epoch_*.pt"))):
                m = re.search(r'checkpoint_epoch_(\d+)\.pt$', ckpt_file)
                if m:
                    ep = int(m.group(1))
                    if ep > latest_epoch:
                        latest_epoch = ep
                        checkpoint_path = ckpt_file

    start_epoch = 0

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading latest checkpoint from '{checkpoint_path}'...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        except Exception as ckpt_err:
            print(f"⚠️ Notice reading checkpoint '{checkpoint_path}': {ckpt_err}. Starting from fresh.")
            checkpoint = None
        if checkpoint is not None:
            try:
                has_nan = any(torch.isnan(p).any() for p in checkpoint["model"].values() if isinstance(p, torch.Tensor))
                if has_nan or checkpoint.get("loss") == "nan" or (isinstance(checkpoint.get("loss"), float) and not torch.isfinite(torch.tensor(checkpoint["loss"]))):
                    print(f"⚠️ Notice: Checkpoint '{checkpoint_path}' contains NaN weights/loss. Discarding corrupted checkpoint and starting fresh.")
                    start_epoch = 0
                else:
                    raw_model.load_state_dict(checkpoint["model"], strict=False)
                    if "ema" in checkpoint:
                        ema.load_state_dict(checkpoint["ema"])
                    if "optimizer" in checkpoint and not args.reset_optimizer:
                        try:
                            optimizer.load_state_dict(checkpoint["optimizer"])
                        except Exception:
                            pass
                    start_epoch = checkpoint.get("epoch", 0)
                    previous_loss = checkpoint.get("loss", "Unknown")
                    print(f"Resuming training from epoch {start_epoch} with previous loss: {previous_loss}")
                    if args.reset_optimizer:
                        print("Resetting checkpoint optimizer state; using the corrected learning-rate schedule.")
            except Exception as ckpt_err:
                print(f"⚠️ Notice reading checkpoint '{checkpoint_path}': {ckpt_err}. Starting from fresh.")
                start_epoch = 0
    else:
        print("No valid checkpoint found. Starting training from scratch (Epoch 0).")

    # 4. Learning Rate Schedule with Warmup
    def get_lr_factor(epoch):
        if epoch < WARMUP_EPOCHS:
            target_lr = min_lr + (base_lr - min_lr) * epoch / float(max(1, WARMUP_EPOCHS))
        else:
            progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            target_lr = min_lr + (base_lr - min_lr) * cosine_decay
        return target_lr / min_lr

    for param_group in optimizer.param_groups:
        param_group.setdefault("initial_lr", min_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=get_lr_factor,
        last_epoch=start_epoch - 1 if start_epoch > 0 else -1
    )

    for epoch in range(start_epoch, EPOCHS):
        if is_distributed:
            added_count = (
                dataset.refresh()
                if rank == 0 and hasattr(dataset, "refresh")
                else 0
            )
            added_tensor = torch.tensor([added_count], dtype=torch.int64, device=device)
            dist.broadcast(added_tensor, src=0)
            dataset_changed = bool(added_tensor.item())
            if dataset_changed and rank != 0:
                dataset = AISScenarioDataset(
                    scenario_dir=SCENARIO_DIR,
                    obs_frames=OBS_FRAMES,
                    pred_frames=PRED_FRAMES,
                    max_agents=MAX_AGENTS,
                    max_polylines=MAX_POLYLINES,
                )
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
        if rank == 0:
            live_print(
                f"[Avoid] BEGIN epoch {epoch + 1}/{EPOCHS} "
                f"with {len(loader)} batches"
            )

        for step, raw_batch in enumerate(loader, 1):
            batch = apply_maritime_augmentations(raw_batch) if model.training else raw_batch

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

            # Apply Z-score Normalization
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
            if not _all_ranks_finite(finite_inputs, device, is_distributed):
                continue

            model_actions = target_full[:, :, 2:6]   # Velocity actions [vx, vy, theta, yaw_rate]
            goal_norm = normalize_xy(local_goal_phys, state_normalizer)

            # The isolated Diffusion(1) SDE returns the decoder timestep in
            # the legacy sample tuple; do not call the current schedule bridge.
            action_with_noise, t, target_dict = diffusion_sde.sample(model_actions)

            # Construct proprioception conditioning
            dim_state = ego_hist.shape[-1]
            proprio = torch.cat([
                ego_hist[:, -1, :],
                torch.zeros((ego_hist.shape[0], max(0, config.dim_y - dim_state)), device=device)
            ], dim=-1)[:, :config.dim_y]

            # Encode context with Local Goal Injection
            # The legacy scene encoder has no map_point_mask parameter.  The
            # legacy dataset uses whole-polyline map masks instead.
            enc_out = raw_model.fallback_encoder(
                ego_hist, agents, map_lines, agent_mask, map_mask,
                goal=goal_norm,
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

                # 2. Hybrid waypoint loss
                if config.kinematic_type == "diff":
                    pred_wpt_phys = normalized_velocity_to_physical_waypoints(
                        output.prediction.float(), state_normalizer, dt, detach_window_size=3
                    )
                    loss_wpt = physical_waypoint_loss(
                        pred_wpt_phys, target_wpt_phys.float(), scale=100.0
                    )

                    # Anchor the physical horizon endpoint to the full target
                    # endpoint, using the same 100m residual scale as waypoints.
                    pred_endpoint = pred_wpt_phys[:, -1, :2]
                    loss_goal = physical_waypoint_loss(
                        pred_endpoint, local_goal_phys.float(), scale=100.0
                    )

                    # 3. IC-RCDL Obstacle Avoidance Loss
                    # Penalizes only when predicted waypoints stray closer to land
                     # than the ground-truth AIS path by more than four ego lengths.
                    loss_obs = compute_ic_rcdl_obstacle_loss(
                        pred_wpt_phys, target_wpt_phys.float(), map_lines_phys, map_mask,
                         map_point_mask=map_point_mask, ship_length_m=ego_length,
                         boundary_factor=4.0
                    ) / 10000.0

                    # Total loss with weighted obstacle avoidance
                    loss = loss_vel + 0.1 * loss_wpt + 1.0 * loss_goal + 0.5 * loss_obs
                else:
                    loss = loss_vel

            if not _all_ranks_finite(torch.isfinite(loss), device, is_distributed):
                print(f"⚠️ Non-finite loss ({loss.item()}) detected at Epoch {epoch + 1}, Step {step}. Skipping step.")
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
                print(f"⚡ [Avoid] Epoch {epoch + 1}/{EPOCHS} | Step {step}/{len(loader)} | step_loss={loss.item():.6f} | avg_loss={epoch_loss/step:.6f} | lr={scheduler.get_last_lr()[0]:.6e}")

        avg_loss = epoch_loss / max(len(loader), 1)
        scheduler.step()
        if rank == 0:
            live_print(
                f"Avoid Epoch {epoch + 1}/{EPOCHS} | "
                f"loss={avg_loss:.6f} | lr={scheduler.get_last_lr()[0]:.6e}"
            )

        # Save checkpoint after EVERY epoch to ensure no walltime loss,
        # but delete previous epoch checkpoint only AFTER the new checkpoint is fully verified
        if is_distributed:
            dist.barrier()  # Synchronize all DDP ranks before rank 0 saves checkpoint
        if rank == 0:
            os.makedirs(weight_dir, exist_ok=True)
            checkpoint_path = os.path.join(weight_dir, f"checkpoint_epoch_{epoch + 1}.pt")
            tmp_checkpoint_path = f"{checkpoint_path}.tmp"
            try:
                save_dict = {
                    "epoch": epoch + 1,
                    "model": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in raw_model.state_dict().items()},
                    "ema": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in ema.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "loss": avg_loss,
                        "legacy_runtime": {
                            "source": "Diffusion(1)",
                            "context_dim": 10,
                            "model_namespace": "legacy_model",
                            "dataset_module": "legacy_preparedataset",
                            "utils_namespace": "legacy_utils",
                        },
                }
                torch.save(save_dict, tmp_checkpoint_path)
                os.replace(tmp_checkpoint_path, checkpoint_path)
                live_print(f"💾 Saved IC-RCDL obstacle avoidance model checkpoint: {checkpoint_path}")

                # Verify new checkpoint is complete (>500MB) before deleting older epoch checkpoints
                if os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 500 * 1024 * 1024:
                    for old_ckpt in glob.glob(os.path.join(weight_dir, "checkpoint_epoch_*.pt")):
                        if old_ckpt != checkpoint_path:
                            m = re.search(r'checkpoint_epoch_(\d+)\.pt$', old_ckpt)
                            if m and int(m.group(1)) < (epoch + 1):
                                try:
                                    os.remove(old_ckpt)
                                    log.info(f"🧹 Cleaned previous checkpoint {os.path.basename(old_ckpt)} to maintain disk quota.")
                                except Exception as rm_err:
                                    log.warning(f"Could not remove old checkpoint {old_ckpt}: {rm_err}")
            except Exception as save_err:
                log.warning(f"⚠️ Error saving checkpoint at Epoch {epoch + 1}: {save_err}")
                if os.path.exists(tmp_checkpoint_path):
                    try:
                        os.remove(tmp_checkpoint_path)
                    except Exception:
                        pass
        if is_distributed:
            dist.barrier()  # Synchronize all DDP ranks after checkpoint save completes before starting next epoch

    live_print("🎉 Diffusion Transformer Training with IC-RCDL Obstacle Avoidance Complete!")


if __name__ == "__main__":
    main()
