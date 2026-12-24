#!/usr/bin/env python3
"""
 Diffusion Transformer Training with Goal Conditioning and cheap IC-RCDL avoidance supervision.
Aligned with official HDP-navsim DP-VLA base architecture and diffusion pipeline.

- Model: DpVlaModel (CustomDiT decoder + Goal Feature Proj MLP + CustomCrossAttention)
- Loss: Hybrid loss (Velocity + Integrated Waypoint + Goal Anchor + capped-map IC-RCDL)
- Warmup Schedule: 5 Linear Warmup Epochs (1e-6 -> 5e-4), followed by Cosine Annealing to 1e-6
- Weights Storage: weights_goal_<map_mode>/ (or --weight-dir)

avoid_fixed changes (see FIXES.md):
- --map-mode local_tiles (default): the encoder sees the coastline near the ship at ~15-60 m
  point spacing instead of one point per ~1.3 km (legacy ``ring`` mode kept for reproduction).
- --expert-filter exact (default): windows whose own expert trajectory enters hull-buffered land
  (exact polygons, the RL reward's buffer) or that start inside it get zero weight in the
  imitation terms, so the base model is no longer taught to cut through land.
- Checkpoints record ``map_mode``; RL (train_rl.py) and inference must use the same mode.
- Live Log: train_goal_cheap_live.log

This is the force-free 7D training path.  It intentionally uses the cheaper
relative clearance loss from ``train_avoid.py`` over the capped conditioning
map.  It does not load or evaluate uncapped static geometry or moving-ship
geometry for the obstacle loss.
"""

import os
import sys
import time
import math
import datetime
import logging
import pickle
import traceback
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if __package__ in (None, ""):
    # Keep direct-file execution compatible. Documented launchers use the
    # package module, and local code never becomes an ambiguous top-level import.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "avoid_fixed"

# Force unbuffered stdout/stderr streams
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_LIVE_LOG_PATH = os.environ.get(
    "TRAIN_LIVE_LOG", os.path.join(SCRIPT_DIR, "train_goal_cheap_live.log")
)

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

log = logging.getLogger("train_diffusion_goal")


def _checkpoint_value_to_cpu(value):
    """Recursively move checkpoint tensors to CPU without touching scalars.

    EMA state contains a floating-point ``decay`` field and a nested ``shadow``
    tensor dictionary.  A shallow ``value.cpu()`` conversion is therefore
    unsafe: it either fails on the scalar or leaves nested GPU tensors in the
    serialized object.  Recursing over the complete checkpoint structure keeps
    checkpoint saving safe for tensors, mappings, lists, tuples, and scalars.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _checkpoint_value_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_checkpoint_value_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_value_to_cpu(item) for item in value)
    return value


from .preparedataset import AISScenarioDataset, variable_size_collate
from .model import (
    DpVlaConfig,
    DpVlaModel,
    DiffusionSDE,
    NoiseScheduleVP,
    TimeSampler,
)
from .utils import (
    ExponentialMovingAverage,
    apply_maritime_augmentations,
    clamp_normalized_goal,
    ZScoreNormalizer,
    normalize_xy,
    normalized_velocity_to_physical_waypoints,
    compute_ic_rcdl_obstacle_loss,
    physical_waypoint_loss,
)
from .checkpoint_contract import checkpoint_metadata, validate_checkpoint, STATE_SIGNS, CHECKPOINT_CONTRACT_VERSION
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def build_loader(scenario_dir, batch_size=32, obs_frames=15, pred_frames=15,
                 max_agents=10, max_polylines=20, num_workers=int(os.environ.get("GOAL_NUM_WORKERS", "12")), is_distributed=False,
                 use_stratified_sampling=True, wait_if_empty=True, existing_dataset=None,
                 dataset_kwargs=None, mixed_frac=None, syn_weights=None, max_reuse=None, epoch_size=None,
                 real_weights=None):
    if existing_dataset is not None:
        dataset = existing_dataset
    else:
        dataset = AISScenarioDataset(
            scenario_dir=scenario_dir,
            obs_frames=obs_frames,
            pred_frames=pred_frames,
            max_agents=max_agents,
            max_polylines=max_polylines,
            **(dataset_kwargs or {}),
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

    if (mixed_frac is not None and hasattr(dataset, "n_syn")) or epoch_size:
        # MixedSampler also serves a real-only run with a fixed --epoch-size (n_syn=0: a fresh random
        # real subset each epoch), e.g. the real-only mid-training control.
        from .mixed_data import MixedSampler
        _ws = dist.get_world_size() if is_distributed else 1
        _rk = dist.get_rank() if is_distributed else 0
        if hasattr(dataset, "n_syn"):
            sampler = MixedSampler(dataset.n_real, dataset.n_syn, mixed_frac or 0.0, num_replicas=_ws, rank=_rk,
                                   seed=0, epoch_size=epoch_size or None, syn_weights=syn_weights,
                                   max_reuse=max_reuse, real_weights=real_weights)
        else:
            sampler = MixedSampler(len(dataset), 0, 0.0, num_replicas=_ws, rank=_rk, seed=0,
                                   epoch_size=epoch_size or None)
    elif is_distributed:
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
        collate_fn=variable_size_collate,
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
    """Broadcast a pickled manifest without requiring NumPy.

    ``dist.broadcast_object_list`` calls ``tensor.numpy()`` while decoding on
    this cluster.  NumPy cannot initialize there because ``libcblas.so.3`` is
    missing, so use raw uint8 tensors and Python's bytes/pickle APIs instead.
    """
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


def _init_from_checkpoint(path, which, raw_model, device, map_mode, allow_legacy):
    """Load another run's weights for mid-training.  Returns provenance for the checkpoint metadata."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--init-ckpt not found: {path}")
    ckpt = torch.load(path, map_location=device)
    validate_checkpoint(ckpt, allow_legacy=allow_legacy)
    src_mode = ckpt.get("map_mode") or "ring"
    if src_mode != map_mode:
        raise RuntimeError(f"--init-ckpt was trained with map_mode={src_mode!r}, this run uses {map_mode!r}")
    state = dict(ckpt["model"])
    if which == "ema":
        blob = ckpt.get("ema")
        if not (isinstance(blob, dict) and isinstance(blob.get("shadow"), dict)):
            raise RuntimeError(f"--init-weights ema: {path} has no EMA state")
        missing = [k for k, v in raw_model.named_parameters() if v.requires_grad and k not in blob["shadow"]]
        if missing:
            raise RuntimeError(f"EMA state of {path} misses parameters: {missing[:5]}")
        state.update(blob["shadow"])
    raw_model.load_state_dict(state, strict=True)
    has_nan = any(torch.isnan(p).any().item() for p in raw_model.parameters())
    if has_nan:
        raise RuntimeError(f"--init-ckpt {path} ({which}) contains NaN weights")
    return {"path": path, "weights": which, "epoch": ckpt.get("epoch"),
            "source_run_synthetic_frac": ckpt.get("synthetic_frac")}


def _checkpoint_candidates(dirs):
    """[(epoch, path)] of checkpoint_epoch_<n>.pt in ``dirs``: newest epoch first, one entry per real file."""
    import glob
    import re
    seen, out = set(), []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in glob.glob(os.path.join(d, "checkpoint_epoch_*.pt")):
            m = re.search(r"checkpoint_epoch_(\d+)\.pt$", f)
            real = os.path.realpath(f)
            if m and real not in seen:
                seen.add(real)
                out.append((int(m.group(1)), f))
    return sorted(out, key=lambda t: -t[0])


def _checkpoint_problem(checkpoint):
    """Why a loaded checkpoint cannot be resumed (NaN weights or a non-finite loss), or None."""
    if not isinstance(checkpoint, dict):
        return None                       # left to the contract check
    model = checkpoint.get("model")
    if isinstance(model, dict) and any(torch.isnan(p).any() for p in model.values() if isinstance(p, torch.Tensor)):
        return "NaN weights"
    loss = checkpoint.get("loss")
    if loss == "nan" or (isinstance(loss, float) and not math.isfinite(loss)):
        return f"non-finite loss {loss}"
    return None


def _newest_usable_checkpoint(candidates, load):
    """Load the newest candidate that reads and holds no NaN.  Returns (path, checkpoint, unusable) with
    unusable = [(path, reason)] for every newer file that was skipped; (None, None, unusable) if none is usable."""
    unusable = []
    for _epoch, path in candidates:
        print(f"Loading latest goal-conditioned checkpoint from '{path}'...")
        try:
            checkpoint = load(path)
        except Exception as err:
            unusable.append((path, f"unreadable: {err}"))
            continue
        why = _checkpoint_problem(checkpoint)
        if why:
            unusable.append((path, why))
            continue
        return path, checkpoint, unusable
    return None, None, unusable


def main():
    import argparse
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""  # no personal fallback
    default_scenario_dir = os.environ.get("SCENARIO_DIR")
    if not default_scenario_dir:
        for cand in [os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "generated_scenarios"), f"/scratch/{user}/generated_scenarios", "/scratch/generated_scenarios", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_saved", "generated_scenarios"), "data/all_scenerios"]:
            if os.path.exists(cand):
                default_scenario_dir = cand
                break
    if not default_scenario_dir:
        default_scenario_dir = os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "generated_scenarios")

    parser = argparse.ArgumentParser(
        description="Train the 7D goal-conditioned maritime planner with cheap IC-RCDL avoidance"
    )
    parser.add_argument("--scenario-dir", type=str, default=default_scenario_dir, help="Directory containing CommonOcean XML scenario files")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per process")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Number of linear warmup epochs")
    parser.add_argument(
        "--obstacle-loss-weight", type=float, default=0.5,
        help="Weight for the cheaper capped-map IC-RCDL obstacle loss",
    )
    parser.add_argument(
        "--obstacle-boundary-factor", type=float, default=4.0,
        help="Relative IC-RCDL safety margin as a multiple of ego length",
    )
    parser.add_argument(
        "--obstacle-loss-normalization", type=float, default=10000.0,
        help="Normalization applied to the IC-RCDL loss, matching train_avoid.py",
    )
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Explicitly allow loading a legacy mathematical-contract checkpoint for fine-tuning",
    )
    parser.add_argument(
        "--fresh-on-incompatible-checkpoint",
        action="store_true",
        help=(
            "Keep an incompatible checkpoint for inspection and start from epoch 0 "
            "instead of terminating; the incompatible weights are never loaded"
        ),
    )
    parser.add_argument(
        "--fresh-on-unusable-checkpoint",
        action="store_true",
        help=(
            "If every checkpoint in the weight dir is unreadable or holds NaN weights/loss, start again from "
            "epoch 0 (the pre-2026-12-24 behaviour) instead of stopping with an error"
        ),
    )
    parser.add_argument("--map-mode", choices=("ring", "local_tiles"), default="local_tiles",
                        help="Encoder map encoding (local_tiles = the fix; ring = legacy contract)")
    parser.add_argument("--map-crop-radius-m", type=float, default=2000.0)
    parser.add_argument("--map-tile-m", type=float, default=300.0)
    parser.add_argument("--synthetic-dir", type=str, default=None,
                        help="Second scenario dir of synthetic A*/APF windows (synth_apf_astar.py) mixed into training")
    parser.add_argument("--synthetic-weights", type=str, default="auto", choices=("auto", "none"),
                        help="auto = speed-matching importance weights when <synthetic-dir>/real_speeds.json exists "
                             "(written by diagnose_synth_distribution.py --dump-real-speeds); none = uniform")
    parser.add_argument("--synthetic-live", action="store_true",
                        help="re-scan --synthetic-dir at every epoch start (generation still running): new XMLs and "
                             "reference records join the pool; rank 0 scans and broadcasts so DDP ranks agree")
    parser.add_argument("--synthetic-max-reuse", type=float, default=2.0,
                        help="cap the synthetic fraction so a synthetic window is drawn at most this often per epoch "
                             "on average (matters while the pool is still small)")
    parser.add_argument("--synthetic-frac", type=float, default=0.15,
                        help="Fraction of every epoch drawn from --synthetic-dir (epoch size stays the real one)")
    parser.add_argument("--expert-filter", choices=("exact", "none"), default="exact",
                        help="exact: zero imitation weight for windows whose expert path enters "
                             "hull-buffered land (or starts inside it); none: legacy behaviour")
    parser.add_argument("--expert-filter-history", type=int, default=0,
                        help="1 (2026-12-20): --expert-filter exact also zero-weights windows whose recorded 15-frame "
                             "HISTORY crosses land (exact polygons; ~7%% of windows)")
    parser.add_argument("--expert-filter-margin-m", type=float, default=25.0,
                        help="Water margin of the hull buffer (same as the RL reward's --reward-land-margin-m)")
    parser.add_argument("--weight-dir", type=str, default=None,
                        help="Checkpoint directory (auto-resumes from it); default <package>/weights_goal_<map_mode>")
    # --- mid-training / continued training from another run's checkpoint -------------------------
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate (after warm-up)")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Warm-up start and cosine floor")
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Per-step linear warm-up over the first N optimiser steps of epoch 1 (on top of the "
                             "per-epoch schedule; use with --warmup-epochs 0 so epoch 1 is not spent at --min-lr)")
    parser.add_argument("--epoch-size", type=int, default=0,
                        help="Samples per epoch (0 = one pass over the real data).  Each epoch draws a fresh random "
                             "real subset (+ the synthetic fraction); the LR schedule and checkpoints are per epoch")
    parser.add_argument("--init-ckpt", type=str, default=None,
                        help="Initialise from this checkpoint when --weight-dir has none to resume (fresh optimiser, "
                             "fresh LR schedule, EMA restarted from the loaded weights).  Ignored once the run has "
                             "its own checkpoint, so resubmitting resumes normally")
    parser.add_argument("--init-weights", choices=("ema", "model"), default="ema",
                        help="Which weights of --init-ckpt to start from")
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="Also keep a slim (no optimiser) copy of every N-th epoch in --snapshot-dir; the rolling "
                             "checkpoint in --weight-dir keeps only the latest epoch")
    parser.add_argument("--snapshot-dir", type=str, default=None,
                        help="Where slim snapshots go (default: <real path of --weight-dir>_snapshots, i.e. on scratch)")
    args = parser.parse_args()
    if args.lr <= 0.0 or args.min_lr <= 0.0 or args.min_lr > args.lr:
        raise ValueError("need 0 < --min-lr <= --lr")
    if args.epoch_size < 0 or args.warmup_steps < 0 or args.snapshot_every < 0:
        raise ValueError("--epoch-size, --warmup-steps and --snapshot-every must be >= 0")

    SCENARIO_DIR = args.scenario_dir
    MAP_MODE = args.map_mode
    EXPERT_FILTER = args.expert_filter
    DATASET_KWARGS = {
        "map_mode": MAP_MODE,
        "map_crop_radius_m": float(args.map_crop_radius_m),
        "map_tile_m": float(args.map_tile_m),
        "expert_clear_check": EXPERT_FILTER == "exact",
        "expert_clear_margin_m": float(args.expert_filter_margin_m),
        "expert_history_check": EXPERT_FILTER == "exact" and bool(args.expert_filter_history),
    }
    OBS_FRAMES = 15
    PRED_FRAMES = 15
    MAX_AGENTS = 10
    MAX_POLYLINES = 20
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    WARMUP_EPOCHS = args.warmup_epochs
    OBSTACLE_LOSS_WEIGHT = float(args.obstacle_loss_weight)
    OBSTACLE_BOUNDARY_FACTOR = float(args.obstacle_boundary_factor)
    OBSTACLE_LOSS_NORMALIZATION = float(args.obstacle_loss_normalization)
    if OBSTACLE_LOSS_WEIGHT < 0.0 or OBSTACLE_BOUNDARY_FACTOR < 4.0:
        raise ValueError("obstacle loss weight must be non-negative and boundary factor must be at least 4.0")
    if not math.isfinite(OBSTACLE_LOSS_NORMALIZATION) or OBSTACLE_LOSS_NORMALIZATION <= 0.0:
        raise ValueError("obstacle loss normalization must be finite and positive")

    # DDP & CPU Cluster Configuration
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if is_distributed:
        live_print(
            f"[Goal] DDP INIT BEGIN rank={rank}/{world_size} "
            f"local_rank={local_rank}"
        )
        backend = "gloo" if not torch.cuda.is_available() else "nccl"
        # 2 h collective timeout: rank 0 writes a 1.4 GB checkpoint while the others wait in the
        # post-save barrier; a slow shared-filesystem write (epoch 13 of one run) exceeded NCCL's 10 min default.
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size,
                                timeout=datetime.timedelta(seconds=int(os.environ.get("GOAL_DIST_TIMEOUT_S", "7200"))))
        live_print(f"[Goal] DDP INIT COMPLETE rank={rank} backend={backend}")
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
        live_print(f"[Goal] DATASET BUILD BEGIN path={SCENARIO_DIR}")
    dataset, _, _ = build_loader(
        SCENARIO_DIR,
        batch_size=BATCH_SIZE,
        obs_frames=OBS_FRAMES,
        pred_frames=PRED_FRAMES,
        max_agents=MAX_AGENTS,
        max_polylines=MAX_POLYLINES,
        dataset_kwargs=DATASET_KWARGS,
        is_distributed=False,
        use_stratified_sampling=False,
    )
    SYN_DIR = args.synthetic_dir
    SYN_FRAC = float(args.synthetic_frac) if SYN_DIR else None
    SYN_POOL, SYN_WEIGHTS = None, None
    if SYN_DIR:
        from .mixed_data import MixedScenarioDataset, SyntheticPool

        def _make_syn(scenario_dir, cache):
            return AISScenarioDataset(scenario_dir=scenario_dir, obs_frames=OBS_FRAMES, pred_frames=PRED_FRAMES,
                                      max_agents=MAX_AGENTS, max_polylines=MAX_POLYLINES, index_cache_file=cache,
                                      **DATASET_KWARGS)
        SYN_POOL = SyntheticPool(_make_syn, SYN_DIR, rank=rank, distributed=is_distributed)
        SYN_POOL.sync()
        if len(SYN_POOL) == 0 and not args.synthetic_live:
            raise RuntimeError(f"--synthetic-dir {SYN_DIR} has no windows")
        SYN_WEIGHTS = SYN_POOL.weights(args.synthetic_weights)
        dataset = MixedScenarioDataset(dataset, SYN_POOL)
    if rank == 0:
        live_print(
            f"[Goal] DATASET BUILD COMPLETE samples={len(dataset)} "
            f"index_entries={len(dataset.index_map)}"
            + (f" (real {dataset.n_real} + synthetic {dataset.n_syn} from {SYN_DIR} "
               f"[xml {len(SYN_POOL.xml.index_map)}, refs {len(SYN_POOL.refs.index_map)}], target synthetic "
               f"fraction {SYN_FRAC}, max reuse {args.synthetic_max_reuse}, live {args.synthetic_live}, "
               f"speed weights {'on' if SYN_WEIGHTS is not None else 'off'})" if SYN_DIR else "")
        )
    _, loader, sampler = build_loader(
        SCENARIO_DIR,
        batch_size=BATCH_SIZE,
        obs_frames=OBS_FRAMES,
        pred_frames=PRED_FRAMES,
        max_agents=MAX_AGENTS,
        max_polylines=MAX_POLYLINES,
        dataset_kwargs=DATASET_KWARGS,
        is_distributed=is_distributed,
        wait_if_empty=False,
        existing_dataset=dataset,
        mixed_frac=SYN_FRAC,
        syn_weights=SYN_WEIGHTS,
        max_reuse=args.synthetic_max_reuse if SYN_DIR else None,
        epoch_size=args.epoch_size or None,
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
    BASE_LR = float(args.lr)
    MIN_LR = float(args.min_lr)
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
        print("🚀 DDP 7D GOAL-CONDITIONED TRAINING WITH CHEAP IC-RCDL INITIALIZATION SUMMARY")
        print(f"   Distributed Mode:        {is_distributed} (Backend: {backend if is_distributed else 'N/A'})")
        print(f"   World Size (Total GPUs): {world_size}")
        print(f"   Warmup Schedule:         {WARMUP_EPOCHS} Warmup Epochs ({MIN_LR:.1e} -> {BASE_LR:.1e})")
        print(f"   Total Training Samples:  {len(dataset)}")
        print(f"   Batch Size per GPU:      {BATCH_SIZE}")
        print(f"   Effective Global Batch:  {BATCH_SIZE * world_size}")
        print(f"   Batches (Steps) / Epoch: {len(loader)}")
        print(f"   Model Parameters:        {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"   Kinematic type: {config.kinematic_type}, Model type: {config.model_type}, AMP: {use_amp} ({amp_dtype})")
        print(
            f"   Obstacle loss: IC-RCDL weight={OBSTACLE_LOSS_WEIGHT}, "
            f"boundary_factor={OBSTACLE_BOUNDARY_FACTOR}, "
            f"normalization={OBSTACLE_LOSS_NORMALIZATION}"
        )
        print(f"   Feature contract:        7D force-free state features")
        print(f"   Weights Directory:       {args.weight_dir or 'weights_goal_' + MAP_MODE}")
        print(f"   Map mode / expert filter: {MAP_MODE} / {EXPERT_FILTER}")
        print(f"   State signs: {STATE_SIGNS} (checkpoint contract {CHECKPOINT_CONTRACT_VERSION})")
        print(f"   Live Log:                {TRAIN_LIVE_LOG_PATH}")
        print("=========================================================================")

    node_host = os.environ.get("HOSTNAME") or os.uname().nodename
    if rank == 0:
        live_print(
            f"[Goal] RUN START job={os.environ.get('SLURM_JOB_ID', 'local')} "
            f"pid={os.getpid()} log={TRAIN_LIVE_LOG_PATH}"
        )
    print(f"⚡ [Rank {rank}/{world_size} | Local GPU {local_rank} on {node_host}] DDP Process Active")

    # Keep this experiment's checkpoints inside the copied folder.
    local_weight_dir = (os.path.abspath(os.path.expanduser(args.weight_dir)) if args.weight_dir
                        else os.path.join(SCRIPT_DIR, f"weights_goal_{MAP_MODE}"))
    weight_dir = local_weight_dir
    os.makedirs(weight_dir, exist_ok=True)
    search_dirs = [weight_dir, local_weight_dir]
    import glob, re
    checkpoint_candidates = _checkpoint_candidates(search_dirs)
    checkpoint_path = checkpoint_candidates[0][1] if checkpoint_candidates else None

    start_epoch = 0
    INIT_FROM = None

    if checkpoint_path and os.path.exists(checkpoint_path):
        # An unreadable or NaN checkpoint used to restart training from epoch 0 without --init-ckpt (silently
        # discarding the run).  Now: fall back to the newest usable older checkpoint, else stop.
        checkpoint_path, checkpoint, unusable = _newest_usable_checkpoint(
            checkpoint_candidates, lambda p: torch.load(p, map_location=device))
        for bad_path, why in unusable:
            print(f"⚠️ Checkpoint '{bad_path}' is unusable: {why}")
        if checkpoint is None:
            if not args.fresh_on_unusable_checkpoint:
                raise RuntimeError(
                    f"No usable checkpoint among {len(unusable)} in {weight_dir}; refusing to restart from scratch. "
                    "Restore a checkpoint (slim snapshots, if kept, are in '<weight dir>_snapshots' and load with "
                    "--init-ckpt), or pass --fresh-on-unusable-checkpoint to start again from epoch 0.")
            print("⚠️ --fresh-on-unusable-checkpoint: starting training from scratch (epoch 0).")
        elif unusable:
            print(f"⚠️ Resuming from the older checkpoint '{checkpoint_path}' instead.")
        if checkpoint is not None:
            try:
                validate_checkpoint(checkpoint, allow_legacy=args.allow_legacy_checkpoint)
            except Exception as contract_err:
                if not args.fresh_on_incompatible_checkpoint:
                    raise
                print(
                    f"⚠️ Checkpoint '{checkpoint_path}' is incompatible with the current "
                    f"contract: {contract_err}. Keeping it and starting from epoch 0."
                )
                checkpoint = None
        if checkpoint is not None:
            try:
                raw_model.load_state_dict(checkpoint["model"], strict=True)       # NaN checkpoints were skipped above
                if "ema" in checkpoint:
                    ema.load_state_dict(checkpoint["ema"], strict=True)
                if "optimizer" in checkpoint:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                start_epoch = checkpoint.get("epoch", 0)
                INIT_FROM = checkpoint.get("init_from")
                previous_loss = checkpoint.get("loss", "Unknown")
                print(f"Resuming goal-conditioned training from epoch {start_epoch} with previous loss: {previous_loss}")
            except Exception as ckpt_err:
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_path}' passed contract validation but "
                    "cannot be restored strictly"
                ) from ckpt_err
    elif args.init_ckpt:
        INIT_FROM = _init_from_checkpoint(args.init_ckpt, args.init_weights, raw_model, device,
                                          MAP_MODE, args.allow_legacy_checkpoint)
        ema = ExponentialMovingAverage(raw_model, decay=0.999)      # restart the average at the init weights
        if rank == 0:
            live_print(f"[Goal] INIT from {INIT_FROM['path']} ({INIT_FROM['weights']} weights, source epoch "
                       f"{INIT_FROM['epoch']}); fresh optimiser, LR {MIN_LR:.1e} -> {BASE_LR:.1e} "
                       f"(warm-up {WARMUP_EPOCHS} epochs / {args.warmup_steps} steps), {EPOCHS} epochs")
    else:
        print("No valid goal-conditioned checkpoint found. Starting goal-conditioned training from scratch (Epoch 0).")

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
                    **DATASET_KWARGS,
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
                dataset_kwargs=DATASET_KWARGS,
                is_distributed=is_distributed,
                wait_if_empty=False,
                existing_dataset=dataset,
                epoch_size=args.epoch_size or None,
            )
        if SYN_POOL is not None:
            if args.synthetic_live and epoch > start_epoch:
                _added = SYN_POOL.sync()                    # collective: every rank calls it
                if _added:
                    sampler.update(len(SYN_POOL), SYN_POOL.weights(args.synthetic_weights))
            else:
                _added = 0
            if rank == 0:
                live_print(f"[Goal] synthetic pool epoch {epoch + 1}: {len(SYN_POOL)} windows (+{_added}), "
                           f"fraction this epoch {sampler.syn_frac:.4f} "
                           f"(~{int(round(sampler.syn_frac * sampler.total_size))} draws)")
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        epoch_obstacle_loss = 0.0
        if rank == 0:
            live_print(
                f"[Goal] BEGIN epoch {epoch + 1}/{EPOCHS} "
                f"with {len(loader)} batches"
            )

        _max_steps = int(os.environ.get("GOAL_MAX_STEPS_PER_EPOCH", "0"))   # smoke tests only; 0 = full epoch
        for step, raw_batch in enumerate(loader, 1):
            if _max_steps > 0 and step > _max_steps:
                break
            batch = apply_maritime_augmentations(raw_batch) if model.training else raw_batch

            # Keep only the compact tensors required by the 7D model and the
            # cheaper relative clearance loss.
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

            # Apply Z-score Normalization.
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
            goal_norm = clamp_normalized_goal(
                normalize_xy(local_goal_phys, state_normalizer), max_norm=4.5
            )

            # Sample noise and timesteps via official DiffusionSDE.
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

                # Imitation weight per window: 0 where the expert itself enters buffered land.
                if "expert_clear" in batch:
                    imit_w = batch["expert_clear"].to(device, non_blocking=True).float().reshape(-1)
                else:
                    imit_w = torch.ones(output.prediction.shape[0], device=device)
                imit_den = imit_w.sum().clamp_min(1.0)

                # 1. Supervised tau0 diffusion loss on velocity representation (HDP Paper Eq. 3)
                per_vel = (output.prediction.float() - target_dict["x_start"].float()).square().mean(dim=(-1, -2))
                loss_vel = (per_vel * imit_w).sum() / imit_den

                # 2. Hybrid waypoint loss & Tri-Partite Goal Endpoint Loss (HDP Paper Eq. 3, 4 & Goal Anchoring)
                if config.kinematic_type == "diff":
                    pred_wpt_phys = normalized_velocity_to_physical_waypoints(
                        output.prediction.float(), state_normalizer, dt, detach_window_size=3
                    )
                    per_wpt = ((pred_wpt_phys - target_wpt_phys.float()) / 100.0).square().mean(dim=(-1, -2))
                    loss_wpt = (per_wpt * imit_w).sum() / imit_den

                    # 3. Anchor Destination Penalty.
                    pred_endpoint = pred_wpt_phys[:, -1, :2]
                    per_goal = ((pred_endpoint - local_goal_phys.float()) / 100.0).square().mean(dim=-1)
                    loss_goal = (per_goal * imit_w).sum() / imit_den

                    # 4. Cheap relative IC-RCDL obstacle supervision.  This
                    # intentionally uses only the capped map tensors already
                    # sent to the encoder.  It compares predicted clearance
                    # with the expert path and does not process raw ship
                    # futures or uncapped polygon geometry.
                    loss_obstacle = compute_ic_rcdl_obstacle_loss(
                        pred_wpt_phys,
                        target_wpt_phys.float(),
                        map_lines_phys,
                        map_mask,
                        map_point_mask=map_point_mask,
                        ship_length_m=ego_length,
                        boundary_factor=OBSTACLE_BOUNDARY_FACTOR,
                    ) / OBSTACLE_LOSS_NORMALIZATION

                    loss = (
                        loss_vel + 0.1 * loss_wpt + 1.0 * loss_goal
                        + OBSTACLE_LOSS_WEIGHT * loss_obstacle
                    )
                else:
                    loss = loss_vel

            if not _all_ranks_finite(torch.isfinite(loss), device, is_distributed):
                print(f"⚠️ Non-finite loss ({loss.item()}) detected at Goal Epoch {epoch + 1}, Step {step}. Skipping step.")
                optimizer.zero_grad(set_to_none=True)
                continue

            if config.kinematic_type == "diff":
                epoch_obstacle_loss += float(loss_obstacle.detach().item())

            optimizer.zero_grad(set_to_none=True)
            if args.warmup_steps > 0 and epoch == 0:
                # LambdaLR recomputes from base_lrs at scheduler.step(), so overwriting lr here is safe.
                _wf = min(1.0, step / float(args.warmup_steps))
                for _g, _lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
                    _g["lr"] = _lr * _wf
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
                print(f"⚡ [Cheap 7D 4-GPU] Epoch {epoch + 1}/{EPOCHS} | Step {step}/{len(loader)} | step_loss={loss.item():.6f} | avg_loss={epoch_loss/step:.6f} | obstacle={loss_obstacle.item() if config.kinematic_type == 'diff' else 0.0:.6f} | lr={optimizer.param_groups[0]['lr']:.6e}")

        avg_loss = epoch_loss / max(len(loader), 1)
        scheduler.step()
        if rank == 0:
            live_print(
                f"Goal Epoch {epoch + 1}/{EPOCHS} | "
                f"loss={avg_loss:.6f} | "
                f"obstacle_loss={epoch_obstacle_loss/max(len(loader), 1):.6f} "
                f"lr={scheduler.get_last_lr()[0]:.6e}"
            )

        # Save after EVERY epoch to protect progress from walltime termination,
        # then delete older checkpoints only after the new checkpoint has been
        # atomically installed and passes the same completeness check used by
        # the obstacle-avoidance trainer.
        if is_distributed:
            dist.barrier()  # Synchronize all DDP ranks before rank 0 saves checkpoint
        if rank == 0:
            os.makedirs(weight_dir, exist_ok=True)
            checkpoint_path = os.path.join(weight_dir, f"checkpoint_epoch_{epoch + 1}.pt")
            tmp_checkpoint_path = f"{checkpoint_path}.tmp"
            try:
                save_dict = {
                    "epoch": epoch + 1,
                        "model": _checkpoint_value_to_cpu(raw_model.state_dict()),
                        "ema": _checkpoint_value_to_cpu(ema.state_dict()),
                        "optimizer": _checkpoint_value_to_cpu(optimizer.state_dict()),
                    "loss": avg_loss,
                    "obstacle_loss_config": {
                        "type": "ic_rcdl_relative_capped_map",
                        "weight": OBSTACLE_LOSS_WEIGHT,
                        "boundary_factor": OBSTACLE_BOUNDARY_FACTOR,
                        "normalization": OBSTACLE_LOSS_NORMALIZATION,
                        "context_feature_dim": 7,
                        "uses_dynamic_geometry": False,
                    },
                    "checkpoint_contract": checkpoint_metadata(),
                    "map_mode": MAP_MODE,
                    "map_crop_radius_m": float(args.map_crop_radius_m),
                    "map_tile_m": float(args.map_tile_m),
                    "expert_filter": EXPERT_FILTER,
                    "synthetic_dir": SYN_DIR,
                    "synthetic_frac": SYN_FRAC,
                    "synthetic_weights": args.synthetic_weights if SYN_DIR else None,
                    "synthetic_live": bool(args.synthetic_live) if SYN_DIR else None,
                    "synthetic_windows": len(SYN_POOL) if SYN_POOL is not None else 0,
                    "epoch_size": int(args.epoch_size),
                    "lr": {"peak": BASE_LR, "min": MIN_LR, "warmup_epochs": WARMUP_EPOCHS,
                           "warmup_steps": int(args.warmup_steps), "epochs": EPOCHS},
                    "init_from": INIT_FROM,
                }
                torch.save(save_dict, tmp_checkpoint_path)
                os.replace(tmp_checkpoint_path, checkpoint_path)
                live_print(f"💾 Saved goal-conditioned model checkpoint: {checkpoint_path}")
                if args.snapshot_every and (epoch + 1) % args.snapshot_every == 0:
                    try:
                        # default next to the REAL weight dir (runs/<name>/weights is a symlink to scratch;
                        # a lexical ../snapshots would land on the 50 GB home quota)
                        _snap_dir = (os.path.abspath(os.path.expanduser(args.snapshot_dir)) if args.snapshot_dir
                                     else os.path.realpath(weight_dir).rstrip(os.sep) + "_snapshots")
                        os.makedirs(_snap_dir, exist_ok=True)
                        _snap = os.path.join(_snap_dir, f"checkpoint_epoch_{epoch + 1}.pt")
                        torch.save({k: v for k, v in save_dict.items() if k != "optimizer"}, _snap + ".tmp")
                        os.replace(_snap + ".tmp", _snap)
                        live_print(f"📸 Kept slim snapshot (model + EMA, no optimiser): {_snap}")
                    except Exception as snap_err:
                        log.warning(f"⚠️ Could not write snapshot for epoch {epoch + 1}: {snap_err}")

                # Do not remove the previous checkpoint until the new one has
                # been atomically installed and is plausibly complete.  This
                # preserves a recoverable checkpoint if serialization fails.
                if os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 500 * 1024 * 1024:
                    for old_ckpt in glob.glob(os.path.join(weight_dir, "checkpoint_epoch_*.pt")):
                        if old_ckpt != checkpoint_path:
                            m = re.search(r"checkpoint_epoch_(\d+)\.pt$", old_ckpt)
                            if m and int(m.group(1)) < (epoch + 1):
                                try:
                                    os.remove(old_ckpt)
                                    log.info(
                                        f"🧹 Cleaned previous checkpoint {os.path.basename(old_ckpt)} "
                                        "to maintain disk quota."
                                    )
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
            dist.barrier()  # Synchronize all DDP ranks after save/cleanup before the next epoch

    live_print("🎉 Diffusion Transformer Training with Goal Conditioning & Warmup Complete!")


if __name__ == "__main__":
    main()
