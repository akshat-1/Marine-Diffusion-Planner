#!/usr/bin/env python3
"""
Fixed RL post-training for the avoid_fixed goal-conditioned maritime planner.

On-policy reward-weighted diffusion RL (HDP Sec. 5: group-relative exponentiated
advantages, land/raster safety gate, planner-free geodesic anchor) PLUS the fixes
that the avoid_cheap diagnostics showed were missing (see FIXES.md):

  1. Filtered expert BC regulariser (--bc-weight): the base model's own supervised
     loss (x0 MSE + 0.1 waypoint + 1.0 goal) on the expert trajectory, applied only
     where the expert path is clear of buffered land (--bc-filter expert_clear).
     Without it RL drifts: the old run raised clean-detour crossing 0.29 -> 0.95.
  2. Scene-mix sampling (--scene-labels/--scene-mix): batches drawn from labelled
     pools (label_scenes.py) so detours are not 5% of the data; start-inside-land
     scenes (untrainable, 65% of all crossing) are excluded by default.  Whole
     scenario files are held out for evaluation (--label-holdout-frac).
  3. Locally resolved map input (--map-mode local_tiles) and an optionally
     trainable scene encoder (--train-encoder, --bc-warmup-epochs): the legacy
     ring encoding gives ~1.3 km point spacing on the nearest coastline.
  4. Fixed-subset evaluation (--eval-only --eval-categories clean_detour,...): every
     rank evaluates the same held-out scenes with its own rollout seed, stats are
     summed over ranks, and goal-reach metrics expose "stop to stay safe" policies.

The checkpoint records ``map_mode``; inference must build map_lines with the same
mode (preparedataset.build_map_polylines).
"""

import os
import sys
import re
import glob
import math
import time
import datetime
import logging
import random
import traceback
import numpy as np
if int(np.__version__.split(".")[0]) < 2:
    # Pickles written under NumPy 2 reference ``numpy._core``.  Alias it on
    # NumPy 1.x only: on NumPy >= 2 it already exists and aliasing it to the
    # ``np.core`` proxy recurses forever.
    import numpy.core.multiarray
    import numpy.core._multiarray_umath
    import numpy.core.umath
    sys.modules.update({
        "numpy._core": np.core,
        "numpy._core.multiarray": np.core.multiarray,
        "numpy._core._multiarray_umath": np.core._multiarray_umath,
        "numpy._core.umath": np.core.umath,
    })
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    # One direct-script bootstrap, after which every internal import remains
    # package-qualified and cannot silently resolve a root-project module.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "avoid_fixed"

# ── unbuffered streams ────────────────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_RL_LIVE_LOG_PATH = os.environ.get(
    "TRAIN_RL_LIVE_LOG", os.path.join(SCRIPT_DIR, "train_rl_cheap_live.log")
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
        with open(TRAIN_RL_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + end)
            f.flush()
    except Exception:
        pass


def _live_excepthook(exc_type, exc_value, exc_traceback):
    """Persist uncaught rank failures in the live RL log."""
    try:
        with open(TRAIN_RL_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write("[UNCAUGHT EXCEPTION]\n")
            traceback.print_exception(exc_type, exc_value, exc_traceback, file=f)
            f.flush()
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = _live_excepthook

import builtins
builtins.print = live_print


class _UnbufferedFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()


_file_handler = _UnbufferedFileHandler(TRAIN_RL_LIVE_LOG_PATH, mode="a", encoding="utf-8")
_file_handler.setFormatter(
    logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")
)
_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(
    logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")
)
_root = logging.getLogger()
_root.setLevel(logging.INFO)
_root.addHandler(_file_handler)
if not any(
    isinstance(h, logging.StreamHandler) and h.stream == sys.stdout
    for h in _root.handlers
):
    _root.addHandler(_console_handler)

log = logging.getLogger("train_rl_cheap")

# ── explicit package imports ────────────────────────────────────────────────
from . import splits as _splits  # noqa: E402
from .anchor_planner import (                                           # noqa: E402
    build_anchor_actions,
    path_is_clear,
    sample_grid,
    segment_min_clearance,
)
#                      # noqa: E402
from .reward_dataset import (                                          # noqa: E402
    AISRasterRewardDataset,
    raster_reward_collate,
)
from .preparedataset import MAP_CROP_RADIUS_M, MAP_MODES, MAP_TILE_M    # noqa: E402
from .scene_flags import (                                             # noqa: E402
    SCENE_CATEGORIES,
    expert_clear_flags as _scene_expert_clear_flags,
    scene_geometry_flags as _scene_geometry_flags_impl,
)
from .anchor_planner import ANCHOR_REASONS                             # noqa: E402
from .model import (                                                   # noqa: E402
    DpVlaConfig,
    DpVlaModel,
    DiffusionSDE,
    NoiseScheduleVP,
    TimeSampler,
    reward_weighted_diffusion_loss,
)
from .utils import (                                                   # noqa: E402
    ExponentialMovingAverage,
    ZScoreNormalizer,
    clamp_normalized_goal,
    normalize_xy,
    normalized_velocity_to_physical_waypoints,
)
from .checkpoint_contract import (                                     # noqa: E402
    checkpoint_metadata,
    validate_checkpoint,
    STATE_SIGNS,
)

# Full-resolution raster reward lives in this package.
from .reward_fn import REWARD_VERSION, compute_maritime_rewards          # noqa: E402
from . import guidance                                                    # noqa: E402
from .buffer_rule import (effective_length, hull_radius, sample_clearance,  # noqa: E402
                          tier_buffer, tier_from_start_clearance)

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


# ── helpers ───────────────────────────────────────────────────────────────────

def _cpu_state_dict(state_dict: dict) -> dict:
    return {
        k: v.detach().cpu().clone() if torch.is_tensor(v) else v
        for k, v in state_dict.items()
    }


def _cpu_ema_state(ema) -> dict:
    state = ema.state_dict()
    return {
        "decay": state["decay"],
        "shadow": _cpu_state_dict(state["shadow"]),
    }


def _full_ema_state(raw_model, ema) -> dict:
    """EMA state that inference can load with ``strict=True``.

    The trainer's EMA tracks only trainable (decoder) tensors, but inference
    ``--use-ema`` loads ``ema["shadow"]`` into the *whole* model.  Start from
    the full model state (frozen encoder included) and overwrite the tracked
    decoder tensors with their EMA values.
    """
    full = _cpu_state_dict(raw_model.state_dict())
    for name, value in ema.state_dict()["shadow"].items():
        full[name] = value.detach().cpu().clone()
    return {"decay": ema.decay, "shadow": full}


def _restore_ema(ema, blob: dict) -> None:
    """Load either a decoder-only (old) or full-state (new) EMA blob."""
    if not isinstance(blob, dict) or not isinstance(blob.get("shadow"), dict):
        raise ValueError("EMA state must contain a shadow tensor dictionary")
    incoming = blob["shadow"]
    missing = [name for name in ema.shadow if name not in incoming]
    if missing:
        raise RuntimeError(f"EMA checkpoint is missing trainable tensors: {missing[:5]}")
    ema.load_state_dict(
        {
            "decay": blob.get("decay", ema.decay),
            "shadow": {name: incoming[name] for name in ema.shadow},
        },
        strict=True,
    )


def _global_sum(value: float, device, distributed: bool) -> float:
    """Sum a python scalar across ranks so every rank takes the same branch."""
    if not distributed:
        return float(value)
    tensor = torch.tensor([float(value)], device=device, dtype=torch.float32)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_temperatures(text: str, group_size: int) -> list[float]:
    values = [float(item) for item in str(text).split(",") if item.strip()]
    if len(values) == 1:
        values = values * group_size
    if len(values) != group_size:
        raise ValueError(
            f"--sample-temperatures needs 1 or {group_size} values, got {len(values)}"
        )
    if any((not math.isfinite(v)) or v <= 0.0 for v in values):
        raise ValueError("--sample-temperatures must be finite and positive")
    return values


def _build_anchor_batch(geodesic, land_sdf, origin, cell, geo_valid, goal, dt,
                        initial_heading, state_normalizer, *, horizon, jitter_m,
                        v_max, rng):
    """Per-scene planner-free anchors as normalised actions [B, T, 4] + exists [B]."""
    batch = goal.shape[0]
    geo = geodesic.detach().float().cpu().numpy()
    sdf = land_sdf.detach().float().cpu().numpy()
    org = origin.detach().float().cpu().numpy()
    cel = cell.detach().float().cpu().numpy()
    val = geo_valid.detach().cpu().numpy().astype(bool)
    gxy = goal.detach().float().cpu().numpy()
    dts = dt.detach().float().cpu().numpy()
    hdg = initial_heading.detach().float().cpu().numpy()
    out = np.zeros((batch, horizon, 4), dtype=np.float32)
    exists = np.zeros(batch, dtype=bool)
    reasons = []
    for b in range(batch):
        if not val[b]:
            reasons.append("goal_invalid")
            continue
        actions, reason = build_anchor_actions(
            geo[b], sdf[b], org[b], float(cel[b]), gxy[b], float(dts[b]),
            float(hdg[b]), horizon=horizon, v_max=v_max, jitter_m=jitter_m, rng=rng,
            return_reason=True,
        )
        reasons.append(reason)
        if actions is not None:
            out[b] = actions
            exists[b] = True
    device = goal.device
    mean = state_normalizer.mean[2:6].to(device=device, dtype=torch.float32)
    std = state_normalizer.std[2:6].to(device=device, dtype=torch.float32)
    physical = torch.from_numpy(out).to(device)
    # Same convention as ZScoreNormalizer.normalize / the waypoint integrator.
    eps = float(getattr(state_normalizer, "eps", 1e-6))
    return (physical - mean) / (std + eps), torch.from_numpy(exists).to(device), reasons


def _scene_geometry_flags(land_sdf, origin, cell, goal):
    """``[B]`` bool tensors (blocked, start_unclear, goal_unclear); see :mod:`scene_flags`."""
    return _scene_geometry_flags_impl(land_sdf, origin, cell, goal)


def _expert_clear_flags(land_sdf, origin, cell, expert_xy):
    """``[B]`` bool: the expert's own path is clear on the reward raster; see :mod:`scene_flags`."""
    return _scene_expert_clear_flags(land_sdf, origin, cell, expert_xy)


# ── scene-mix sampling, held-out eval sets, cross-rank stats, BC loss ───────────

class SceneMixSampler(torch.utils.data.Sampler):
    """Infinite-style per-rank sampler: each draw picks a category by weight, then a window
    uniformly from that category's pool (with replacement).  Deterministic in (seed, rank, epoch)."""

    def __init__(self, pools, weights, num_samples, seed, rank):
        self.names = [n for n in pools if len(pools[n]) and weights.get(n, 0.0) > 0.0]
        if not self.names:
            raise ValueError("scene mix selects no non-empty pool")
        w = np.asarray([weights[n] for n in self.names], dtype=np.float64)
        self.probs = w / w.sum()
        self.pools = [np.asarray(pools[n], dtype=np.int64) for n in self.names]
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.rank = int(rank)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.rank, self.epoch, 7919])
        cats = rng.choice(len(self.pools), size=self.num_samples, p=self.probs)
        for c in cats:
            pool = self.pools[c]
            yield int(pool[rng.integers(len(pool))])


V5_POOL_NAMES = ("open", "near_open", "goal_on_land", "corridor", "winnable", "tier0", "phantom")   # make_real_weights


def _parse_mix(text, names=None):
    names = SCENE_CATEGORIES if names is None else names
    out = {}
    for item in str(text).split(","):
        if not item.strip():
            continue
        name, _, weight = item.partition(":")
        name = name.strip()
        if name not in names:
            raise ValueError(f"--scene-mix category {name!r} not in {names}")
        out[name] = float(weight)
        if not math.isfinite(out[name]) or out[name] < 0.0:
            raise ValueError("--scene-mix weights must be finite and >= 0")
    if not out or sum(out.values()) <= 0.0:
        raise ValueError("--scene-mix needs at least one positive weight")
    return out


def _is_holdout_file(file_path, frac):
    """Stable file-level split: all windows of a scenario file are either train or held out (splits.py)."""
    return _splits.eval_holdout(file_path, frac)


def _load_label_pools(paths, dataset, holdout_frac):
    """Merge label files -> ({category: train indices}, {category: holdout indices}, counts)."""
    index_parts, cat_parts = [], []
    for path in [p for p in str(paths).split(",") if p.strip()]:
        data = np.load(path.strip(), allow_pickle=False)
        if int(data["dataset_len"]) != len(dataset):
            raise ValueError(
                f"{path}: labels were made for {int(data['dataset_len'])} windows, dataset has {len(dataset)}")
        names = [str(x) for x in data["categories"]]
        if tuple(names) != tuple(SCENE_CATEGORIES):
            raise ValueError(f"{path}: category list {names} != {SCENE_CATEGORIES}")
        index_parts.append(np.asarray(data["index"], dtype=np.int64))
        cat_parts.append(np.asarray(data["category"], dtype=np.int64))
    index = np.concatenate(index_parts)
    category = np.concatenate(cat_parts)
    index, first = np.unique(index, return_index=True)
    category = category[first]
    holdout = np.asarray(
        [_is_holdout_file(dataset.index_map[int(i)]["file_path"], holdout_frac) for i in index], dtype=bool)
    train_pools, eval_pools, counts = {}, {}, {}
    for code, name in enumerate(SCENE_CATEGORIES):
        sel = category == code
        train_pools[name] = index[sel & ~holdout]
        eval_pools[name] = index[sel & holdout]
        counts[name] = (int(train_pools[name].size), int(eval_pools[name].size))
    return train_pools, eval_pools, counts


def _load_v5_pools(path, dataset, holdout_frac):
    """--scene-pools (2026-12-16): {v5 category: train dataset indices} from make_real_weights.py output (training-split
    screens; windows keyed by file basename / ego / start frame, so any dataset over the same files can use it).
    Held-out files are dropped again here (same crc32 split as the eval), so pools never touch evaluation scenes."""
    data = np.load(path, allow_pickle=False)
    if "cat" not in data.files:
        raise ValueError(f"{path}: no 'cat' array - rebuild it with the current make_real_weights.py")
    names = [str(x) for x in data["cats"]]
    lookup = {(os.path.basename(str(e["file_path"])), int(e["ego_id"]), int(e["start_frame"])): i
              for i, e in enumerate(dataset.index_map)}
    pools = {n: [] for n in names}
    missing = held = 0
    for b, e, s, c in zip(data["base"], data["ego"], data["start"], data["cat"]):
        i = lookup.get((str(b), int(e), int(s)))
        if i is None:
            missing += 1
        elif _is_holdout_file(b, holdout_frac):
            held += 1
        else:
            pools[names[int(c)]].append(i)
    pools = {n: np.asarray(v, dtype=np.int64) for n, v in pools.items()}
    return pools, missing, held


def _allreduce_numeric(d, device, distributed):
    """Sum every value of a flat {str: number} dict over ranks, in sorted-key order (in place)."""
    if not distributed or not d:
        return d
    keys = sorted(d)
    t = torch.tensor([float(d[k]) for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    for k, v in zip(keys, t.tolist()):
        d[k] = v
    return d



# Goal-reach / crossing breakdown tags.  clean = detour & expert clear on the 50 m raster (legacy);
# cleanx = detour & expert clear on EXACT polygons; _le450 / _gt450 split by goal distance vs the
# 450 m encoder goal clamp.
GOAL_TAGS = ("all", "open", "detour", "clean", "cleanx",
             "open_le450", "open_gt450", "cleanx_le450", "cleanx_gt450")
GOAL_STATS = ("gn", "ge", "gh", "gs", "gx", "gc")
GOAL_CLAMP_M = 450.0


def _goal_line(stats, prefix):
    """Per scene type: n, endpoint error, crossing, reached (<=50 m), safe&reached, any-sample safe&reached."""
    parts = []
    for tag in GOAL_TAGS:
        n = stats.get(f"gn_{tag}", 0.0)
        if n <= 0:
            parts.append(f"{tag}: n=0")
            continue
        parts.append(
            f"{tag}: n={int(n)} err_m={stats[f'ge_{tag}'] / n:.1f} crossing={stats[f'gc_{tag}'] / n:.3f} "
            f"reached={stats[f'gh_{tag}'] / n:.3f} "
            f"safe&reached={stats[f'gs_{tag}'] / n:.3f} any_sample_safe&reached={stats[f'gx_{tag}'] / n:.3f}")
    return prefix + " | ".join(parts)

def _bc_per_sample_loss(pred, target_norm, state_normalizer, dt, target_wpt_phys, goal_phys):
    """Base-training supervised loss per sample: x0 MSE + 0.1 waypoint + 1.0 goal (100 m scale)."""
    vel = (pred.float() - target_norm.float()).square().mean(dim=(-1, -2))
    pred_wpt = normalized_velocity_to_physical_waypoints(pred.float(), state_normalizer, dt, detach_window_size=3)
    wpt = ((pred_wpt - target_wpt_phys.float()) / 100.0).square().mean(dim=(-1, -2))
    goal = ((pred_wpt[:, -1, :2] - goal_phys.float()) / 100.0).square().mean(dim=-1)
    return vel + 0.1 * wpt + 1.0 * goal


def _anchor_detour_ratio(geodesic, origin, cell, goal):
    """``[B]`` float: raster route length from the start to the goal / straight distance
    (NaN when the start cell has no route).  ~1 means a small detour; 26 means the raster forces
    a long way round (typically a long coastline stroke closing off the goal)."""
    geo = geodesic.detach().float().cpu().numpy()
    org = origin.detach().float().cpu().numpy()
    cel = cell.detach().float().cpu().numpy()
    gxy = goal.detach().float().cpu().numpy()
    out = np.full(gxy.shape[0], np.nan, dtype=np.float32)
    for b in range(gxy.shape[0]):
        c = float(cel[b])
        col = int(round((0.0 - float(org[b][0])) / c))
        row = int(round((0.0 - float(org[b][1])) / c))
        height, width = geo[b].shape
        if 0 <= row < height and 0 <= col < width and np.isfinite(geo[b][row, col]):
            out[b] = float(geo[b][row, col]) / max(float(np.hypot(gxy[b][0], gxy[b][1])), c)
    return torch.from_numpy(out).to(goal.device)


def _filter_anchors(exists, reasons, *, expert_clear, detour_ratio, skip_expert_infeasible, max_detour_ratio):
    """Drop anchors that would teach routes the data does not support.  Returns ``(exists, reasons)``.

    * ``skip_expert_infeasible``: no anchor when the expert's own path is not clear on the raster
      (reason ``expert_infeasible``) - e.g. the expert crosses a coastline line at a river mouth.
    * ``max_detour_ratio`` > 0: no anchor when the route is longer than that multiple of the
      straight distance (reason ``detour_too_long``).
    """
    keep = exists.clone()
    reasons = list(reasons)
    ex = exists.tolist()
    clear = expert_clear.tolist() if expert_clear is not None else [True] * len(ex)
    ratio = detour_ratio.tolist() if detour_ratio is not None else [float("nan")] * len(ex)
    for i, ok in enumerate(ex):
        if not ok:
            continue
        if skip_expert_infeasible and not clear[i]:
            reasons[i] = "expert_infeasible"
            keep[i] = False
        elif max_detour_ratio > 0.0 and math.isfinite(ratio[i]) and ratio[i] > max_detour_ratio:
            reasons[i] = "detour_too_long"
            keep[i] = False
    return keep, reasons


def _update_scene_diagnostics(stats, reason_counts, reason_counts_blocked, reason_counts_detour, *,
                              blocked, start_unclear, goal_unclear, anchor_exists, anchor_safe,
                              policy_safe_count, anchor_inject, policy_crossing, anchor_reasons,
                              expert_clear=None):
    """Accumulate per-scene geometry diagnostics for one batch (all inputs ``[B]``).

    Scenes are split three ways:

    * ``start_unclear`` - the ship starts inside buffered land (or the raster says so).
      The reward flags every candidate as crossing there, so these scenes can never
      train and always show ~100% crossing: a property of the reward, not of routing.
    * ``detour`` = ``blocked & ~start_unclear`` - the start is clear but the straight
      line to the goal touches buffered land.  This is the population that measures
      whether the policy routes around coastline.
    * everything else (open water along the straight line).

    ``blocked`` includes ``start_unclear`` scenes (its first sample is the start), so
    ``policy_crossing_blocked`` alone mixes two very different populations; use the
    ``*_detour`` keys for routing quality.  ``policy_crossing`` is the per-scene mean
    crossing over the policy samples (``None`` when the reward was unavailable).
    """
    blocked_f = blocked.float()
    start_f = start_unclear.float()
    detour = blocked & ~start_unclear
    detour_f = detour.float()
    has_safe = (policy_safe_count > 0).float()
    rescued = (anchor_inject & (policy_safe_count == 0)).float()
    sums = torch.stack([
        blocked_f.sum(), start_f.sum(), goal_unclear.float().sum(), detour_f.sum(),
        (anchor_exists.float() * blocked_f).sum(), (anchor_safe.float() * blocked_f).sum(),
        (has_safe * blocked_f).sum(), (rescued * blocked_f).sum(),
        (anchor_exists.float() * detour_f).sum(), (anchor_safe.float() * detour_f).sum(),
        (has_safe * detour_f).sum(), (rescued * detour_f).sum(),
    ]).tolist()
    keys = ("sc_blocked", "sc_start_unclear", "sc_goal_unclear", "sc_detour",
            "sc_anchor_blocked", "sc_anchor_safe_blocked", "sc_polsafe_blocked", "sc_rescued_blocked",
            "sc_anchor_detour", "sc_anchor_safe_detour", "sc_polsafe_detour", "sc_rescued_detour")
    stats["sc_total"] += float(blocked.shape[0])
    for key, value in zip(keys, sums):
        stats[key] += value
    if policy_crossing is not None:
        pc = policy_crossing.float()
        stats["sc_cross_blocked"] += float((pc * blocked_f).sum().item())
        stats["sc_cross_open"] += float((pc * (1.0 - blocked_f)).sum().item())
        stats["sc_cross_start_unclear"] += float((pc * start_f).sum().item())
        stats["sc_cross_detour"] += float((pc * detour_f).sum().item())
    if expert_clear is not None:
        ec_f = expert_clear.float()
        detour_ec_f = detour_f * ec_f
        add = {
            "sc_expert_clear": float(ec_f.sum().item()),
            "sc_detour_ec": float(detour_ec_f.sum().item()),
            "sc_anchor_detour_ec": float((anchor_exists.float() * detour_ec_f).sum().item()),
        }
        if policy_crossing is not None:
            add["sc_cross_detour_ec"] = float((policy_crossing.float() * detour_ec_f).sum().item())
        for key, value in add.items():
            stats[key] = stats.get(key, 0.0) + value
    blocked_l, detour_l = blocked.tolist(), detour.tolist()
    for i, reason in enumerate(anchor_reasons):
        reason_counts[reason] = reason_counts.get(reason, 0.0) + 1.0
        if blocked_l[i]:
            reason_counts_blocked[reason] = reason_counts_blocked.get(reason, 0.0) + 1.0
        if detour_l[i]:
            reason_counts_detour[reason] = reason_counts_detour.get(reason, 0.0) + 1.0


def _raw_future_agents_to_reward_features(agents_future: torch.Tensor) -> torch.Tensor:
    """Convert [B, N, T, >=6] future states to reward's [x, y, vx, vy, cos_h, sin_h]."""
    if agents_future.ndim != 4 or agents_future.shape[-1] < 6:
        raise ValueError(
            "agents_future must have shape [B, N, T, >=6] with "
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


def _physical_policy_actions(
    actions: torch.Tensor, state_normalizer
) -> torch.Tensor:
    """Unnormalize canonical [vx, vy, relative_heading, yaw_rate] actions."""
    mean = state_normalizer.mean[2:6].to(device=actions.device, dtype=actions.dtype)
    std = state_normalizer.std[2:6].to(device=actions.device, dtype=actions.dtype)
    return actions * std + mean


def _atomic_torch_save(payload: dict, destination: str) -> None:
    """Write a checkpoint completely before publishing its final filename."""
    temporary = f"{destination}.tmp.{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _remove_previous_rl_checkpoints(weight_dir: str, keep_path: str) -> list[str]:
    """Remove older published RL checkpoints after the new one is safe."""
    removed = []
    keep_path = os.path.abspath(keep_path)
    for candidate in glob.glob(os.path.join(weight_dir, "checkpoint_epoch_*.pt")):
        if os.path.abspath(candidate) == keep_path:
            continue
        try:
            os.remove(candidate)
            removed.append(candidate)
        except FileNotFoundError:
            pass
    return removed


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""  # no personal fallback
    default_scenario_dir = os.environ.get("SCENARIO_DIR")
    if not default_scenario_dir:
        for cand in [
            os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "generated_scenarios"),
            f"/scratch/{user}/generated_scenarios",
            "/scratch/generated_scenarios",
            os.path.join(SCRIPT_DIR, "run_saved", "generated_scenarios"),
            "data/all_scenerios",
        ]:
            if os.path.exists(cand):
                default_scenario_dir = cand
                break
    if not default_scenario_dir:
        default_scenario_dir = os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "generated_scenarios")

    parser = argparse.ArgumentParser(
        description="HDP RL Post-Training for avoid_fixed goal-conditioned maritime planner"
    )
    parser.add_argument(
        "--scenario-dir", type=str, default=default_scenario_dir,
        help="Directory containing CommonOcean XML scenario files",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to pretrained goal checkpoint (default: auto-detect from weights_avoid_cheap/)",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per process")
    parser.add_argument(
        "--group-size", type=int, default=4,
        help="Rollout candidates per scenario G (>= 2 for group-relative normalization)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of RL post-training epochs")
    parser.add_argument(
        "--beta", type=float, default=1.0,
        help="Reward exponentiation temperature beta",
    )
    parser.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate")
    parser.add_argument(
        "--reward-raster-cell-size-m", type=float, default=50.0,
        help="Full-resolution reward raster spacing in metres (25-50 recommended)",
    )
    parser.add_argument(
        "--reward-raster-half-extent-m", type=float, default=10000.0,
        help="Fixed-anchor reward raster half extent in metres",
    )
    parser.add_argument(
        "--reward-land-margin-m", type=float, default=25.0,
        help="Water margin added outside the conservative circular hull buffer",
    )
    parser.add_argument(
        "--allow-legacy-checkpoint", action="store_true",
        help="Permit loading checkpoints without the current checkpoint contract",
    )
    parser.add_argument(
        "--goal-clamp-norm", type=float, default=4.5,
        help="Clamp the normalised goal fed to the encoder to this radius "
             "(4.5 = 450 m, the base-training/inference contract; <=0 disables)",
    )
    parser.add_argument(
        "--min-group-std", type=float, default=0.05,
        help="Groups of >=2 safe samples whose reward std is <= this are ties "
             "and are discarded",
    )
    parser.add_argument(
        "--no-safety-gate", action="store_true",
        help="Disable the land-crossing / out-of-raster safety gate (legacy)",
    )
    parser.add_argument(
        "--sample-temperatures", type=str, default="0.5",
        help="Initial-noise temperature: one value, or G comma-separated values "
             "(e.g. 0.5,0.5,0.8,0.9) for mixed-temperature groups",
    )
    parser.add_argument(
        "--rollout-steps", type=int, default=8,
        help="DPM-Solver steps for RL rollouts (inference default is 8)",
    )
    parser.add_argument(
        "--guide", default="0.3x8g0.5",
        help="sampling-time land guidance (guidance.py, v5 rule on the 25 m clearance raster) for the guided "
             "candidate slots; '0' = off.  Held-out test: safe_reach 27.6%% -> 79.6%% (2026-12-15)",
    )
    parser.add_argument(
        "--land-rule", choices=("v5", "legacy"), default="v5",
        help="v5 (2026-12-15, user-approved): the reward's land term and the safety gate use the v5 buffer rule "
             "(4L / 2L / confined L tiers from the start clearance, goal corridor) on the 25 m eval clearance "
             "raster, as every evaluation does; legacy: flat 100 m shaping, gate on physical crossing only",
    )
    parser.add_argument(
        "--guide-slots", type=int, default=-1,
        help="training: how many of the G candidates per scene are guided (the last ones; -1 = G // 2).  The "
             "reward-weighted loss then pulls the unguided policy towards the guided plans.  --eval-only guides all "
             "G candidates (guided sampling is the evaluation default)",
    )
    parser.add_argument(
        "--sample-skip-type", default="time_uniform", choices=("time_uniform", "logSNR", "time_quadratic"),
        help="DPM-Solver time spacing (official HDP-navsim: logSNR)",
    )
    parser.add_argument(
        "--denoise-to-zero", action="store_true",
        help="final denoising step to t=0 (official HDP-navsim: on)",
    )
    parser.add_argument(
        "--component-floor", type=float, default=-5.0,
        help="Lower bound for r_kinematics/r_upright (use -inf to disable)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed (rank is added)")
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Evaluate the checkpoint given by --checkpoint on a fixed, reproducible "
             "set of scenes: no auto-resume, no weight updates, no checkpoint saved",
    )
    parser.add_argument(
        "--eval-steps", type=int, default=300,
        help="Number of batches evaluated in --eval-only mode",
    )
    parser.add_argument(
        "--eval-use-ema", action="store_true",
        help="In --eval-only mode, evaluate the checkpoint's EMA weights instead of its raw weights",
    )
    parser.add_argument(
        "--anchor-prob", type=float, default=0.25,
        help="Probability of injecting the planner-free anchor candidate into a "
             "scene's group (0 disables random injection)",
    )
    parser.add_argument(
        "--anchor-prob-final", type=float, default=None,
        help="Anchor probability at the last epoch (linear schedule); "
             "default: same as --anchor-prob",
    )
    parser.add_argument(
        "--anchor-blocked-prob", type=float, default=1.0,
        help="Probability that a safe anchor is injected in scenes whose straight "
             "line to the goal touches buffered land (detour required); 1.0 = always. "
             "Combined with --anchor-prob by OR",
    )
    parser.add_argument(
        "--anchor-max-detour-ratio", type=float, default=3.0,
        help="Drop anchors whose raster route is longer than this multiple of the straight "
             "distance to the goal (reason detour_too_long); 0 disables. Real data: ~9%% of "
             "anchored detours exceed 3x, typically a coastline stroke closing off the goal",
    )
    parser.add_argument(
        "--anchor-skip-expert-infeasible", type=int, choices=(0, 1), default=0,
        help="1 = no anchor when the expert's own trajectory is not clear on the reward raster "
             "(reason expert_infeasible).  Off by default: it removes most anchors and is not validated",
    )
    parser.add_argument(
        "--anchor-when-needed", action=argparse.BooleanOptionalAction, default=True,
        help="Always inject a (safe) anchor when no policy sample is safe",
    )
    parser.add_argument(
        "--anchor-weight-scale", type=float, default=0.5,
        help="Weight multiplier for the anchor when safe policy samples also "
             "exist (keeps the planner from dominating the update)",
    )
    parser.add_argument(
        "--anchor-jitter-m", type=float, default=0.0,
        help="Std (m) of smooth lateral jitter on anchors for diversity (0 = off)",
    )
    parser.add_argument(
        "--anchor-speed-max", type=float, default=10.0,
        help="Maximum anchor speed in m/s",
    )
    parser.add_argument(
        "--anchor-v5-refine", default="0.3x30",
        help="With --land-rule v5 (2026-12-16): refine every anchor with the v5 guidance step (same barrier, tier "
             "buffer and goal corridor as evaluation, on the 25 m clearance raster) so the geodesic route - built "
             "with only hull + 25 m on the 50 m reward raster - is pushed out to the v5 buffer.  Spec format as "
             "--guide; no goal pull by default: truncated detour anchors must not be dragged back towards the goal; 0 = off.  The reward's v5 gate still decides whether it is injected",
    )
    # ── fixes (see module docstring / FIXES.md) ───────────────────────────────
    parser.add_argument("--weight-dir", type=str, default=None,
                        help="Where RL checkpoints are written and auto-resumed from "
                             "(default <package>/weights_rl). Use one directory per run")
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="also keep a slim (model + EMA, no optimiser) copy of every N-th epoch; the rolling "
                             "checkpoint keeps only the newest, so this is what lets a long run pick its best epoch")
    parser.add_argument("--snapshot-dir", type=str, default=None,
                        help="snapshot directory (default: <real weight dir>_snapshots, i.e. next to the "
                             "symlink target on scratch, not on the home quota)")
    parser.add_argument("--steps-per-epoch", type=int,
                        default=int(os.environ.get("RL_MAX_STEPS_PER_EPOCH", "1000")),
                        help="Optimizer steps per epoch (<=0: one pass over the loader)")
    parser.add_argument("--map-mode", choices=MAP_MODES, default="ring",
                        help="Encoder map encoding: ring = legacy contract (base epoch 100); "
                             "local_tiles = locally resolved coast (needs --train-encoder or a "
                             "local_tiles base checkpoint)")
    parser.add_argument("--map-crop-radius-m", type=float, default=MAP_CROP_RADIUS_M)
    parser.add_argument("--map-tile-m", type=float, default=MAP_TILE_M)
    parser.add_argument("--train-encoder", action="store_true",
                        help="Also update the scene encoder (needed to adapt to a new --map-mode)")
    parser.add_argument("--encoder-lr", type=float, default=None,
                        help="Encoder learning rate (default: --lr)")
    parser.add_argument("--goal-metric-weight", type=float, default=0.0,
                        help="Add -k * (rollout endpoint error / 100 m) to every rollout's reward. The built-in "
                             "goal term (0.5*exp(-d/D)) changes by ~0.02 for 10-20 m, below --min-group-std, so most "
                             "open scenes tie and are discarded (diagnose_rl_weighting.py). k=1 is suggested; 0 = off")
    parser.add_argument("--goal-metric", choices=("euclid", "geodesic"), default="geodesic",
                        help="Distance used by --goal-metric-weight: geodesic = the reward raster's water-only "
                             "cost-to-go from the rollout endpoint (goal snapped to the nearest water cell; falls "
                             "back to euclid where invalid). euclid pulls straight at goals behind land (45%% of "
                             "detour scenes), which raised crossing in the CPU A/B")
    parser.add_argument("--unsafe-rank-weight", type=float, default=0.0,
                        help="Scenes with no safe policy rollout AND no injected anchor: pull toward the least-bad "
                             "crossing rollouts, ranked by max penetration depth (score -depth/10 m), with "
                             "weights scaled by this factor. 0 = off (crossing rollouts are ignored)")
    parser.add_argument("--log-grad-split-every", type=int, default=0,
                        help="Every N steps log the gradient norms of the RL and BC terms separately (extra "
                             "backward passes; single-process only). 0 = off")
    parser.add_argument("--bc-weight", type=float, default=0.5,
                        help="Weight of the filtered expert BC regulariser (0 = pure RL, the old behaviour)")
    parser.add_argument("--bc-filter", choices=("v5", "exact", "expert_clear", "all"), default="v5",
                        help="Scenes whose expert trajectory is imitated: v5 (default, 2026-12-16) = exact AND the "
                             "expert path satisfies the v5 buffer rule (tiers + goal corridor, same check as the "
                             "reward) - real ships break the rule in most coastal windows, and imitating them pulls "
                             "against the v5 reward (the midv5 lesson); falls back to exact under --land-rule legacy "
                             "and in BC-only warm-up epochs.  exact = expert path clear of hull-buffered land on EXACT "
                             "polygons; expert_clear = clear on the reward raster; all")
    parser.add_argument("--bc-warmup-epochs", type=int, default=0,
                        help="First N epochs train BC only (no rollouts): adapts the model to a new map mode")
    parser.add_argument("--scene-labels", type=str, default=None,
                        help="Comma-separated label_scenes.py .npz files; enables --scene-mix sampling and "
                             "--eval-categories subsets")
    parser.add_argument("--scene-pools", type=str, default=None,
                        help="make_real_weights.py npz with a v5 category per training window ('cat'): sample RL "
                             "scenes from these v5 pools by --scene-mix (names: winnable, corridor, near_open, open, "
                             "goal_on_land; phantom / tier0 should get weight 0) instead of the old --scene-labels "
                             "categories.  --scene-labels is still used for --eval-categories")
    parser.add_argument("--scene-mix", type=str,
                        default="open:0.55,detour_expert_violates:0.30,clean_detour:0.15",
                        help="Category sampling weights for training batches (start_inside omitted = excluded)")
    parser.add_argument("--label-holdout-frac", type=float, default=0.3,
                        help="Fraction of scenario FILES held out of training for evaluation")
    parser.add_argument("--eval-categories", type=str, default=None,
                        help="--eval-only on the held-out labelled windows of these categories "
                             "(comma list, e.g. clean_detour or clean_detour,detour_expert_violates). "
                             "Every rank evaluates every scene with its own rollout seed")
    parser.add_argument("--eval-max-scenes", type=int, default=0,
                        help="Cap on held-out eval scenes PER category (0 = all)")
    args = parser.parse_args()

    SCENARIO_DIR = args.scenario_dir
    MAP_MODE = str(args.map_mode)
    TRAIN_ENCODER = bool(args.train_encoder)
    ENCODER_LR = float(args.encoder_lr) if args.encoder_lr is not None else float(args.lr)
    BC_WEIGHT = float(args.bc_weight)
    GOAL_METRIC_W = float(args.goal_metric_weight)
    GOAL_METRIC = str(args.goal_metric)
    UNSAFE_RANK_W = float(args.unsafe_rank_weight)
    GRAD_SPLIT_EVERY = int(args.log_grad_split_every)
    if not (math.isfinite(GOAL_METRIC_W) and GOAL_METRIC_W >= 0.0):
        raise ValueError("--goal-metric-weight must be finite and >= 0")
    if not (math.isfinite(UNSAFE_RANK_W) and UNSAFE_RANK_W >= 0.0):
        raise ValueError("--unsafe-rank-weight must be finite and >= 0")
    if args.snapshot_every < 0:
        raise ValueError("--snapshot-every must be >= 0")
    BC_FILTER = str(args.bc_filter)
    BC_WARMUP_EPOCHS = int(args.bc_warmup_epochs)
    if not math.isfinite(BC_WEIGHT) or BC_WEIGHT < 0.0:
        raise ValueError("--bc-weight must be finite and >= 0")
    if BC_WARMUP_EPOCHS < 0:
        raise ValueError("--bc-warmup-epochs must be >= 0")
    if BC_WARMUP_EPOCHS > 0 and BC_WEIGHT <= 0.0:
        raise ValueError("--bc-warmup-epochs needs --bc-weight > 0")
    if not 0.0 <= float(args.label_holdout_frac) < 1.0:
        raise ValueError("--label-holdout-frac must be in [0, 1)")
    SCENE_MIX = _parse_mix(args.scene_mix, V5_POOL_NAMES if args.scene_pools else None)
    EVAL_CATEGORIES = (
        [c.strip() for c in str(args.eval_categories).split(",") if c.strip()]
        if args.eval_categories else []
    )
    for _c in EVAL_CATEGORIES:
        if _c not in SCENE_CATEGORIES:
            raise ValueError(f"--eval-categories: {_c!r} not in {SCENE_CATEGORIES}")
    if EVAL_CATEGORIES and not args.scene_labels:
        raise ValueError("--eval-categories needs --scene-labels")
    BATCH_SIZE = args.batch_size
    GROUP_SIZE = args.group_size
    if GROUP_SIZE < 2:
        raise ValueError("--group-size must be >= 2 for group-relative normalization")
    EPOCHS = args.epochs
    BETA = args.beta
    LR = args.lr
    EVAL_ONLY = bool(args.eval_only)
    GUIDE = guidance.parse_spec(args.guide)
    if GUIDE.best_of > 1:
        raise ValueError("--guide best-of-N (n<N>) is not supported in RL rollouts; every candidate is scored anyway")
    GUIDE_SLOTS = 0
    if GUIDE.on:
        GUIDE_SLOTS = int(args.group_size) if EVAL_ONLY else (
            int(args.group_size) // 2 if args.guide_slots < 0 else int(args.guide_slots))
        if not 0 <= GUIDE_SLOTS <= int(args.group_size):
            raise ValueError(f"--guide-slots must be in [0, G={args.group_size}]")
    GUIDE_RASTER = {"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None}
    LAND_RULE = args.land_rule
    NEED_CLEAR_SDF = GUIDE_SLOTS > 0 or LAND_RULE == "v5"
    if BC_FILTER == "v5" and LAND_RULE != "v5":
        BC_FILTER = "exact"                       # the v5 expert check needs the v5 rule's raster / tiers
    EVAL_USE_EMA = bool(args.eval_use_ema)
    GOAL_CLAMP_NORM = float(args.goal_clamp_norm)
    MIN_GROUP_STD = float(args.min_group_std)
    SAFETY_GATE = not args.no_safety_gate
    SAMPLE_TEMPS = _parse_temperatures(args.sample_temperatures, GROUP_SIZE)
    ROLLOUT_STEPS = int(args.rollout_steps)
    if ROLLOUT_STEPS < 2:
        raise ValueError("--rollout-steps must be >= 2 (order-2 multistep solver)")
    ANCHOR_P0 = float(args.anchor_prob)
    ANCHOR_P1 = ANCHOR_P0 if args.anchor_prob_final is None else float(args.anchor_prob_final)
    ANCHOR_WHEN_NEEDED = bool(args.anchor_when_needed)
    ANCHOR_BLOCKED_P = float(args.anchor_blocked_prob)
    if not 0.0 <= ANCHOR_BLOCKED_P <= 1.0:
        raise ValueError("--anchor-blocked-prob must be in [0, 1]")
    ANCHOR_MAX_DETOUR_RATIO = float(args.anchor_max_detour_ratio)
    if ANCHOR_MAX_DETOUR_RATIO < 0.0:
        raise ValueError("--anchor-max-detour-ratio must be >= 0")
    ANCHOR_SKIP_EXPERT_INFEASIBLE = bool(args.anchor_skip_expert_infeasible)
    ANCHOR_WEIGHT_SCALE = float(args.anchor_weight_scale)
    ANCHOR_JITTER_M = float(args.anchor_jitter_m)
    ANCHOR_SPEED_MAX = float(args.anchor_speed_max)
    ANCHOR_REFINE = guidance.parse_spec(args.anchor_v5_refine)
    if ANCHOR_REFINE.best_of > 1:
        raise ValueError("--anchor-v5-refine does not support best-of-N (nN)")
    for _name, _p in (("--anchor-prob", ANCHOR_P0), ("--anchor-prob-final", ANCHOR_P1)):
        if not 0.0 <= _p <= 1.0:
            raise ValueError(f"{_name} must be in [0, 1]")
    if ANCHOR_WEIGHT_SCALE < 0.0 or not math.isfinite(ANCHOR_WEIGHT_SCALE):
        raise ValueError("--anchor-weight-scale must be finite and non-negative")
    USE_ANCHOR = (
        ANCHOR_P0 > 0.0 or ANCHOR_P1 > 0.0 or ANCHOR_WHEN_NEEDED
        or ANCHOR_BLOCKED_P > 0.0
    )
    # Slots per scene in the reward/loss tensors: G policy samples (+1 anchor slot).
    NS = GROUP_SIZE + (1 if USE_ANCHOR else 0)
    COMPONENT_FLOOR = (
        float(args.component_floor) if math.isfinite(float(args.component_floor)) else None
    )

    OBS_FRAMES = 15
    PRED_FRAMES = 15
    MAX_AGENTS = 10
    MAX_POLYLINES = 20

    # ── output directory ──────────────────────────────────────────────────────
    weight_dir = os.path.abspath(os.path.expanduser(args.weight_dir)) if args.weight_dir else os.path.join(SCRIPT_DIR, "weights_rl")
    os.makedirs(weight_dir, exist_ok=True)

    # ── auto-detect pretrained checkpoint ────────────────────────────────────
    ckpt_path = args.checkpoint
    if not ckpt_path:
        # Current goal training writes weights_avoid_cheap/. The retained local
        # epoch-71 checkpoint predates that layout and remains under weights/.
        # Search both without copying or rewriting either checkpoint.
        search_dirs = [
            os.path.join(SCRIPT_DIR, "weights"),               # local (epoch 71)
            os.path.join(SCRIPT_DIR, "weights_avoid_cheap"),   # alternate local
            os.path.join(os.environ.get("SCRATCH_ROOT", f"/scratch/{os.environ.get('USER', '')}"), "weights_avoid_cheap"),
        ]
        for d in search_dirs:
            if not os.path.exists(d):
                continue
            # Find the highest epoch checkpoint present
            found = sorted(
                glob.glob(os.path.join(d, "checkpoint_epoch_*.pt")),
                key=lambda p: int(re.search(r"checkpoint_epoch_(\d+)\.pt$", p).group(1)),
                reverse=True,
            )
            if found:
                ckpt_path = found[0]
                break

    # ── DDP / device setup ────────────────────────────────────────────────────
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    _seed_everything(int(args.seed) + rank)

    if is_distributed:
        backend = "gloo" if not torch.cuda.is_available() else "nccl"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size, timeout=datetime.timedelta(seconds=3600))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if rank == 0:
        print(f"🚀 avoid_fixed RL Post-Training | device={device} | world_size={world_size}")
        print(f"📂 Scenario dir  : {SCENARIO_DIR}")
        print(f"💾 Pretrained ckpt: {ckpt_path}")
        print(f"⚙️  G={GROUP_SIZE} | beta={BETA} | lr={LR} | epochs={EPOCHS}")
        print(
            f"🛡️  reward_v={REWARD_VERSION} | safety_gate={SAFETY_GATE} | "
            f"goal_clamp={GOAL_CLAMP_NORM} | min_group_std={MIN_GROUP_STD} | "
            f"temps={SAMPLE_TEMPS} | rollout_steps={ROLLOUT_STEPS} | skip={args.sample_skip_type} | "
            f"denoise_to_zero={args.denoise_to_zero} | seed={args.seed}"
        )
        print(
            f"🧭 anchor={USE_ANCHOR} | p={ANCHOR_P0}->{ANCHOR_P1} | "
            f"when_needed={ANCHOR_WHEN_NEEDED} | weight_scale={ANCHOR_WEIGHT_SCALE} | "
            f"jitter_m={ANCHOR_JITTER_M} | slots_per_scene={NS}"
        )
        print(
            f"🩹 fixes: state_signs={STATE_SIGNS} | map_mode={MAP_MODE} | train_encoder={TRAIN_ENCODER} (lr={ENCODER_LR}) | "
            f"bc_weight={BC_WEIGHT} filter={BC_FILTER} warmup_epochs={BC_WARMUP_EPOCHS} | "
            f"scene_labels={args.scene_labels} | weight_dir={weight_dir}"
        )

    # ── dataset / dataloader ─────────────────────────────────────────────────
    dataset = AISRasterRewardDataset(
        scenario_dir=SCENARIO_DIR,
        obs_frames=OBS_FRAMES,
        pred_frames=PRED_FRAMES,
        max_agents=MAX_AGENTS,
        max_polylines=MAX_POLYLINES,
        reward_raster_cell_size_m=args.reward_raster_cell_size_m,
        reward_raster_half_extent_m=args.reward_raster_half_extent_m,
        reward_land_margin_m=args.reward_land_margin_m,
        map_mode=MAP_MODE,
        map_crop_radius_m=args.map_crop_radius_m,
        map_tile_m=args.map_tile_m,
        expert_clear_check=True,                 # batch["expert_clear"]: exact-polygon expert check
        expert_clear_margin_m=args.reward_land_margin_m,
        clearance_raster=GUIDE_RASTER if NEED_CLEAR_SDF else None,   # batch["clear_sdf"]: guidance / v5 rule raster
    )
    if rank == 0:
        print(f"🧭 guidance {GUIDE} on {GUIDE_SLOTS}/{GROUP_SIZE} candidate slots"
              f"{' (eval-only: all)' if EVAL_ONLY and GUIDE_SLOTS else ''} | land rule {LAND_RULE}"
              f" | anchor v5 refine {args.anchor_v5_refine if LAND_RULE == 'v5' else 'off'}")
    STEPS_PER_EPOCH = int(args.steps_per_epoch)
    num_workers = int(os.environ.get("RL_NUM_WORKERS", "14"))
    loader_kwargs = dict(
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
        pin_memory=torch.cuda.is_available(),
        collate_fn=raster_reward_collate,
    )
    label_train_pools = label_eval_pools = None
    if args.scene_labels:
        label_train_pools, label_eval_pools, label_counts = _load_label_pools(
            args.scene_labels, dataset, float(args.label_holdout_frac))
        if rank == 0:
            print("🏷️  scene labels (train, held-out): "
                  + ", ".join(f"{k}={v[0]}/{v[1]}" for k, v in label_counts.items()))
    eval_subset = None
    if EVAL_ONLY and EVAL_CATEGORIES:
        _parts = []
        for _c in EVAL_CATEGORIES:                     # cap PER category so rare ones keep every scene
            _pool = label_eval_pools[_c]
            if int(args.eval_max_scenes) > 0 and _pool.size > int(args.eval_max_scenes):
                _pool = np.random.default_rng(0).choice(_pool, size=int(args.eval_max_scenes), replace=False)
            _parts.append(_pool)
            if rank == 0:
                print(f"📏 eval category {_c}: {_pool.size} held-out windows")
        eval_subset = np.sort(np.concatenate(_parts))
        if eval_subset.size == 0:
            raise ValueError(f"no held-out labelled windows in categories {EVAL_CATEGORIES}")
        # Same scenes, same order on every rank; rollout noise differs per rank (seed + rank),
        # so each scene gets world_size * G samples and every rank runs the same number of steps.
        sampler = None
        loader = DataLoader(torch.utils.data.Subset(dataset, eval_subset.tolist()),
                            batch_size=BATCH_SIZE, shuffle=False, drop_last=False, **loader_kwargs)
        if rank == 0:
            print(f"📏 fixed eval subset: {eval_subset.size} held-out windows in {EVAL_CATEGORIES} "
                  f"x {world_size} ranks x G={GROUP_SIZE}")
    elif (label_train_pools is not None or args.scene_pools) and not EVAL_ONLY:
        steps_for_sampler = STEPS_PER_EPOCH if STEPS_PER_EPOCH > 0 else max(1, len(dataset) // (BATCH_SIZE * world_size))
        if args.scene_pools:                       # v5 screened categories replace the old label categories
            label_train_pools, _miss, _held = _load_v5_pools(args.scene_pools, dataset, float(args.label_holdout_frac))
            if rank == 0:
                print(f"🏷️  v5 scene pools {args.scene_pools}: "
                      + ", ".join(f"{k}={v.size}" for k, v in label_train_pools.items())
                      + f" | not in dataset {_miss}, held-out dropped {_held}")
            _unknown = [k for k in SCENE_MIX if k not in label_train_pools]
            if _unknown:
                raise ValueError(f"--scene-mix names {_unknown} are not v5 pool names {list(label_train_pools)}")
        sampler = SceneMixSampler(label_train_pools, SCENE_MIX, steps_for_sampler * BATCH_SIZE,
                                  seed=int(args.seed), rank=rank)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, shuffle=False,
                            drop_last=True, **loader_kwargs)
        if rank == 0:
            print(f"🎲 scene mix {SCENE_MIX} (pools: " + ", ".join(sampler.names) + ")")
    else:
        sampler = DistributedSampler(dataset) if is_distributed else None
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=(len(dataset) >= BATCH_SIZE),
            **loader_kwargs,
        )

    # ── model ─────────────────────────────────────────────────────────────────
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
            print(f"💾 Loading pretrained weights from '{ckpt_path}' ...")
        ckpt = torch.load(ckpt_path, map_location=device)
        if "v2_state" in ckpt:
            raise RuntimeError(
                f"{ckpt_path} is a mid-training RESUME file (training-only source tag, no map_mode). Use its "
                f"standard export instead: <weights>_snapshots/checkpoint_epoch_<N>.pt (or checkpoint_best.pt)")
        validate_checkpoint(ckpt, allow_legacy=args.allow_legacy_checkpoint)
        model.load_state_dict(ckpt["model"], strict=True)
        ckpt_map_mode = (ckpt.get("map_mode")
                         or (ckpt.get("rl_config") or {}).get("map_mode") or "ring")
        if ckpt_map_mode != MAP_MODE:
            if EVAL_ONLY or not TRAIN_ENCODER:
                raise RuntimeError(
                    f"checkpoint was trained with map_mode={ckpt_map_mode!r} but --map-mode={MAP_MODE!r}; "
                    "a different map encoding needs --train-encoder (and normally --bc-warmup-epochs)")
            if rank == 0:
                print(f"🗺️  adapting checkpoint map_mode {ckpt_map_mode!r} -> {MAP_MODE!r} (encoder trainable)")
        if EVAL_ONLY and EVAL_USE_EMA:
            _ema_blob = ckpt.get("ema")
            if not (isinstance(_ema_blob, dict) and isinstance(_ema_blob.get("shadow"), dict)):
                raise RuntimeError("--eval-use-ema: checkpoint has no EMA state")
            model.load_state_dict(_ema_blob["shadow"], strict=True)
        if rank == 0:
            print(f"✅ Pretrained checkpoint loaded (epoch {ckpt.get('epoch')})")
    else:
        if rank == 0:
            print("⚠️  No pretrained checkpoint found — training from random init")

    # ── freeze scene encoder; train only the DiT decoder ────────────────────
    encoder_params = list(model.fallback_encoder.parameters())
    for p in encoder_params:
        p.requires_grad = TRAIN_ENCODER

    if is_distributed:
        if TRAIN_ENCODER:
            # The encoder runs outside the DDP forward (rollouts + loss share one encoding), so DDP
            # must not track it; its gradients are all-reduced by hand after backward.
            _ddp_ignore = (getattr(DDP, "_set_params_and_buffers_to_ignore_for_model", None)
                           or getattr(DDP, "_set_params_and_buffers_to_ignore_for_ddp"))
            _ddp_ignore(
                model,
                [f"fallback_encoder.{n}" for n, _ in model.fallback_encoder.named_parameters()]
                + [f"fallback_encoder.{n}" for n, _ in model.fallback_encoder.named_buffers()],
            )
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    raw_model = model.module if is_distributed else model
    raw_model.fallback_encoder.eval()

    ema = ExponentialMovingAverage(raw_model, decay=0.999)

    # ── auto-resume from existing RL checkpoint ───────────────────────────────
    rl_checkpoint_path = None
    latest_rl_epoch = 0
    for ckpt_file in sorted(glob.glob(os.path.join(weight_dir, "checkpoint_epoch_*.pt"))):
        m = re.search(r"checkpoint_epoch_(\d+)\.pt$", ckpt_file)
        if m:
            ep = int(m.group(1))
            if ep > latest_rl_epoch:
                latest_rl_epoch = ep
                rl_checkpoint_path = ckpt_file

    start_epoch = 1
    resume_ckpt = None
    if EVAL_ONLY:
        rl_checkpoint_path = None      # evaluate exactly the --checkpoint weights
    if rl_checkpoint_path and os.path.exists(rl_checkpoint_path):
        if rank == 0:
            print(f"🔄 Auto-resuming from '{rl_checkpoint_path}' ...")
        resume_ckpt = torch.load(rl_checkpoint_path, map_location=device)
        validate_checkpoint(resume_ckpt, allow_legacy=args.allow_legacy_checkpoint)
        raw_model.load_state_dict(resume_ckpt["model"], strict=True)
        if "ema" in resume_ckpt:
            _restore_ema(ema, resume_ckpt["ema"])
        start_epoch = resume_ckpt.get("epoch", 0) + 1
        if rank == 0:
            print(f"✅ Resuming from epoch {start_epoch}")

    # ── normalisers (same contract as root trainer) ───────────────────────────
    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
    ).to(device)
    map_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0],
        std=[2000.0, 2000.0],
    ).to(device)

    # ── diffusion schedule (cosine VP, same as root) ──────────────────────────
    alphas_cumprod = (
        torch.cos(
            ((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5
        ) ** 2
    )
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = torch.clip(1.0 - alphas_cumprod[1:] / alphas_cumprod[:-1], 1e-4, 0.9999)
    sde = NoiseScheduleVP(schedule="discrete", betas=betas)
    time_sampler = TimeSampler(
        sample_method="uniform", eps=1e-3
    )
    diffusion_sde = DiffusionSDE(
        sde=sde,
        time_sampler=time_sampler,
        sample_order=2,
        sample_skip_type=args.sample_skip_type,
        sample_method="multistep",
        denoise_to_zero=bool(args.denoise_to_zero),
    )

    # ── optimizer (decoder params only) ──────────────────────────────────────
    encoder_ids = {id(p) for p in encoder_params}
    param_groups = [{"params": [p for p in raw_model.parameters()
                                if p.requires_grad and id(p) not in encoder_ids], "lr": LR}]
    if TRAIN_ENCODER:
        param_groups.append({"params": encoder_params, "lr": ENCODER_LR})
    optimizer = torch.optim.AdamW(param_groups, lr=LR, weight_decay=1e-4)
    if resume_ckpt is not None and "optimizer" in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt["optimizer"])

    anchor_rng = np.random.default_rng(int(args.seed) + rank + 12345)
    KNOWN_REASONS = tuple(dict.fromkeys(
        ("goal_invalid",) + tuple(ANCHOR_REASONS) + ("detour_too_long", "expert_infeasible", "other")))

    def _sync_encoder_grads():
        """Average encoder gradients over ranks (the encoder is excluded from DDP)."""
        if not (TRAIN_ENCODER and is_distributed):
            return
        grads = []
        for p in encoder_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            grads.append(p.grad)
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat /= float(world_size)
        for g, f in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(f)

    _dump = None
    if os.environ.get("RL_DUMP_COMPONENTS"):
        _dump = {"path": os.environ["RL_DUMP_COMPONENTS"], "max": int(os.environ.get("RL_DUMP_MAX_SCENES", "512")),
                 "n": 0, "data": {}}

    def _encoder_rank_drift():
        """Max |encoder param sum| spread across ranks (should stay ~0 when grads are synced)."""
        if not (TRAIN_ENCODER and is_distributed):
            return 0.0
        with torch.no_grad():
            c = torch.stack([p.detach().double().sum() for p in encoder_params]).to(device)
            hi, lo = c.clone(), c.clone()
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            return float((hi - lo).abs().max().item())

    def _bc_mask(start_unclear, expert_clear, expert_v5_ok=None):
        """Scenes whose expert trajectory is imitated by the BC regulariser.  expert_v5_ok: [B] expert path satisfies
        the v5 rule (None where the scene geometry is not available, e.g. BC-only warm-up -> exact only)."""
        ok = torch.isfinite(ego_target_phys).flatten(1).all(dim=1) & ~start_unclear
        if BC_FILTER == "expert_clear":
            ok = ok & expert_clear
        elif BC_FILTER in ("exact", "v5"):
            ok = ok & expert_exact_scene
            if BC_FILTER == "v5" and expert_v5_ok is not None:
                ok = ok & expert_v5_ok
        return ok
    step_log_interval = max(1, int(os.environ.get("RL_STEP_LOG_INTERVAL", "1")))
    if rank == 0:
        print(f"\n🎯 Starting RL post-training for {EPOCHS} epochs (from epoch {start_epoch})")
        print(f"📝 Live RL log: {TRAIN_RL_LIVE_LOG_PATH}")
        print(f"📈 Step log interval: every {step_log_interval} step(s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Training loop
    # ─────────────────────────────────────────────────────────────────────────
    for epoch in (range(1, 2) if EVAL_ONLY else range(start_epoch, EPOCHS + 1)):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        model.train()
        # Encoder must stay in eval mode so its dropout does not corrupt the
        # on-policy scene context used for both rollout and the loss update.
        raw_model.fallback_encoder.eval()

        epoch_rl_loss = 0.0
        epoch_mean_reward = 0.0
        steps_count = 0
        skipped_batches = 0
        skipped_updates = 0
        reward_failures = 0
        nonfinite_losses = 0
        epoch_stats = {
            "safe_sample": 0.0, "safe_group": 0.0, "crossing": 0.0, "rule_viol": 0.0,
            "anchor_n": 0.0, "anchor_v5_pre": 0.0, "anchor_v5_post": 0.0,
            "active_group": 0.0, "ess": 0.0, "spread": 0.0, "n": 0,
            "anc_exists": 0.0, "anc_safe": 0.0, "anc_inject": 0.0,
            "anc_rescue": 0.0, "anc_share": 0.0,
            "geo_valid": 0.0, "anc_fail_geo_ok": 0.0,
            "cross_feas": 0.0, "cross_infeas": 0.0,
            "pol_reward": 0.0, "pol_reward_feas": 0.0, "pol_cross_all": 0.0,
            # scene-count sums (exact ratios over the epoch, not mean of batch ratios)
            "sc_total": 0.0, "sc_blocked": 0.0, "sc_start_unclear": 0.0,
            "sc_goal_unclear": 0.0, "sc_cross_blocked": 0.0, "sc_cross_open": 0.0,
            "sc_anchor_blocked": 0.0, "sc_anchor_safe_blocked": 0.0,
            "sc_polsafe_blocked": 0.0, "sc_rescued_blocked": 0.0,
            "sc_cross_start_unclear": 0.0,
            "sc_detour": 0.0, "sc_cross_detour": 0.0, "sc_anchor_detour": 0.0,
            "sc_anchor_safe_detour": 0.0, "sc_polsafe_detour": 0.0, "sc_rescued_detour": 0.0,
            "sc_expert_clear": 0.0, "sc_detour_ec": 0.0, "sc_anchor_detour_ec": 0.0,
            "sc_cross_detour_ec": 0.0,
            "bc_loss": 0.0, "bc_frac": 0.0, "bc_steps": 0.0, "bc_v5_drop": 0.0,
            "unsafe_rank_rows": 0.0, "goal_geo_valid": 0.0, "gnorm_rl": 0.0, "gnorm_bc": 0.0, "gnorm_n": 0.0,
        }
        for _tag in GOAL_TAGS:
            for _k in GOAL_STATS:
                epoch_stats[f"{_k}_{_tag}"] = 0.0
        # Fixed key set on every rank (stats are all-reduced by sorted key).
        reason_counts = {k: 0.0 for k in KNOWN_REASONS}
        reason_counts_blocked = dict(reason_counts)
        reason_counts_detour = dict(reason_counts)
        anchor_prob_now = ANCHOR_P0 + (ANCHOR_P1 - ANCHOR_P0) * min(
            1.0, (epoch - 1) / max(1, EPOCHS - 1)
        )

        max_steps = (
            (0 if eval_subset is not None else int(args.eval_steps)) if EVAL_ONLY
            else STEPS_PER_EPOCH
        )
        total_steps = min(len(loader), max_steps) if max_steps > 0 else len(loader)
        for step, batch in enumerate(loader, 1):
            if max_steps > 0 and step > max_steps:
                break

            # ── unpack batch ─────────────────────────────────────────────────
            ego_target_phys = batch["ego_target"].to(device, non_blocking=True)
            if "expert_clear" not in batch:
                raise KeyError("dataset must emit expert_clear (expert_clear_check=True)")
            expert_exact_scene = batch["expert_clear"].to(device, non_blocking=True).bool().reshape(-1)
            local_goal = batch.get(
                "local_goal", ego_target_phys[:, -1, :2]
            ).to(device, non_blocking=True)

            dt = batch.get("dt")
            dt = (
                dt.to(device, non_blocking=True).float()
                if dt is not None
                else torch.full((ego_target_phys.shape[0],), 10.0, device=device)
            )

            # Future agent tensors are required for the maritime reward.
            if "agents_future" not in batch or "agent_future_mask" not in batch:
                raise KeyError(
                    "RL training requires 'agents_future' and 'agent_future_mask' "
                    "in each batch. Check that preparedataset.py emits both fields."
                )
            agents_future_raw = batch["agents_future"].to(device, non_blocking=True)
            agent_future_mask = batch["agent_future_mask"].to(device, non_blocking=True).bool()
            map_lines_raw = batch["map_lines"].to(device, non_blocking=True)
            required_raster_keys = (
                "reward_land_sdf", "reward_geodesic", "reward_raster_origin",
                "reward_raster_cell_size", "reward_geodesic_valid",
            )
            missing_raster_keys = [key for key in required_raster_keys if key not in batch]
            if missing_raster_keys:
                raise KeyError(
                    "RL reward requires full-resolution raster fields; missing "
                    + ", ".join(missing_raster_keys)
                )
            reward_land_sdf = batch["reward_land_sdf"].to(device, non_blocking=True)
            reward_geodesic = batch["reward_geodesic"].to(device, non_blocking=True)
            reward_raster_origin = batch["reward_raster_origin"].to(device, non_blocking=True)
            reward_raster_cell_size = batch["reward_raster_cell_size"].to(
                device, non_blocking=True
            )
            reward_geodesic_valid = batch["reward_geodesic_valid"].to(
                device, non_blocking=True
            )

            initial_state_raw = batch["ego_history"][:, -1].to(device, non_blocking=True).float()
            initial_velocity = initial_state_raw[:, 2:4]
            initial_heading = initial_state_raw[:, 4]
            initial_yaw_rate = initial_state_raw[:, 5]

            # Convert future agent features to reward contract
            # [B, N, T, 7] -> [B, N, T, 6]  (x, y, vx, vy, cos_h, sin_h)
            agents_rep = _raw_future_agents_to_reward_features(agents_future_raw)

            # ── normalise context for the encoder ────────────────────────────
            ego_hist = state_normalizer.normalize(
                batch["ego_history"].to(device, non_blocking=True)
            )
            agents = state_normalizer.normalize(
                batch["agents_history"].to(device, non_blocking=True)
            )
            map_lines = map_normalizer.normalize(map_lines_raw)
            agent_mask = batch["agent_mask"].to(device, non_blocking=True)
            map_mask = batch["map_mask"].to(device, non_blocking=True)
            map_point_mask = batch.get("map_point_mask")
            if map_point_mask is None:
                map_point_mask = torch.zeros(
                    map_lines.shape[:-1], dtype=torch.bool, device=device
                )
            else:
                map_point_mask = map_point_mask.to(device, non_blocking=True)

            inputs_bad = not (torch.isfinite(ego_hist).all() and torch.isfinite(map_lines).all())
            if _global_sum(float(inputs_bad), device, is_distributed) > 0:
                # Every rank skips together; a one-rank skip would deadlock DDP.
                skipped_batches += 1
                continue

            B = ego_hist.shape[0]
            goal_norm = normalize_xy(local_goal, state_normalizer)
            if GOAL_CLAMP_NORM > 0.0:
                # Same conditioning contract as train_goal.py and inference.
                # The reward below still uses the unclamped physical goal.
                goal_norm = clamp_normalized_goal(goal_norm, max_norm=GOAL_CLAMP_NORM)

            dim_state = ego_hist.shape[-1]
            proprio = torch.cat(
                [
                    ego_hist[:, -1, :],
                    torch.zeros((B, max(0, config.dim_y - dim_state)), device=device),
                ],
                dim=-1,
            )[:, : config.dim_y]

            # ── 1. encode scene (grad only when the encoder is trainable) ─────
            raw_model.fallback_encoder.eval()       # no dropout: rollout and loss see one context
            with (torch.enable_grad() if (TRAIN_ENCODER and not EVAL_ONLY) else torch.no_grad()):
                enc_out = raw_model.fallback_encoder(
                    ego_hist, agents, map_lines, agent_mask, map_mask,
                    goal=goal_norm, map_point_mask=map_point_mask,
                )
            enc_hidden = enc_out.last_hidden_state
            enc_mask = enc_out.attention_mask
            enc_hidden_ng = enc_hidden.detach()

            # ── BC-only warm-up epochs: supervised loss on filtered expert data, no rollouts ──
            if (not EVAL_ONLY) and epoch <= BC_WARMUP_EPOCHS:
                with torch.no_grad():
                    _, start_unclear_scene, _ = _scene_geometry_flags(
                        reward_land_sdf, reward_raster_origin, reward_raster_cell_size, local_goal)
                    expert_clear_scene = _expert_clear_flags(
                        reward_land_sdf, reward_raster_origin, reward_raster_cell_size,
                        ego_target_phys[:, :, :2])
                    bc_mask = _bc_mask(start_unclear_scene, expert_clear_scene)
                bc_target = state_normalizer.normalize(torch.nan_to_num(ego_target_phys))[:, :, 2:6]
                bc_noisy, bc_tc, bc_tdict = diffusion_sde.sample(bc_target)
                bc_out = model(
                    action_with_noise=bc_noisy, time=diffusion_sde.model_input_time(bc_tc),
                    proprio=proprio, encoder_hidden_states=enc_hidden, attention_mask=enc_mask,
                )
                pred_bc = torch.nan_to_num(bc_out.prediction.float())
                per_bc = _bc_per_sample_loss(pred_bc, bc_tdict["x_start"], state_normalizer, dt,
                                             torch.nan_to_num(ego_target_phys[:, :, :2]), local_goal)
                m_bc = bc_mask.float()
                loss_bc = (per_bc * m_bc).sum() / m_bc.sum().clamp_min(1.0)
                loss_total = BC_WEIGHT * loss_bc
                bc_global = _global_sum(float(m_bc.sum().item()), device, is_distributed)
                optimizer.zero_grad(set_to_none=True)
                loss_total.backward()
                _sync_encoder_grads()
                if bc_global > 0 and torch.isfinite(loss_total):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    ema.update(raw_model)
                else:
                    optimizer.zero_grad(set_to_none=True)
                    skipped_updates += 1
                epoch_stats["bc_loss"] += float(loss_bc.item())
                epoch_stats["bc_frac"] += float(m_bc.mean().item())
                epoch_stats["bc_steps"] += 1.0
                epoch_rl_loss += float(loss_total.item())
                steps_count += 1
                if rank == 0 and (step == 1 or step % step_log_interval == 0):
                    print(f"   [BC warm-up {epoch:02d}][Step {step:04d}/{total_steps}] "
                          f"BC: {loss_bc.item():.4f} | imitated: {m_bc.mean().item():.2f}")
                continue

            # ── 2. policy rollout: sample G candidates per scenario ───────────
            with torch.no_grad():
                enc_rep  = enc_hidden_ng.repeat_interleave(GROUP_SIZE, dim=0)
                prop_rep = proprio.repeat_interleave(GROUP_SIZE, dim=0)
                mask_rep = enc_mask.repeat_interleave(GROUP_SIZE, dim=0)
                local_goal_rep        = local_goal.repeat_interleave(NS, dim=0)
                agent_mask_rep        = agent_mask.repeat_interleave(NS, dim=0)
                agent_future_mask_rep = agent_future_mask.repeat_interleave(NS, dim=0)
                land_sdf_rep          = reward_land_sdf.repeat_interleave(NS, dim=0)
                geodesic_rep          = reward_geodesic.repeat_interleave(NS, dim=0)
                raster_origin_rep     = reward_raster_origin.repeat_interleave(NS, dim=0)
                raster_cell_rep       = reward_raster_cell_size.repeat_interleave(NS)
                geodesic_valid_rep    = reward_geodesic_valid.repeat_interleave(NS)
                agents_rep_grouped    = agents_rep.repeat_interleave(NS, dim=0)
                initial_velocity_rep  = initial_velocity.repeat_interleave(NS, dim=0)
                initial_heading_rep   = initial_heading.repeat_interleave(NS, dim=0)
                initial_yaw_rate_rep  = initial_yaw_rate.repeat_interleave(NS, dim=0)
                dt_rep                = dt.repeat_interleave(NS)

                # Deterministic with respect to model state (eval mode, no
                # dropout); stochastic across candidates via initial noise.
                model.eval()
                raw_model.fallback_encoder.eval()
                if NEED_CLEAR_SDF:
                    # scene geometry for guidance and the v5 land rule: same raster, tiers and goal corridor as eval
                    g_sdf = batch["clear_sdf"].to(device, non_blocking=True).float()
                    g_L = effective_length(batch["ego_length"].to(device, non_blocking=True).float())
                    g_r = hull_radius(g_L)
                    g_clr_fn = lambda sdf_: (lambda pts: sample_clearance(sdf_, pts, GUIDE_RASTER["half_extent_m"],
                                                                         GUIDE_RASTER["cell_size_m"]))
                    g_d0 = g_clr_fn(g_sdf)(torch.zeros(B, 1, 2, device=device))[:, 0]
                    g_tier = tier_from_start_clearance(g_d0, g_L)
                    g_goal = local_goal.float()
                    g_gc = g_clr_fn(g_sdf)(g_goal[:, None])[:, 0] - g_r
                    g_gclr = torch.where((g_tier > 0) & (g_gc < tier_buffer(g_L, g_tier)), g_gc,
                                         torch.full_like(g_gc, float("inf")))
                try:
                    gen_policy = None
                    groups = [(t, gd) for t in sorted(set(SAMPLE_TEMPS)) for gd in (False, True)]
                    for temp, guided in groups:
                        slot_list = [g for g, t in enumerate(SAMPLE_TEMPS)
                                     if t == temp and (g >= GROUP_SIZE - GUIDE_SLOTS) == guided]
                        if not slot_list:
                            continue
                        slots = torch.tensor(slot_list, device=device, dtype=torch.long)
                        idx = (
                            torch.arange(B, device=device)[:, None] * GROUP_SIZE
                            + slots[None, :]
                        ).reshape(-1)
                        x0_guide = None
                        if guided:
                            sc = idx // GROUP_SIZE
                            x0_guide = guidance.land_guide(
                                GUIDE, g_clr_fn(g_sdf[sc]), g_L[sc], g_tier[sc], g_goal[sc], g_gclr[sc],
                                dt[sc], state_normalizer, 4)
                        part = raw_model.generate(
                            diffusion_sde=diffusion_sde,
                            encoder_hidden_states=enc_rep[idx],
                            proprio=prop_rep[idx],
                            attention_mask=mask_rep[idx],
                            steps=ROLLOUT_STEPS,
                            sample_temperature=float(temp),
                            x0_guide=x0_guide,
                        )
                        if gen_policy is None:
                            gen_policy = part.new_empty(
                                (B * GROUP_SIZE,) + tuple(part.shape[1:])
                            )
                        gen_policy[idx] = part
                finally:
                    model.train()
                    raw_model.fallback_encoder.eval()

                # A non-finite sample is unsafe by definition; zero it so the
                # reward and loss stay finite and every rank keeps in step.
                finite_policy = torch.isfinite(gen_policy).flatten(1).all(dim=1).reshape(
                    B, GROUP_SIZE
                )
                gen_policy = torch.nan_to_num(
                    gen_policy, nan=0.0, posinf=0.0, neginf=0.0
                )
                gen_policy = gen_policy.reshape(B, GROUP_SIZE, *gen_policy.shape[1:])

                # Exploration slot: a planner-free anchor (shortest safe path on
                # the reward's own geodesic raster).  Whether it is *used* is
                # decided after scoring; unused slots carry zero weight.
                anchor_exists = torch.zeros(B, dtype=torch.bool, device=device)
                anchor_reasons = []
                blocked_scene, start_unclear_scene, goal_unclear_scene = _scene_geometry_flags(
                    reward_land_sdf, reward_raster_origin, reward_raster_cell_size,
                    local_goal,
                )
                expert_clear_scene = _expert_clear_flags(
                    reward_land_sdf, reward_raster_origin, reward_raster_cell_size,
                    ego_target_phys[:, :, :2],
                )
                if USE_ANCHOR:
                    anchor_norm, anchor_exists, anchor_reasons = _build_anchor_batch(
                        reward_geodesic, reward_land_sdf, reward_raster_origin,
                        reward_raster_cell_size, reward_geodesic_valid, local_goal,
                        dt, initial_heading, state_normalizer,
                        horizon=PRED_FRAMES, jitter_m=ANCHOR_JITTER_M,
                        v_max=ANCHOR_SPEED_MAX, rng=anchor_rng,
                    )
                    if ANCHOR_SKIP_EXPERT_INFEASIBLE or ANCHOR_MAX_DETOUR_RATIO > 0.0:
                        anchor_exists, anchor_reasons = _filter_anchors(
                            anchor_exists, anchor_reasons,
                            expert_clear=expert_clear_scene,
                            detour_ratio=_anchor_detour_ratio(
                                reward_geodesic, reward_raster_origin, reward_raster_cell_size, local_goal),
                            skip_expert_infeasible=ANCHOR_SKIP_EXPERT_INFEASIBLE,
                            max_detour_ratio=ANCHOR_MAX_DETOUR_RATIO,
                        )
                    anchor_reasons = [r if r in KNOWN_REASONS else "other" for r in anchor_reasons]
                    if LAND_RULE == "v5" and ANCHOR_REFINE.on and bool(anchor_exists.any()):
                        # v5-aware anchor: push the geodesic route out to the tier buffer / goal corridor
                        _aclr = g_clr_fn(g_sdf)
                        _aw = lambda a: normalized_velocity_to_physical_waypoints(
                            a.float(), state_normalizer, dt, detach_window_size=a.shape[1])
                        _ex = anchor_exists.float()
                        _m0 = guidance.rule_margin(_aw(anchor_norm), _aclr, g_L, g_tier, g_goal, g_gclr)
                        _refine = guidance.land_guide(ANCHOR_REFINE, _aclr, g_L, g_tier, g_goal, g_gclr, dt,
                                                      state_normalizer, 4)
                        anchor_norm = torch.where(anchor_exists[:, None, None],
                                                  _refine(anchor_norm.float()), anchor_norm.float())
                        _m1 = guidance.rule_margin(_aw(anchor_norm), _aclr, g_L, g_tier, g_goal, g_gclr)
                        _na = float(_ex.sum().item())
                        epoch_stats["anchor_n"] += _na
                        epoch_stats["anchor_v5_pre"] += float(((_m0 >= 0).float() * _ex).sum().item())
                        epoch_stats["anchor_v5_post"] += float(((_m1 >= 0).float() * _ex).sum().item())
                    wildcard = torch.where(
                        anchor_exists[:, None, None],
                        anchor_norm.to(gen_policy.dtype),
                        gen_policy[:, 0],
                    )
                    gen_actions = torch.cat([gen_policy, wildcard[:, None]], dim=1)
                    finite_all = torch.cat(
                        [finite_policy, torch.ones(B, 1, dtype=torch.bool, device=device)],
                        dim=1,
                    )
                else:
                    gen_actions = gen_policy
                    finite_all = finite_policy
                gen_actions = gen_actions.reshape(B * NS, *gen_actions.shape[2:])
                gen_finite = finite_all.reshape(-1)

                # Integrate velocities -> physical waypoints [B*G, T, 2]
                pred_wpt = normalized_velocity_to_physical_waypoints(
                    gen_actions, state_normalizer, dt_rep, detach_window_size=3
                )
                physical_actions = _physical_policy_actions(gen_actions, state_normalizer)
                # Full 4-channel trajectory: [x, y, heading, yaw_rate] in metres/radians
                pred_traj_4d = torch.cat([pred_wpt, physical_actions[..., 2:4]], dim=-1)

                # ── 3. reward evaluation ──────────────────────────────────────
                rule_kw = {}
                if LAND_RULE == "v5":
                    _sc = torch.arange(B, device=device).repeat_interleave(NS)
                    _rm, _rd = guidance.rule_terms(pred_wpt.float(), g_clr_fn(g_sdf[_sc]), g_L[_sc], g_tier[_sc],
                                                   g_goal[_sc], g_gclr[_sc], 4)
                    rule_kw = {"rule_margin_m": _rm, "rule_deficit": _rd}
                try:
                    raw_rewards, reward_info = compute_maritime_rewards(
                        pred_trajectories=pred_traj_4d,
                        local_goals=local_goal_rep,
                        surrounding_agents=agents_rep_grouped,
                        agent_mask=agent_mask_rep,
                        agent_time_mask=agent_future_mask_rep,
                        # Land safety is deliberately independent of the encoder's
                        # capped/resampled map tensor.
                        land_sdf=land_sdf_rep,
                        geodesic_cost=geodesic_rep,
                        raster_origin_xy=raster_origin_rep,
                        raster_cell_size_m=raster_cell_rep,
                        geodesic_valid=geodesic_valid_rep,
                        dt=dt_rep,
                        initial_velocity=initial_velocity_rep,
                        initial_heading=initial_heading_rep,
                        initial_yaw_rate=initial_yaw_rate_rep,
                        component_floor=COMPONENT_FLOOR,
                        return_components=True,
                        **rule_kw,
                    )  # shape: [B * G]
                except FloatingPointError as exc:
                    # Treat as "no usable signal" for this batch rather than
                    # crashing one rank and hanging the others.
                    reward_failures += 1
                    live_print(f"⚠️  reward failure ({exc}); batch gets zero weight")
                    raw_rewards = torch.zeros(
                        B * NS, device=device, dtype=pred_traj_4d.dtype
                    )
                    reward_info = None

                # Reshape to [B, G] for group-relative normalization
                if GOAL_METRIC_W > 0.0:
                    _end_err = torch.linalg.norm(
                        pred_wpt[:, -1, :2] - local_goal_rep[:, :2].to(pred_wpt.dtype), dim=-1)
                    if GOAL_METRIC == "geodesic" and reward_info is not None:
                        _geo = reward_info["geodesic_end_m"].to(_end_err.dtype)
                        _ok = reward_info["geodesic_valid"].bool() & torch.isfinite(_geo)
                        epoch_stats["goal_geo_valid"] += float(_ok.float().mean().item())
                        _end_err = torch.where(_ok, _geo, _end_err)
                    raw_rewards = raw_rewards - GOAL_METRIC_W * (_end_err / 100.0).to(raw_rewards.dtype)
                rewards_2d = raw_rewards.reshape(B, NS)

                # Safety gate: crossing land / leaving the raster / NaN output
                # are never reinforced, however "least bad" they are.
                if reward_info is None:
                    unsafe_flat = torch.ones(
                        B * NS, dtype=torch.bool, device=device
                    )
                else:
                    unsafe_flat = (
                        reward_info["crossing_flag"]
                        | reward_info["rule_violation"]          # v5 buffer rule (all False under legacy)
                        | reward_info["out_of_raster_flag"]
                        | ~gen_finite
                    )
                safe_2d = (~unsafe_flat).reshape(B, NS)
                if SAFETY_GATE:
                    valid_2d = safe_2d.clone()
                else:
                    valid_2d = torch.ones_like(rewards_2d, dtype=torch.bool)

                # Decide whether the anchor trains this scene: with probability
                # p, and always when no policy sample is safe.  It must itself
                # be safe under the same reward geometry.
                policy_safe_count = safe_2d[:, :GROUP_SIZE].sum(dim=1)
                anchor_inject = torch.zeros(B, dtype=torch.bool, device=device)
                anchor_safe = torch.zeros(B, dtype=torch.bool, device=device)
                weight_scale = None
                if USE_ANCHOR:
                    anchor_safe = safe_2d[:, GROUP_SIZE] & anchor_exists
                    chance = torch.rand(B, device=device) < anchor_prob_now
                    if ANCHOR_BLOCKED_P > 0.0:
                        # Detour scenes are exactly where group-relative weighting
                        # cannot discover the route on its own.
                        chance = chance | (
                            blocked_scene
                            & (torch.rand(B, device=device) < ANCHOR_BLOCKED_P)
                        )
                    needed = (
                        policy_safe_count == 0 if ANCHOR_WHEN_NEEDED
                        else torch.zeros_like(anchor_safe)
                    )
                    anchor_inject = anchor_safe & (chance | needed)
                    valid_2d = torch.cat(
                        [valid_2d[:, :GROUP_SIZE], anchor_inject[:, None]], dim=1
                    )
                    # Cap the planner's pull whenever the policy has safe samples
                    # of its own; a lone safe anchor keeps full strength.
                    anchor_scale = torch.where(
                        policy_safe_count > 0,
                        torch.full((B,), ANCHOR_WEIGHT_SCALE, device=device),
                        torch.ones(B, device=device),
                    )
                    weight_scale = torch.cat(
                        [torch.ones(B, GROUP_SIZE, device=device), anchor_scale[:, None]],
                        dim=1,
                    )

                # Least-bad pull: scenes where nothing is eligible (no safe policy rollout, no
                # injected anchor) otherwise give no signal at all.  Rank their in-raster, finite
                # crossing rollouts by penetration depth (shallower = better; the total reward is
                # dominated by traffic there) and train toward them at reduced weight.
                rank_rewards = rewards_2d
                gate_2d = valid_2d.clone()          # safety-gated eligibility, for statistics only
                unsafe_rows = torch.zeros(B, dtype=torch.bool, device=device)
                if UNSAFE_RANK_W > 0.0 and reward_info is not None and not EVAL_ONLY:
                    _cand = ((reward_info["crossing_flag"] | reward_info["rule_violation"])
                             & ~reward_info["out_of_raster_flag"] & gen_finite).reshape(B, NS)
                    _cand[:, GROUP_SIZE:] = False                      # never the anchor slot
                    unsafe_rows = (valid_2d.sum(dim=1) == 0) & (_cand.sum(dim=1) >= 1)
                    if bool(unsafe_rows.any()):
                        # Severity in metres: r_land compresses the 4-8 m depth spread below
                        # --min-group-std, so ~70% of such rows would tie (diagnose_rl_weighting).
                        _depth = reward_info["penetration_depth_max"]
                        if "rule_margin_m" in rule_kw:     # v5: buffer shortfall in metres + physical penetration
                            _depth = _depth + torch.relu(-torch.nan_to_num(rule_kw["rule_margin_m"], posinf=0.0))
                        _sev = (-_depth.reshape(B, NS) / 10.0).to(rewards_2d.dtype)
                        rank_rewards = torch.where(unsafe_rows[:, None], _sev, rewards_2d)
                        valid_2d = torch.where(unsafe_rows[:, None], _cand, valid_2d)
                        _ws = torch.where(unsafe_rows[:, None], torch.full_like(rewards_2d, UNSAFE_RANK_W),
                                          torch.ones_like(rewards_2d))
                        weight_scale = _ws if weight_scale is None else weight_scale * _ws
                epoch_stats["unsafe_rank_rows"] += float(unsafe_rows.float().mean().item())

                # Optional diagnostic dump (RL_DUMP_COMPONENTS=/path.npz, RL_DUMP_MAX_SCENES=N):
                # per-sample reward components, so one can see which terms rank safe samples.
                if _dump is not None and rank == 0 and reward_info is not None and _dump["n"] < _dump["max"]:
                    _end = pred_wpt.reshape(B, NS, *pred_wpt.shape[1:])[:, :, -1, :2]
                    _rec = {k: v.detach().reshape(B, NS).float().cpu().numpy() for k, v in reward_info.items()
                            if torch.is_tensor(v) and v.numel() == B * NS}
                    _rec["total"] = rewards_2d.detach().float().cpu().numpy()
                    _rec["safe"] = safe_2d.detach().cpu().numpy()
                    _rec["goal_err_m"] = torch.linalg.norm(
                        _end - local_goal[:, None, :2].to(_end.dtype), dim=-1).detach().cpu().numpy()
                    _rec["goal_m"] = np.repeat(torch.linalg.norm(local_goal[:, :2], dim=-1).cpu().numpy()[:, None], NS, 1)
                    _rec["blocked"] = np.repeat(blocked_scene.cpu().numpy()[:, None], NS, 1)
                    _rec["anchor_slot"] = np.repeat((np.arange(NS) >= GROUP_SIZE)[None], B, 0)
                    for _k, _v in _rec.items():
                        _dump["data"].setdefault(_k, []).append(_v)
                    _dump["n"] += B
                    if _dump["n"] >= _dump["max"]:
                        np.savez(_dump["path"], **{k: np.concatenate(v) for k, v in _dump["data"].items()})
                        print(f"🧾 dumped reward components of {_dump['n']} scenes to {_dump['path']}")

                # Diversity diagnostic (policy samples only): mean pairwise
                # endpoint distance within a group.
                finals = pred_wpt.reshape(B, NS, *pred_wpt.shape[1:])[
                    :, :GROUP_SIZE, -1
                ]
                spread = (
                    torch.cdist(finals, finals).sum(dim=(1, 2))
                    / (GROUP_SIZE * (GROUP_SIZE - 1))
                ).mean()

            # ── 4. RL-Hybrid loss (Eq. 9 of HDP paper) + filtered expert BC ───
            # Decoder-update tensors cover every slot (policy + anchor); they carry encoder
            # gradients when --train-encoder is on.
            enc_ns = enc_hidden.repeat_interleave(NS, dim=0)
            prop_ns = proprio.repeat_interleave(NS, dim=0)
            mask_ns = enc_mask.repeat_interleave(NS, dim=0)
            # Add fresh noise to the sampled (clean) actions; get x_start target.
            action_with_noise, time_continuous, target_dict = diffusion_sde.sample(gen_actions)
            time_t = diffusion_sde.model_input_time(time_continuous)
            n_rl = action_with_noise.shape[0]
            use_bc = BC_WEIGHT > 0.0 and not EVAL_ONLY
            fwd = dict(action_with_noise=action_with_noise, time=time_t, proprio=prop_ns,
                       encoder_hidden_states=enc_ns, attention_mask=mask_ns)
            if use_bc:
                # One DDP forward for both terms (two forwards before one backward breaks DDP).
                _v5_ok = None
                if BC_FILTER == "v5" and NEED_CLEAR_SDF:
                    with torch.no_grad():                 # same v5 check the reward applies to rollouts
                        _em, _ = guidance.rule_terms(torch.nan_to_num(ego_target_phys[:, :, :2]).float(),
                                                     g_clr_fn(g_sdf), g_L, g_tier, g_goal, g_gclr, 4)
                        _v5_ok = _em >= 0.0
                bc_mask = _bc_mask(start_unclear_scene, expert_clear_scene, _v5_ok)
                if _v5_ok is not None:
                    epoch_stats["bc_v5_drop"] += float(
                        (_bc_mask(start_unclear_scene, expert_clear_scene) & ~_v5_ok).float().mean().item())
                bc_target = state_normalizer.normalize(torch.nan_to_num(ego_target_phys))[:, :, 2:6]
                bc_noisy, bc_tc, bc_tdict = diffusion_sde.sample(bc_target)
                fwd = dict(
                    action_with_noise=torch.cat([action_with_noise, bc_noisy.to(action_with_noise.dtype)]),
                    time=torch.cat([time_t, diffusion_sde.model_input_time(bc_tc).to(time_t.dtype)]),
                    proprio=torch.cat([prop_ns, proprio]),
                    encoder_hidden_states=torch.cat([enc_ns, enc_hidden]),
                    attention_mask=torch.cat([mask_ns, enc_mask]),
                )
            output = model(**fwd)

            prediction_all = output.prediction.float()
            prediction = prediction_all[:n_rl]
            target_x0 = target_dict["x_start"].float()
            if torch.isfinite(prediction).all() and torch.isfinite(target_x0).all():
                loss_rl, wstats = reward_weighted_diffusion_loss(
                    pred=prediction,
                    target=target_x0,
                    rewards=rank_rewards,
                    beta=BETA,
                    W=3,
                    omega=0.1,
                    discard_identical_groups=True,
                    state_normalizer=state_normalizer,
                    dt=dt_rep,
                    valid_mask=valid_2d,
                    min_group_std=MIN_GROUP_STD,
                    weight_scale=weight_scale,
                    return_stats=True,
                )
            else:
                # Keep the autograd graph (so DDP stays in step) but carry no signal.
                nonfinite_losses += 1
                loss_rl = torch.nan_to_num(prediction).sum() * 0.0
                wstats = {
                    "active_groups": torch.zeros((), device=device),
                    "ess_mean": torch.zeros((), device=device),
                }

            loss_total = loss_rl
            bc_global = 0.0
            if use_bc:
                pred_bc = prediction_all[n_rl:]
                m_bc = bc_mask.float()
                if torch.isfinite(pred_bc).all():
                    per_bc = _bc_per_sample_loss(pred_bc, bc_tdict["x_start"], state_normalizer, dt,
                                                 torch.nan_to_num(ego_target_phys[:, :, :2]), local_goal)
                    loss_bc = (per_bc * m_bc).sum() / m_bc.sum().clamp_min(1.0)
                else:
                    loss_bc = torch.nan_to_num(pred_bc).sum() * 0.0
                    m_bc = torch.zeros_like(m_bc)
                loss_total = loss_rl + BC_WEIGHT * loss_bc
                bc_global = _global_sum(float(m_bc.sum().item()), device, is_distributed)
                epoch_stats["bc_loss"] += float(loss_bc.item())
                epoch_stats["bc_frac"] += float(m_bc.mean().item())
                epoch_stats["bc_steps"] += 1.0

            # Decide jointly whether any rank has signal; skip the optimizer
            # (momentum and weight decay would otherwise still move weights).
            active_global = _global_sum(
                float(wstats["active_groups"].item()), device, is_distributed
            )
            if (GRAD_SPLIT_EVERY > 0 and not is_distributed and not EVAL_ONLY and use_bc
                    and step % GRAD_SPLIT_EVERY == 0):
                _params = [p for p in raw_model.parameters() if p.requires_grad]
                _norms = []
                for _term in (loss_rl, BC_WEIGHT * loss_bc):
                    _g = torch.autograd.grad(_term, _params, retain_graph=True, allow_unused=True)
                    _norms.append(float(torch.sqrt(sum((g.float() ** 2).sum() for g in _g if g is not None)).item()))
                epoch_stats["gnorm_rl"] += _norms[0]
                epoch_stats["gnorm_bc"] += _norms[1]
                epoch_stats["gnorm_n"] += 1.0
                print(f"   🧮 grad norm | RL {_norms[0]:.4f} | {BC_WEIGHT}*BC {_norms[1]:.4f} | "
                      f"BC/RL {(_norms[1] / _norms[0]) if _norms[0] > 0 else float('inf'):.2f}")
            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()       # always backward: keeps DDP collectives aligned
            if not EVAL_ONLY:
                _sync_encoder_grads()
            if EVAL_ONLY:
                optimizer.zero_grad(set_to_none=True)     # evaluation: never update weights
            elif active_global > 0 or bc_global > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ema.update(raw_model)
            else:
                optimizer.zero_grad(set_to_none=True)
                skipped_updates += 1

            n_groups = float(B)
            epoch_stats["safe_sample"] += float(gate_2d.float().mean().item())
            epoch_stats["safe_group"] += float(gate_2d.any(dim=1).float().mean().item())
            epoch_stats["crossing"] += (
                float(reward_info["crossing_flag"].float().mean().item())
                if reward_info is not None else 1.0
            )
            epoch_stats["rule_viol"] += (
                float(reward_info["rule_violation"].float().mean().item())
                if reward_info is not None else 1.0
            )
            epoch_stats["active_group"] += float(wstats["active_groups"].item()) / n_groups
            epoch_stats["ess"] += float(wstats["ess_mean"].item())
            epoch_stats["spread"] += float(spread.item())
            weights_seen = wstats.get("weights")
            anchor_share = 0.0
            if USE_ANCHOR and weights_seen is not None:
                anchor_share = float(
                    (weights_seen[:, GROUP_SIZE].sum()
                     / weights_seen.sum().clamp_min(1.0e-9)).item()
                )
            epoch_stats["anc_exists"] += float(anchor_exists.float().mean().item())
            epoch_stats["anc_safe"] += float(anchor_safe.float().mean().item())
            epoch_stats["anc_inject"] += float(anchor_inject.float().mean().item())
            epoch_stats["anc_rescue"] += float(
                (anchor_inject & (policy_safe_count == 0)).float().mean().item()
            )
            epoch_stats["anc_share"] += anchor_share
            # --- diagnostic: are the unsafe scenes feasible at all? ---
            geo_ok = reward_geodesic_valid.bool()
            epoch_stats["geo_valid"] += float(geo_ok.float().mean().item())
            epoch_stats["anc_fail_geo_ok"] += float((geo_ok & ~anchor_exists).float().mean().item())
            if reward_info is not None:
                pol_cross = reward_info["crossing_flag"].reshape(B, NS)[:, :GROUP_SIZE].float().mean(dim=1)
                has_a = anchor_exists.float()
                epoch_stats["cross_feas"] += float(
                    (pol_cross * has_a).sum().item() / max(has_a.sum().item(), 1.0))
                epoch_stats["cross_infeas"] += float(
                    (pol_cross * (1 - has_a)).sum().item() / max((1 - has_a).sum().item(), 1.0))
                pol_r = rewards_2d[:, :GROUP_SIZE].mean(dim=1)
                epoch_stats["pol_reward"] += float(pol_r.mean().item())
                epoch_stats["pol_reward_feas"] += float(
                    (pol_r * has_a).sum().item() / max(has_a.sum().item(), 1.0))
                epoch_stats["pol_cross_all"] += float(pol_cross.mean().item())
            # --- scene geometry diagnostics (see _update_scene_diagnostics) ---
            _update_scene_diagnostics(
                epoch_stats, reason_counts, reason_counts_blocked, reason_counts_detour,
                blocked=blocked_scene, start_unclear=start_unclear_scene,
                goal_unclear=goal_unclear_scene, anchor_exists=anchor_exists,
                anchor_safe=anchor_safe, policy_safe_count=policy_safe_count,
                anchor_inject=anchor_inject,
                expert_clear=expert_clear_scene,
                policy_crossing=(
                    reward_info["crossing_flag"].reshape(B, NS)[:, :GROUP_SIZE].float().mean(dim=1)
                    if reward_info is not None else None
                ),
                anchor_reasons=anchor_reasons,
            )
            # --- goal reach: does the policy still get where it was asked to go? ---
            with torch.no_grad():
                ends = pred_wpt.reshape(B, NS, *pred_wpt.shape[1:])[:, :GROUP_SIZE, -1, :2]
                gerr = torch.linalg.norm(ends - local_goal[:, None, :2].to(ends.dtype), dim=-1)
                safe_pol = safe_2d[:, :GROUP_SIZE]
                g_err = gerr.mean(dim=1)
                g_hit = (gerr <= 50.0).float().mean(dim=1)
                g_suc = ((gerr <= 50.0) & safe_pol).float().mean(dim=1)       # safe AND reached
                g_any = ((gerr <= 50.0) & safe_pol).any(dim=1).float()        # some sample does both
                g_cross = (~safe_pol).float().mean(dim=1)                     # crossing / out of raster
                detour_f = (blocked_scene & ~start_unclear_scene).float()
                open_f = (~blocked_scene).float()
                cleanx_f = detour_f * expert_exact_scene.float()
                near_f = (torch.linalg.norm(local_goal[:, :2], dim=-1) <= GOAL_CLAMP_M).float()
                masks = {
                    "all": torch.ones_like(detour_f),
                    "open": open_f,
                    "detour": detour_f,
                    "clean": detour_f * expert_clear_scene.float(),
                    "cleanx": cleanx_f,
                    "open_le450": open_f * near_f,
                    "open_gt450": open_f * (1.0 - near_f),
                    "cleanx_le450": cleanx_f * near_f,
                    "cleanx_gt450": cleanx_f * (1.0 - near_f),
                }
                for _tag, _m in masks.items():
                    epoch_stats[f"gn_{_tag}"] += float(_m.sum().item())
                    epoch_stats[f"ge_{_tag}"] += float((g_err * _m).sum().item())
                    epoch_stats[f"gh_{_tag}"] += float((g_hit * _m).sum().item())
                    epoch_stats[f"gs_{_tag}"] += float((g_suc * _m).sum().item())
                    epoch_stats[f"gx_{_tag}"] += float((g_any * _m).sum().item())
                    epoch_stats[f"gc_{_tag}"] += float((g_cross * _m).sum().item())
            epoch_stats["n"] += 1

            epoch_rl_loss += loss_rl.item()
            epoch_mean_reward += rewards_2d.mean().item()
            steps_count += 1

            if rank == 0 and (step == 1 or step % step_log_interval == 0):
                print(
                    f"   [RL Epoch {epoch:02d}][Step {step:04d}/{total_steps}] "
                    f"Loss: {loss_rl.item():.4f} | "
                    f"MeanR: {rewards_2d.mean().item():.3f} | "
                    f"MaxR: {rewards_2d.max().item():.3f} | "
                    f"Safe: {gate_2d.float().mean().item():.2f} | "
                    f"Active: {float(wstats['active_groups'].item()) / n_groups:.2f} | "
                    f"ESS: {float(wstats['ess_mean'].item()):.2f} | "
                    f"Anchor: {anchor_inject.float().mean().item():.2f}"
                )

        # ── end-of-epoch logging (stats summed over ranks) ─────────────────────
        if is_distributed:
            _allreduce_numeric(epoch_stats, device, True)
            for _d in (reason_counts, reason_counts_blocked, reason_counts_detour):
                for _k in KNOWN_REASONS:
                    _d.setdefault(_k, 0.0)
                _allreduce_numeric(_d, device, True)
            _scal = {"loss": epoch_rl_loss, "reward": epoch_mean_reward, "steps": float(steps_count)}
            _allreduce_numeric(_scal, device, True)
            epoch_rl_loss, epoch_mean_reward = _scal["loss"], _scal["reward"]
            steps_count = int(round(_scal["steps"]))
        _enc_drift = _encoder_rank_drift()
        if rank == 0 and (GOAL_METRIC_W > 0.0 or UNSAFE_RANK_W > 0.0 or epoch_stats.get("gnorm_n", 0.0) > 0):
            _gn = max(epoch_stats.get("gnorm_n", 0.0), 1.0)
            print(f"   🧪 goal_metric_w={GOAL_METRIC_W} ({GOAL_METRIC}, geodesic valid "
                  f"{epoch_stats.get('goal_geo_valid', 0.0) / max(epoch_stats['n'], 1):.3f}) | unsafe_rank_w={UNSAFE_RANK_W} "
                  f"(rows {epoch_stats.get('unsafe_rank_rows', 0.0) / max(epoch_stats['n'], 1):.3f}) | "
                  f"grad norm RL {epoch_stats.get('gnorm_rl', 0.0) / _gn:.4f} "
                  f"BC {epoch_stats.get('gnorm_bc', 0.0) / _gn:.4f} (n={int(epoch_stats.get('gnorm_n', 0.0))})")
        if rank == 0:
            if TRAIN_ENCODER and is_distributed:
                print(f"   🔗 encoder_rank_drift={_enc_drift:.3e} (param-sum spread across ranks; ~0 expected)")
            avg_loss = epoch_rl_loss / max(steps_count, 1)
            avg_reward = epoch_mean_reward / max(steps_count, 1)
            print(
                f"🌟 Epoch {epoch:02d}/{EPOCHS} | "
                f"Avg RL Loss: {avg_loss:.4f} | Avg Reward: {avg_reward:.3f}"
            )
            _n = max(epoch_stats["n"], 1)
            print(
                f"   📊 safe_sample={epoch_stats['safe_sample'] / _n:.3f} | "
                f"safe_group={epoch_stats['safe_group'] / _n:.3f} | "
                f"crossing={epoch_stats['crossing'] / _n:.3f} | "
                f"rule_violation={epoch_stats['rule_viol'] / _n:.3f} | "
                f"anchor_v5_ok={epoch_stats['anchor_v5_pre'] / max(epoch_stats['anchor_n'], 1):.3f}"
                f"->{epoch_stats['anchor_v5_post'] / max(epoch_stats['anchor_n'], 1):.3f} | "
                f"active_group={epoch_stats['active_group'] / _n:.3f} | "
                f"ess={epoch_stats['ess'] / _n:.2f} | "
                f"spread_m={epoch_stats['spread'] / _n:.1f} | "
                f"anchor_exists={epoch_stats['anc_exists'] / _n:.3f} | "
                f"anchor_safe={epoch_stats['anc_safe'] / _n:.3f} | "
                f"anchor_used={epoch_stats['anc_inject'] / _n:.3f} | "
                f"rescued_scenes={epoch_stats['anc_rescue'] / _n:.3f} | "
                f"anchor_weight_share={epoch_stats['anc_share'] / _n:.3f} | "
                f"skipped_batches={skipped_batches} | skipped_updates={skipped_updates} | "
                f"reward_failures={reward_failures} | nonfinite_losses={nonfinite_losses}"
            )
            print(
                f"   🔎 geodesic_valid={epoch_stats['geo_valid'] / _n:.3f} | "
                f"anchor_failed_but_geodesic_valid={epoch_stats['anc_fail_geo_ok'] / _n:.3f} | "
                f"policy_crossing_where_anchor_exists={epoch_stats['cross_feas'] / _n:.3f} | "
                f"policy_crossing_where_no_anchor={epoch_stats['cross_infeas'] / _n:.3f}"
            )
            _sc = max(epoch_stats["sc_total"], 1.0)
            _bl = max(epoch_stats["sc_blocked"], 1.0)
            _op = max(epoch_stats["sc_total"] - epoch_stats["sc_blocked"], 1.0)
            print(
                f"   🧱 blocked_scenes={epoch_stats['sc_blocked'] / _sc:.3f} | "
                f"start_in_buffered_land={epoch_stats['sc_start_unclear'] / _sc:.3f} | "
                f"goal_in_buffered_land={epoch_stats['sc_goal_unclear'] / _sc:.3f} | "
                f"policy_crossing_blocked={epoch_stats['sc_cross_blocked'] / _bl:.3f} | "
                f"policy_crossing_open={epoch_stats['sc_cross_open'] / _op:.3f} | "
                f"anchor_exists_blocked={epoch_stats['sc_anchor_blocked'] / _bl:.3f} | "
                f"anchor_safe_blocked={epoch_stats['sc_anchor_safe_blocked'] / _bl:.3f} | "
                f"policy_has_safe_sample_blocked={epoch_stats['sc_polsafe_blocked'] / _bl:.3f} | "
                f"rescued_blocked={epoch_stats['sc_rescued_blocked'] / _bl:.3f}"
            )
            _dt = max(epoch_stats["sc_detour"], 1.0)
            print(
                f"   🧭 detour_scenes={epoch_stats['sc_detour'] / _sc:.3f} (blocked, start clear) | "
                f"policy_crossing_detour={epoch_stats['sc_cross_detour'] / _dt:.3f} | "
                f"anchor_exists_detour={epoch_stats['sc_anchor_detour'] / _dt:.3f} | "
                f"anchor_safe_detour={epoch_stats['sc_anchor_safe_detour'] / _dt:.3f} | "
                f"policy_has_safe_sample_detour={epoch_stats['sc_polsafe_detour'] / _dt:.3f} | "
                f"rescued_detour={epoch_stats['sc_rescued_detour'] / _dt:.3f} | "
                f"policy_crossing_start_in_land={epoch_stats['sc_cross_start_unclear'] / max(epoch_stats['sc_start_unclear'], 1.0):.3f}"
            )
            _ec = max(epoch_stats.get("sc_detour_ec", 0.0), 1.0)
            print(
                f"   🎯 expert_path_clear={epoch_stats.get('sc_expert_clear', 0.0) / _sc:.3f} | "
                f"detour_expert_clear_scenes={epoch_stats.get('sc_detour_ec', 0.0) / _sc:.3f} | "
                f"policy_crossing_detour_expert_clear={epoch_stats.get('sc_cross_detour_ec', 0.0) / _ec:.3f} | "
                f"anchor_exists_detour_expert_clear={epoch_stats.get('sc_anchor_detour_ec', 0.0) / _ec:.3f}"
            )
            print(_goal_line(epoch_stats, "   🏁 goal "))
            if epoch_stats.get("bc_steps", 0.0) > 0:
                _b = epoch_stats["bc_steps"]
                print(f"   🎓 bc_loss={epoch_stats['bc_loss'] / _b:.4f} | "
                      f"bc_imitated_fraction={epoch_stats['bc_frac'] / _b:.3f} | "
                      f"bc_dropped_v5_violating={epoch_stats['bc_v5_drop'] / _b:.3f} | bc_weight={BC_WEIGHT}")
            print(
                "   🧩 anchor_reasons(all)="
                + ",".join(f"{k}:{v / _sc:.3f}" for k, v in reason_counts.items())
                + " | (blocked)="
                + ",".join(f"{k}:{v / _bl:.3f}" for k, v in reason_counts_blocked.items())
                + " | (detour)="
                + ",".join(f"{k}:{v / _dt:.3f}" for k, v in reason_counts_detour.items())
            )

        if EVAL_ONLY:
            if rank == 0:
                _m = max(epoch_stats["n"], 1)
                print(
                    f"📏 EVAL ({int(epoch_stats['n'])} batches over {world_size} rank(s), "
                    f"subset={EVAL_CATEGORIES or 'random'}, map_mode={MAP_MODE}, checkpoint={ckpt_path}, "
                    f"ema={EVAL_USE_EMA}) | "
                    f"policy_reward={epoch_stats['pol_reward'] / _m:.4f} | "
                    f"policy_reward_feasible={epoch_stats['pol_reward_feas'] / _m:.4f} | "
                    f"policy_crossing_all={epoch_stats['pol_cross_all'] / _m:.4f} | "
                    f"policy_crossing_feasible={epoch_stats['cross_feas'] / _m:.4f} | "
                    f"spread_m={epoch_stats['spread'] / _m:.2f}"
                )
                _sc = max(epoch_stats["sc_total"], 1.0)
                _bl = max(epoch_stats["sc_blocked"], 1.0)
                _op = max(epoch_stats["sc_total"] - epoch_stats["sc_blocked"], 1.0)
                print(
                    f"📏 EVAL-BLOCKED scenes={int(epoch_stats['sc_total'])} | "
                    f"blocked_fraction={epoch_stats['sc_blocked'] / _sc:.4f} | "
                    f"policy_crossing_blocked={epoch_stats['sc_cross_blocked'] / _bl:.4f} | "
                    f"policy_crossing_open={epoch_stats['sc_cross_open'] / _op:.4f} | "
                    f"anchor_exists_blocked={epoch_stats['sc_anchor_blocked'] / _bl:.4f} | "
                    f"start_in_buffered_land={epoch_stats['sc_start_unclear'] / _sc:.4f} | "
                    f"policy_crossing_when_start_in_land="
                    f"{epoch_stats['sc_cross_start_unclear'] / max(epoch_stats['sc_start_unclear'], 1.0):.4f} | "
                    f"goal_in_buffered_land={epoch_stats['sc_goal_unclear'] / _sc:.4f} | "
                    f"detour_fraction={epoch_stats['sc_detour'] / _sc:.4f} | "
                    f"policy_crossing_detour={epoch_stats['sc_cross_detour'] / max(epoch_stats['sc_detour'], 1.0):.4f} | "
                    f"anchor_exists_detour={epoch_stats['sc_anchor_detour'] / max(epoch_stats['sc_detour'], 1.0):.4f} | "
                    f"expert_clear_fraction={epoch_stats.get('sc_expert_clear', 0.0) / _sc:.4f} | "
                    f"detour_expert_clear_fraction={epoch_stats.get('sc_detour_ec', 0.0) / _sc:.4f} | "
                    f"policy_crossing_detour_expert_clear="
                    f"{epoch_stats.get('sc_cross_detour_ec', 0.0) / max(epoch_stats.get('sc_detour_ec', 0.0), 1.0):.4f} | "
                    f"anchor_exists_detour_expert_clear="
                    f"{epoch_stats.get('sc_anchor_detour_ec', 0.0) / max(epoch_stats.get('sc_detour_ec', 0.0), 1.0):.4f}"
                )
                print(_goal_line(epoch_stats, "📏 EVAL-GOAL "))
                print(
                    "📏 EVAL-ANCHOR-REASONS(all)="
                    + ",".join(f"{k}:{v / _sc:.4f}" for k, v in reason_counts.items())
                    + " | (blocked)="
                    + ",".join(f"{k}:{v / _bl:.4f}" for k, v in reason_counts_blocked.items())
                    + " | (detour)="
                    + ",".join(
                        f"{k}:{v / max(epoch_stats['sc_detour'], 1.0):.4f}"
                        for k, v in reason_counts_detour.items()
                    )
                )
            break

        # ── rolling checkpoint: publish new epoch, then retire the old one ────
        # A unique epoch filename and atomic publish ensure a wall-time kill
        # cannot destroy the last usable checkpoint. Older published files are
        # removed only after the new checkpoint has been fully written.
        if is_distributed:
            dist.barrier()
        if rank == 0:
            os.makedirs(weight_dir, exist_ok=True)
            ckpt_save_path = os.path.join(weight_dir, f"checkpoint_epoch_{epoch}.pt")
            try:
                save_dict = {
                    "epoch": epoch,
                    "model": _cpu_state_dict(raw_model.state_dict()),
                    "ema": _full_ema_state(raw_model, ema),
                    "optimizer": optimizer.state_dict(),
                    "loss": avg_loss,
                    "reward": avg_reward,
                    "checkpoint_contract": checkpoint_metadata(),
                    "map_mode": MAP_MODE,
                    "map_crop_radius_m": float(args.map_crop_radius_m),
                    "map_tile_m": float(args.map_tile_m),
                    # Records how this checkpoint was produced (the base
                    # contract above is intentionally left unchanged).
                    "rl_config": {
                        "reward_version": REWARD_VERSION,
                        "safety_gate": SAFETY_GATE,
                        "goal_clamp_norm": GOAL_CLAMP_NORM,
                        "min_group_std": MIN_GROUP_STD,
                        "sample_temperatures": SAMPLE_TEMPS,
                        "rollout_steps": ROLLOUT_STEPS,
                        "goal_metric_weight": GOAL_METRIC_W,
                        "goal_metric": GOAL_METRIC,
                        "unsafe_rank_weight": UNSAFE_RANK_W,
                        "component_floor": COMPONENT_FLOOR,
                        "anchor": {
                            "enabled": USE_ANCHOR,
                            "prob_start": ANCHOR_P0,
                            "prob_final": ANCHOR_P1,
                            "blocked_prob": ANCHOR_BLOCKED_P,
                            "max_detour_ratio": ANCHOR_MAX_DETOUR_RATIO,
                            "skip_expert_infeasible": ANCHOR_SKIP_EXPERT_INFEASIBLE,
                            "when_needed": ANCHOR_WHEN_NEEDED,
                            "weight_scale": ANCHOR_WEIGHT_SCALE,
                            "jitter_m": ANCHOR_JITTER_M,
                            "speed_max": ANCHOR_SPEED_MAX,
                        },
                        "map_mode": MAP_MODE,
                        "train_encoder": TRAIN_ENCODER,
                        "encoder_lr": ENCODER_LR,
                        "bc_weight": BC_WEIGHT,
                        "bc_filter": BC_FILTER,
                        "bc_warmup_epochs": BC_WARMUP_EPOCHS,
                        "scene_labels": args.scene_labels,
                        "scene_mix": SCENE_MIX,
                        "label_holdout_frac": float(args.label_holdout_frac),
                        "group_size": GROUP_SIZE,
                        "beta": BETA,
                        "lr": LR,
                        "seed": int(args.seed),
                    },
                }
                _atomic_torch_save(save_dict, ckpt_save_path)
                retired = _remove_previous_rl_checkpoints(weight_dir, ckpt_save_path)
                print(f"💾 Checkpoint published: '{ckpt_save_path}'")
                if retired:
                    print(f"🧹 Retired {len(retired)} previous RL checkpoint(s)")
            except Exception as exc:
                print(f"⚠️  Checkpoint save failed at epoch {epoch}: {exc}")
            if args.snapshot_every > 0 and epoch % args.snapshot_every == 0:
                try:
                    snap_dir = (os.path.abspath(os.path.expanduser(args.snapshot_dir)) if args.snapshot_dir
                                else os.path.realpath(weight_dir).rstrip(os.sep) + "_snapshots")
                    os.makedirs(snap_dir, exist_ok=True)
                    snap_path = os.path.join(snap_dir, f"checkpoint_epoch_{epoch}.pt")
                    _atomic_torch_save({k: v for k, v in save_dict.items() if k != "optimizer"}, snap_path)
                    print(f"📸 Kept slim snapshot (model + EMA, no optimiser): '{snap_path}'")
                except Exception as exc:
                    print(f"⚠️  Snapshot save failed at epoch {epoch}: {exc}")
        if is_distributed:
            dist.barrier()

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

