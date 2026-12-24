#!/usr/bin/env python3
"""Standalone DP-prioritized RL post-training for the maritime planner.

This entry point is intentionally isolated from ``train_rl2.py``.  It keeps
the same model, dataset, reward, diffusion, optimizer, and checkpoint tensor
contracts while changing only candidate discovery and selection:

* static-land crossing and out-of-raster candidates are hard-gated,
* the existing complete maritime reward is augmented by free-space geodesic
  progress, using the raster cost-to-go as a DP value function,
* real reward differences are retained with a numerical ``1e-5`` tie floor,
* mixed rollout temperatures improve candidate diversity,
* a safe geodesic anchor is always used at full strength when it has materially
  lower remaining cost-to-go than every safe policy candidate, and
* explicit group-signal counters expose no-eligible, solo, tie, and active
  groups as well as the old ``0.05`` threshold's counterfactual discard rate.

Outputs are separate too: logs default to ``train_rl_fix_live.log`` and
checkpoints to ``weights_avoid_cheap_rl_fix/``.  Existing trainers, jobs,
rewards, checkpoints, and output directories are never rewritten.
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
    "TRAIN_RL_FIX_LIVE_LOG", os.path.join(SCRIPT_DIR, "train_rl_fix_live.log")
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

log = logging.getLogger("train_rl_fix")

# ── explicit package imports ────────────────────────────────────────────────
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
)

# Full-resolution raster reward lives in this package.
from .reward_fn import REWARD_VERSION, compute_maritime_rewards          # noqa: E402
from .rl_fix_utils import (                                               # noqa: E402
    DEFAULT_TIE_THRESHOLDS,
    choose_anchor_training_mask,
    compose_dp_ranking_rewards,
    group_signal_diagnostics,
)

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
    """Per-scene geometry on the reward raster: ``[B]`` bool tensors on ``goal.device``.

    * ``blocked``: the straight line from the ship (origin) to the goal touches
      buffered land (SDF <= 0).  These are the scenes where a detour is required,
      i.e. the ones the policy must learn to route around.
    * ``start_unclear`` / ``goal_unclear``: the exact start / goal point has
      non-positive (or non-finite) clearance.  A start inside buffered land makes
      *every* candidate (anchor included) a "crossing" under the reward gate.
    """
    sdf = land_sdf.detach().float().cpu().numpy()
    org = origin.detach().float().cpu().numpy()
    cel = cell.detach().float().cpu().numpy()
    gxy = goal.detach().float().cpu().numpy()
    batch = gxy.shape[0]
    blocked = np.zeros(batch, dtype=bool)
    start_unclear = np.zeros(batch, dtype=bool)
    goal_unclear = np.zeros(batch, dtype=bool)
    for b in range(batch):
        c = float(cel[b])
        low = segment_min_clearance(sdf[b], org[b], c, gxy[b])
        blocked[b] = bool(np.isfinite(low) and low <= 0.0)
        s0 = sample_grid(sdf[b], org[b], c, [[0.0, 0.0]])[0]
        g0 = sample_grid(sdf[b], org[b], c, [[float(gxy[b][0]), float(gxy[b][1])]])[0]
        start_unclear[b] = not (np.isfinite(s0) and s0 > 0.0)
        goal_unclear[b] = not (np.isfinite(g0) and g0 > 0.0)
    device = goal.device
    return (
        torch.from_numpy(blocked).to(device),
        torch.from_numpy(start_unclear).to(device),
        torch.from_numpy(goal_unclear).to(device),
    )


def _expert_clear_flags(land_sdf, origin, cell, expert_xy):
    """``[B]`` bool: the expert's OWN trajectory (origin + its waypoints, local metres) is clear on
    the reward raster, judged exactly like the reward judges a sample (chords sampled every 25 m,
    SDF > 0 everywhere).  False when the expert starts inside buffered land or crosses it.  Scenes
    where this is False cannot be satisfied by the demonstration itself."""
    sdf = land_sdf.detach().float().cpu().numpy()
    org = origin.detach().float().cpu().numpy()
    cel = cell.detach().float().cpu().numpy()
    xy = expert_xy.detach().float().cpu().numpy()
    clear = np.zeros(xy.shape[0], dtype=bool)
    for b in range(xy.shape[0]):
        pts = np.vstack([[0.0, 0.0], xy[b]]).astype(np.float64)
        clear[b] = bool(np.isfinite(pts).all() and path_is_clear(pts, sdf[b], org[b], float(cel[b])))
    return torch.from_numpy(clear).to(expert_xy.device)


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
        description="DP-prioritized RL post-training for avoid_fixed maritime planner"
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
        "--min-group-std", type=float, default=1.0e-5,
        help="Numerical tie floor for groups of >=2 eligible samples",
    )
    parser.add_argument(
        "--no-safety-gate", action="store_true",
        help="Disable the land-crossing / out-of-raster safety gate (legacy)",
    )
    parser.add_argument(
        "--sample-temperatures", type=str, default="0.5,0.8,1.0,1.2",
        help="Initial-noise temperature: one value, or G comma-separated values "
             "(default mixes exploitation and route exploration for G=4)",
    )
    parser.add_argument(
        "--rollout-steps", type=int, default=8,
        help="DPM-Solver steps for RL rollouts (inference default is 8)",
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
        help="Anchor multiplier for random-only inclusion. Needed or materially "
             "DP-better anchors always use full strength",
    )
    parser.add_argument(
        "--anchor-better-margin-m", type=float, default=25.0,
        help="Always include a safe anchor at full strength when its remaining "
             "geodesic cost beats every comparable safe policy route by this margin",
    )
    parser.add_argument(
        "--geodesic-ranking-bonus", type=float, default=20.0,
        help="Bonus multiplying normalized reduction in geodesic cost-to-go on "
             "top of the complete maritime reward",
    )
    parser.add_argument(
        "--anchor-jitter-m", type=float, default=0.0,
        help="Std (m) of smooth lateral jitter on anchors for diversity (0 = off)",
    )
    parser.add_argument(
        "--anchor-speed-max", type=float, default=10.0,
        help="Maximum anchor speed in m/s",
    )
    args = parser.parse_args()

    SCENARIO_DIR = args.scenario_dir
    BATCH_SIZE = args.batch_size
    GROUP_SIZE = args.group_size
    if GROUP_SIZE < 2:
        raise ValueError("--group-size must be >= 2 for group-relative normalization")
    EPOCHS = args.epochs
    BETA = args.beta
    LR = args.lr
    EVAL_ONLY = bool(args.eval_only)
    EVAL_USE_EMA = bool(args.eval_use_ema)
    GOAL_CLAMP_NORM = float(args.goal_clamp_norm)
    MIN_GROUP_STD = float(args.min_group_std)
    if args.no_safety_gate:
        raise ValueError(
            "--no-safety-gate is not supported by train_rl_fix.py; static safety "
            "is deliberately a hard eligibility constraint"
        )
    SAFETY_GATE = True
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
    ANCHOR_BETTER_MARGIN_M = float(args.anchor_better_margin_m)
    GEODESIC_RANKING_BONUS = float(args.geodesic_ranking_bonus)
    ANCHOR_JITTER_M = float(args.anchor_jitter_m)
    ANCHOR_SPEED_MAX = float(args.anchor_speed_max)
    for _name, _p in (("--anchor-prob", ANCHOR_P0), ("--anchor-prob-final", ANCHOR_P1)):
        if not 0.0 <= _p <= 1.0:
            raise ValueError(f"{_name} must be in [0, 1]")
    if ANCHOR_WEIGHT_SCALE < 0.0 or not math.isfinite(ANCHOR_WEIGHT_SCALE):
        raise ValueError("--anchor-weight-scale must be finite and non-negative")
    if ANCHOR_BETTER_MARGIN_M < 0.0 or not math.isfinite(ANCHOR_BETTER_MARGIN_M):
        raise ValueError("--anchor-better-margin-m must be finite and non-negative")
    if GEODESIC_RANKING_BONUS < 0.0 or not math.isfinite(GEODESIC_RANKING_BONUS):
        raise ValueError("--geodesic-ranking-bonus must be finite and non-negative")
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
    weight_dir = os.path.join(SCRIPT_DIR, "weights_avoid_cheap_rl_fix")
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
        print(f"🚀 avoid_fixed DP-RL Fix | device={device} | world_size={world_size}")
        print(f"📂 Scenario dir  : {SCENARIO_DIR}")
        print(f"💾 Pretrained ckpt: {ckpt_path}")
        print(f"⚙️  G={GROUP_SIZE} | beta={BETA} | lr={LR} | epochs={EPOCHS}")
        print(
            f"🛡️  reward_v={REWARD_VERSION} | safety_gate={SAFETY_GATE} | "
            f"goal_clamp={GOAL_CLAMP_NORM} | min_group_std={MIN_GROUP_STD} | "
            f"temps={SAMPLE_TEMPS} | rollout_steps={ROLLOUT_STEPS} | seed={args.seed}"
        )
        print(
            f"🧭 anchor={USE_ANCHOR} | p={ANCHOR_P0}->{ANCHOR_P1} | "
            f"when_needed={ANCHOR_WHEN_NEEDED} | weight_scale={ANCHOR_WEIGHT_SCALE} | "
            f"better_margin_m={ANCHOR_BETTER_MARGIN_M} | jitter_m={ANCHOR_JITTER_M} | "
            f"slots_per_scene={NS} | dp_bonus={GEODESIC_RANKING_BONUS}"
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
    )
    sampler = DistributedSampler(dataset) if is_distributed else None
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(len(dataset) >= BATCH_SIZE),
        num_workers=int(os.environ.get("RL_NUM_WORKERS", "14")),
        persistent_workers=(int(os.environ.get("RL_NUM_WORKERS", "14")) > 0),
        prefetch_factor=2 if int(os.environ.get("RL_NUM_WORKERS", "14")) > 0 else None,
        pin_memory=torch.cuda.is_available(),
        collate_fn=raster_reward_collate,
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
        validate_checkpoint(ckpt, allow_legacy=args.allow_legacy_checkpoint)
        model.load_state_dict(ckpt["model"], strict=True)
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
    for p in model.fallback_encoder.parameters():
        p.requires_grad = False

    if is_distributed:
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
        sample_skip_type="time_uniform",
        sample_method="multistep",
        denoise_to_zero=False,
    )

    # ── optimizer (decoder params only) ──────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=1e-4,
    )
    if resume_ckpt is not None and "optimizer" in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt["optimizer"])

    anchor_rng = np.random.default_rng(int(args.seed) + rank + 12345)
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
            "safe_sample": 0.0, "safe_group": 0.0, "crossing": 0.0,
            "active_group": 0.0, "ess": 0.0, "spread": 0.0, "n": 0,
            "anc_exists": 0.0, "anc_safe": 0.0, "anc_inject": 0.0,
            "anc_rescue": 0.0, "anc_share": 0.0, "anc_dp_better": 0.0,
            "anc_full_strength": 0.0,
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
            "signal_group_count": 0.0, "signal_no_eligible": 0.0,
            "signal_solo": 0.0, "signal_multi": 0.0, "signal_tie": 0.0,
            "signal_expected_active": 0.0, "signal_actual_active": 0.0,
            "signal_multi_std_sum": 0.0,
        }
        for threshold in DEFAULT_TIE_THRESHOLDS:
            epoch_stats[f"signal_tie_at_{threshold:.0e}"] = 0.0
        reason_counts = {k: 0.0 for k in ("goal_invalid", "ok", "start_not_clear",
                                           "descent_failed", "polyline_not_clear",
                                           "resample_failed", "chord_not_clear")}
        reason_counts_blocked = dict(reason_counts)
        reason_counts_detour = dict(reason_counts)
        anchor_prob_now = ANCHOR_P0 + (ANCHOR_P1 - ANCHOR_P0) * min(
            1.0, (epoch - 1) / max(1, EPOCHS - 1)
        )

        max_steps = (
            int(args.eval_steps) if EVAL_ONLY
            else int(os.environ.get("RL_MAX_STEPS_PER_EPOCH", "1000"))
        )
        total_steps = min(len(loader), max_steps) if max_steps > 0 else len(loader)
        for step, batch in enumerate(loader, 1):
            if max_steps > 0 and step > max_steps:
                break

            # ── unpack batch ─────────────────────────────────────────────────
            ego_target_phys = batch["ego_target"].to(device, non_blocking=True)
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

            # ── 1. encode scene (frozen, no grad) ────────────────────────────
            raw_model.fallback_encoder.eval()
            with torch.no_grad():
                enc_out = raw_model.fallback_encoder(
                    ego_hist, agents, map_lines, agent_mask, map_mask,
                    goal=goal_norm, map_point_mask=map_point_mask,
                )

            # ── 2. policy rollout: sample G candidates per scenario ───────────
            with torch.no_grad():
                enc_rep  = enc_out.last_hidden_state.repeat_interleave(GROUP_SIZE, dim=0)
                prop_rep = proprio.repeat_interleave(GROUP_SIZE, dim=0)
                mask_rep = enc_out.attention_mask.repeat_interleave(GROUP_SIZE, dim=0)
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
                # Decoder-update tensors cover every slot (policy + anchor).
                enc_ns  = enc_out.last_hidden_state.repeat_interleave(NS, dim=0)
                prop_ns = proprio.repeat_interleave(NS, dim=0)
                mask_ns = enc_out.attention_mask.repeat_interleave(NS, dim=0)

                # Deterministic with respect to model state (eval mode, no
                # dropout); stochastic across candidates via initial noise.
                model.eval()
                raw_model.fallback_encoder.eval()
                try:
                    gen_policy = None
                    for temp in sorted(set(SAMPLE_TEMPS)):
                        slots = torch.tensor(
                            [g for g, t in enumerate(SAMPLE_TEMPS) if t == temp],
                            device=device, dtype=torch.long,
                        )
                        idx = (
                            torch.arange(B, device=device)[:, None] * GROUP_SIZE
                            + slots[None, :]
                        ).reshape(-1)
                        part = raw_model.generate(
                            diffusion_sde=diffusion_sde,
                            encoder_hidden_states=enc_rep[idx],
                            proprio=prop_rep[idx],
                            attention_mask=mask_rep[idx],
                            steps=ROLLOUT_STEPS,
                            sample_temperature=float(temp),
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

                # Keep the complete maritime reward for diagnostics.  Candidate
                # ranking below adds a stronger DP value term without deleting
                # traffic, COLREGS, stability, comfort, or kinematic pressure.
                maritime_rewards_2d = raw_rewards.reshape(B, NS)
                if reward_info is None:
                    geodesic_progress_2d = torch.zeros_like(maritime_rewards_2d)
                    geodesic_end_2d = torch.full_like(
                        maritime_rewards_2d, float("nan")
                    )
                    geodesic_query_2d = torch.zeros_like(
                        maritime_rewards_2d, dtype=torch.bool
                    )
                else:
                    geodesic_progress_2d = reward_info["r_geodesic"].reshape(B, NS)
                    geodesic_end_2d = reward_info["geodesic_end_m"].reshape(B, NS)
                    geodesic_query_2d = reward_info["geodesic_valid"].reshape(B, NS)

                # Safety gate: crossing land / leaving the raster / NaN output
                # are never reinforced, however "least bad" they are.
                if reward_info is None:
                    unsafe_flat = torch.ones(
                        B * NS, dtype=torch.bool, device=device
                    )
                else:
                    unsafe_flat = (
                        reward_info["crossing_flag"]
                        | reward_info["out_of_raster_flag"]
                        | ~gen_finite
                    )
                safe_2d = (~unsafe_flat).reshape(B, NS)
                valid_2d = safe_2d.clone()

                # Decide whether the anchor trains this scene: with probability
                # p, and always when no policy sample is safe.  It must itself
                # be safe under the same reward geometry.
                policy_safe_count = safe_2d[:, :GROUP_SIZE].sum(dim=1)
                anchor_inject = torch.zeros(B, dtype=torch.bool, device=device)
                anchor_safe = torch.zeros(B, dtype=torch.bool, device=device)
                anchor_dp_better = torch.zeros(B, dtype=torch.bool, device=device)
                anchor_full_strength = torch.zeros(B, dtype=torch.bool, device=device)
                weight_scale = None
                if USE_ANCHOR:
                    chance = torch.rand(B, device=device) < anchor_prob_now
                    if ANCHOR_BLOCKED_P > 0.0:
                        # Detour scenes are exactly where group-relative weighting
                        # cannot discover the route on its own.
                        chance = chance | (
                            blocked_scene
                            & (torch.rand(B, device=device) < ANCHOR_BLOCKED_P)
                        )
                    anchor_choice = choose_anchor_training_mask(
                        safe_2d,
                        anchor_exists,
                        geodesic_end_2d,
                        geodesic_query_2d,
                        chance,
                        policy_slots=GROUP_SIZE,
                        inject_when_needed=ANCHOR_WHEN_NEEDED,
                        capped_scale=ANCHOR_WEIGHT_SCALE,
                        better_margin_m=ANCHOR_BETTER_MARGIN_M,
                    )
                    valid_2d = anchor_choice["valid_mask"]
                    weight_scale = anchor_choice["weight_scale"]
                    policy_safe_count = anchor_choice["policy_safe_count"]
                    anchor_safe = anchor_choice["anchor_safe"]
                    anchor_inject = anchor_choice["anchor_inject"]
                    anchor_dp_better = anchor_choice["anchor_dp_better"]
                    anchor_full_strength = anchor_choice["anchor_full_strength"]

                # Static safety remains lexicographic through valid_2d.  Among
                # eligible routes, prioritize reduction in free-space cost-to-go
                # while retaining every original maritime reward component.
                rewards_2d, valid_2d = compose_dp_ranking_rewards(
                    maritime_rewards_2d,
                    geodesic_progress_2d,
                    geodesic_query_2d,
                    valid_2d,
                    geodesic_bonus=GEODESIC_RANKING_BONUS,
                )
                signal_stats = group_signal_diagnostics(
                    rewards_2d,
                    valid_2d,
                    min_group_std=MIN_GROUP_STD,
                    thresholds=DEFAULT_TIE_THRESHOLDS,
                )

                # Diversity diagnostic (policy samples only): mean pairwise
                # endpoint distance within a group.
                finals = pred_wpt.reshape(B, NS, *pred_wpt.shape[1:])[
                    :, :GROUP_SIZE, -1
                ]
                spread = (
                    torch.cdist(finals, finals).sum(dim=(1, 2))
                    / (GROUP_SIZE * (GROUP_SIZE - 1))
                ).mean()

            # ── 4. RL-Hybrid loss (Eq. 9 of HDP paper) ───────────────────────
            # Add fresh noise to the sampled (clean) actions; get x_start target.
            action_with_noise, time_continuous, target_dict = diffusion_sde.sample(gen_actions)
            time_t = diffusion_sde.model_input_time(time_continuous)

            output = model(
                action_with_noise=action_with_noise,
                time=time_t,
                proprio=prop_ns,
                encoder_hidden_states=enc_ns,
                attention_mask=mask_ns,
            )

            prediction = output.prediction.float()
            target_x0 = target_dict["x_start"].float()
            if torch.isfinite(prediction).all() and torch.isfinite(target_x0).all():
                loss_rl, wstats = reward_weighted_diffusion_loss(
                    pred=prediction,
                    target=target_x0,
                    rewards=rewards_2d,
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
                    "weights": torch.zeros(B, NS, device=device),
                }

            # Decide jointly whether any rank has signal; skip the optimizer
            # (momentum and weight decay would otherwise still move weights).
            active_global = _global_sum(
                float(wstats["active_groups"].item()), device, is_distributed
            )
            optimizer.zero_grad(set_to_none=True)
            loss_rl.backward()          # always backward: keeps DDP collectives aligned
            if EVAL_ONLY:
                optimizer.zero_grad(set_to_none=True)     # evaluation: never update weights
            elif active_global > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ema.update(raw_model)
            else:
                optimizer.zero_grad(set_to_none=True)
                skipped_updates += 1

            n_groups = float(B)
            epoch_stats["safe_sample"] += float(valid_2d.float().mean().item())
            epoch_stats["safe_group"] += float(valid_2d.any(dim=1).float().mean().item())
            epoch_stats["crossing"] += (
                float(reward_info["crossing_flag"].float().mean().item())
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
            epoch_stats["anc_dp_better"] += float(anchor_dp_better.float().mean().item())
            epoch_stats["anc_full_strength"] += float(
                anchor_full_strength.float().mean().item()
            )
            epoch_stats["signal_group_count"] += n_groups
            epoch_stats["signal_no_eligible"] += float(
                signal_stats["no_eligible_groups"].item()
            )
            epoch_stats["signal_solo"] += float(
                signal_stats["solo_eligible_groups"].item()
            )
            epoch_stats["signal_multi"] += float(
                signal_stats["multi_eligible_groups"].item()
            )
            epoch_stats["signal_tie"] += float(signal_stats["tie_groups"].item())
            epoch_stats["signal_expected_active"] += float(
                signal_stats["expected_active_groups"].item()
            )
            epoch_stats["signal_actual_active"] += float(
                wstats["active_groups"].item()
            )
            epoch_stats["signal_multi_std_sum"] += float(
                signal_stats["multi_std_sum"].item()
            )
            for threshold in DEFAULT_TIE_THRESHOLDS:
                key = f"tie_groups_at_{threshold:.0e}"
                epoch_stats[f"signal_tie_at_{threshold:.0e}"] += float(
                    signal_stats[key].item()
                )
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
                    f"Safe: {valid_2d.float().mean().item():.2f} | "
                    f"Active: {float(wstats['active_groups'].item()) / n_groups:.2f} | "
                    f"NoEligible: {float(signal_stats['no_eligible_groups'].item()) / n_groups:.2f} | "
                    f"Tie: {float(signal_stats['tie_groups'].item()) / n_groups:.2f} | "
                    f"ESS: {float(wstats['ess_mean'].item()):.2f} | "
                    f"Anchor: {anchor_inject.float().mean().item():.2f}"
                )

        # ── end-of-epoch logging ──────────────────────────────────────────────
        if rank == 0:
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
                f"active_group={epoch_stats['active_group'] / _n:.3f} | "
                f"ess={epoch_stats['ess'] / _n:.2f} | "
                f"spread_m={epoch_stats['spread'] / _n:.1f} | "
                f"anchor_exists={epoch_stats['anc_exists'] / _n:.3f} | "
                f"anchor_safe={epoch_stats['anc_safe'] / _n:.3f} | "
                f"anchor_used={epoch_stats['anc_inject'] / _n:.3f} | "
                f"rescued_scenes={epoch_stats['anc_rescue'] / _n:.3f} | "
                f"anchor_dp_better={epoch_stats['anc_dp_better'] / _n:.3f} | "
                f"anchor_full_strength={epoch_stats['anc_full_strength'] / _n:.3f} | "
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
            print(
                "   🧩 anchor_reasons(all)="
                + ",".join(f"{k}:{v / _sc:.3f}" for k, v in reason_counts.items())
                + " | (blocked)="
                + ",".join(f"{k}:{v / _bl:.3f}" for k, v in reason_counts_blocked.items())
                + " | (detour)="
                + ",".join(f"{k}:{v / _dt:.3f}" for k, v in reason_counts_detour.items())
            )
            _groups = max(epoch_stats["signal_group_count"], 1.0)
            _multi = max(epoch_stats["signal_multi"], 1.0)
            print(
                f"   🧠 no_eligible_group={epoch_stats['signal_no_eligible'] / _groups:.3f} | "
                f"solo_eligible_group={epoch_stats['signal_solo'] / _groups:.3f} | "
                f"multi_eligible_group={epoch_stats['signal_multi'] / _groups:.3f} | "
                f"tie_group={epoch_stats['signal_tie'] / _groups:.3f} | "
                f"expected_active={epoch_stats['signal_expected_active'] / _groups:.3f} | "
                f"actual_active={epoch_stats['signal_actual_active'] / _groups:.3f} | "
                f"multi_reward_std_mean={epoch_stats['signal_multi_std_sum'] / _multi:.5f}"
            )
            print(
                "   🧪 counterfactual_ties="
                + ",".join(
                    f"{threshold:g}:{epoch_stats[f'signal_tie_at_{threshold:.0e}'] / _groups:.3f}"
                    for threshold in DEFAULT_TIE_THRESHOLDS
                )
            )

        if EVAL_ONLY:
            if rank == 0:
                _m = max(epoch_stats["n"], 1)
                print(
                    f"📏 EVAL ({epoch_stats['n']} batches on rank 0, checkpoint={ckpt_path}, "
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
                    # Records how this checkpoint was produced (the base
                    # contract above is intentionally left unchanged).
                    "rl_config": {
                        "reward_version": REWARD_VERSION,
                        "safety_gate": SAFETY_GATE,
                        "goal_clamp_norm": GOAL_CLAMP_NORM,
                        "min_group_std": MIN_GROUP_STD,
                        "sample_temperatures": SAMPLE_TEMPS,
                        "rollout_steps": ROLLOUT_STEPS,
                        "component_floor": COMPONENT_FLOOR,
                        "trainer": "train_rl_fix",
                        "geodesic_ranking_bonus": GEODESIC_RANKING_BONUS,
                        "anchor": {
                            "enabled": USE_ANCHOR,
                            "prob_start": ANCHOR_P0,
                            "prob_final": ANCHOR_P1,
                            "blocked_prob": ANCHOR_BLOCKED_P,
                            "max_detour_ratio": ANCHOR_MAX_DETOUR_RATIO,
                            "skip_expert_infeasible": ANCHOR_SKIP_EXPERT_INFEASIBLE,
                            "when_needed": ANCHOR_WHEN_NEEDED,
                            "weight_scale": ANCHOR_WEIGHT_SCALE,
                            "better_margin_m": ANCHOR_BETTER_MARGIN_M,
                            "jitter_m": ANCHOR_JITTER_M,
                            "speed_max": ANCHOR_SPEED_MAX,
                        },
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
        if is_distributed:
            dist.barrier()

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
