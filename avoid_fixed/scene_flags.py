"""Per-scene geometry flags on the reward raster (no side effects; shared by trainer + labeller).

* ``blocked``       straight line ship -> goal touches buffered land (SDF <= 0)
* ``start_unclear`` the start point has non-positive / non-finite clearance
* ``goal_unclear``  the goal point has non-positive / non-finite clearance
* ``expert_clear``  the expert's own trajectory is clear, judged like the reward judges a sample
* ``detour``        = blocked & ~start_unclear (the scenes that measure routing)
* ``clean_detour``  = detour & expert_clear   (the expert itself shows a legal way round)
"""

from __future__ import annotations

import numpy as np
import torch

from .anchor_planner import path_is_clear, sample_grid, segment_min_clearance

SCENE_CATEGORIES = ("open", "start_inside", "detour_expert_violates", "clean_detour")


def scene_geometry_flags_np(sdf, org, cel, gxy):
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
    return blocked, start_unclear, goal_unclear


def expert_clear_flags_np(sdf, org, cel, xy):
    clear = np.zeros(xy.shape[0], dtype=bool)
    for b in range(xy.shape[0]):
        pts = np.vstack([[0.0, 0.0], xy[b]]).astype(np.float64)
        clear[b] = bool(np.isfinite(pts).all() and path_is_clear(pts, sdf[b], org[b], float(cel[b])))
    return clear


def _np(t):
    return t.detach().float().cpu().numpy()


def scene_geometry_flags(land_sdf, origin, cell, goal):
    """Torch wrapper: ``[B]`` bool tensors (blocked, start_unclear, goal_unclear) on goal.device."""
    out = scene_geometry_flags_np(_np(land_sdf), _np(origin), _np(cell), _np(goal))
    return tuple(torch.from_numpy(x).to(goal.device) for x in out)


def expert_clear_flags(land_sdf, origin, cell, expert_xy):
    """Torch wrapper: ``[B]`` bool, the expert path (origin + waypoints) is clear on the raster."""
    out = expert_clear_flags_np(_np(land_sdf), _np(origin), _np(cell), _np(expert_xy))
    return torch.from_numpy(out).to(expert_xy.device)


def categorize(blocked, start_unclear, expert_clear):
    """Numpy arrays -> int category codes indexing ``SCENE_CATEGORIES``."""
    blocked = np.asarray(blocked, bool)
    start_unclear = np.asarray(start_unclear, bool)
    expert_clear = np.asarray(expert_clear, bool)
    cat = np.zeros(blocked.shape, dtype=np.int8)                      # open
    cat[start_unclear] = 1                                            # start_inside
    detour = blocked & ~start_unclear
    cat[detour & ~expert_clear] = 2                                   # detour_expert_violates
    cat[detour & expert_clear] = 3                                    # clean_detour
    return cat
