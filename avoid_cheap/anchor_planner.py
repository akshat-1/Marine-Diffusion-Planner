"""Exploration "anchor" trajectories derived from the reward's own rasters.

When none of the policy's samples finds a safe route around land, group-
relative reward weighting has nothing to learn from.  This module builds one
extra candidate per scene: the shortest free-space path to the goal, obtained
by walking downhill on the geodesic cost-to-go raster that the reward already
uses.  Because it is built from the same hull-buffered land geometry, it
cannot disagree with the reward about what counts as safe, and no separate
planner call is needed inside the training loop.

The path is smoothed (only as far as it stays clear of land), optionally
jittered laterally for diversity, then converted to the model's physical
action channels ``[vx, vy, relative_heading, yaw_rate]`` over the prediction
horizon.  Everything here is plain numpy so it can be tested without torch.

Conventions (identical to the reward / dataset):
* local fixed-anchor frame, metres; the ego starts at the origin,
* rasters are ``[rows=y, cols=x]`` with ``origin_xy`` the (x, y) of cell [0, 0],
* positions are ``dt * cumsum(velocity)`` starting from the origin,
* ``yaw_rate = wrap(heading_t - heading_{t-1}) / dt``.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

_NEIGHBOURS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _wrap(angle):
    return (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi


def sample_grid(field: np.ndarray, origin_xy: Sequence[float], cell_m: float,
                points_xy) -> np.ndarray:
    """Bilinear query; NaN for out-of-bounds points or non-finite cells."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    height, width = field.shape
    cx = (points[:, 0] - float(origin_xy[0])) / cell_m
    cy = (points[:, 1] - float(origin_xy[1])) / cell_m
    inside = (cx >= 0) & (cx <= width - 1) & (cy >= 0) & (cy <= height - 1)
    x0 = np.clip(np.floor(cx).astype(int), 0, width - 2)
    y0 = np.clip(np.floor(cy).astype(int), 0, height - 2)
    fx = np.clip(cx - x0, 0.0, 1.0)
    fy = np.clip(cy - y0, 0.0, 1.0)
    f = field.astype(np.float64)
    with np.errstate(invalid="ignore"):
        value = (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy)
                 + f[y0 + 1, x0] * (1 - fx) * fy + f[y0 + 1, x0 + 1] * fx * fy)
    value = np.where(inside & np.isfinite(value), value, np.nan)
    return value


def path_is_clear(path: np.ndarray, land_sdf: np.ndarray, origin_xy, cell_m: float,
                  spacing_m: float = 25.0) -> bool:
    """True if every sample along the polyline has positive clearance."""
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 2:
        return False
    samples = [path[:1]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / spacing_m)))
        t = (np.arange(1, n + 1) / n)[:, None]
        samples.append(a + t * (b - a))
    values = sample_grid(land_sdf, origin_xy, cell_m, np.concatenate(samples))
    return bool(np.isfinite(values).all() and (values > 0.0).all())


def geodesic_descent_path(geodesic: np.ndarray, origin_xy, cell_m: float,
                          start_xy=(0.0, 0.0), goal_xy=None) -> Optional[np.ndarray]:
    """Steepest descent on a cost-to-go raster; None if the start is unroutable."""
    g = np.asarray(geodesic, dtype=np.float64)
    height, width = g.shape
    finite = np.isfinite(g)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    col = int(round((start_xy[0] - ox) / cell_m))
    row = int(round((start_xy[1] - oy) / cell_m))
    if not (0 <= row < height and 0 <= col < width):
        return None
    if not finite[row, col]:
        best = None
        for radius in (1, 2, 3):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    r, c = row + dr, col + dc
                    if 0 <= r < height and 0 <= c < width and finite[r, c]:
                        d = dr * dr + dc * dc
                        if best is None or d < best[0]:
                            best = (d, r, c)
            if best is not None:
                break
        if best is None:
            return None
        row, col = best[1], best[2]
    cost = g[row, col]
    path = [(float(start_xy[0]), float(start_xy[1]))]
    for _ in range(height * width):
        choice, choice_cost = None, cost
        for dr, dc in _NEIGHBOURS:
            r, c = row + dr, col + dc
            if 0 <= r < height and 0 <= c < width and finite[r, c] and g[r, c] < choice_cost - 1e-9:
                choice, choice_cost = (r, c), g[r, c]
        if choice is None:
            break
        row, col = choice
        cost = choice_cost
        path.append((ox + col * cell_m, oy + row * cell_m))
    if goal_xy is not None and np.hypot(path[-1][0] - goal_xy[0], path[-1][1] - goal_xy[1]) <= 2.0 * cell_m:
        path.append((float(goal_xy[0]), float(goal_xy[1])))
    arr = np.asarray(path, dtype=np.float64)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-6])
    arr = arr[keep]
    return arr if len(arr) >= 2 else None


def _subsample(path: np.ndarray, stride: int) -> np.ndarray:
    if stride <= 1 or len(path) <= 2:
        return path
    idx = list(range(0, len(path), stride))
    if idx[-1] != len(path) - 1:
        idx.append(len(path) - 1)
    return path[idx]


def _smooth(path: np.ndarray, iterations: int) -> np.ndarray:
    out = path.copy()
    for _ in range(iterations):
        if len(out) < 3:
            break
        out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
    return out


def _jitter(path: np.ndarray, sigma_m: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth lateral offset that is zero at both ends."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return path
    u = s / s[-1]
    knots = np.linspace(0.0, 1.0, 6)
    offsets = np.concatenate([[0.0], rng.normal(0.0, sigma_m, size=4), [0.0]])
    lateral = np.interp(u, knots, offsets)
    tangent = np.gradient(path, axis=0)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = tangent / np.maximum(norm, 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    return path + lateral[:, None] * normal


def resample_to_actions(path: np.ndarray, dt: float, horizon: int, initial_heading: float,
                        v_min: float = 1.0, v_max: float = 10.0) -> Optional[np.ndarray]:
    """Arc-length resample to ``[horizon, 4]`` = [vx, vy, heading, yaw_rate]."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-6:
        return None
    # Pace the route so it finishes inside the horizon if the speed cap allows;
    # otherwise only the first part of a long detour fits (and is taught).
    speed = float(np.clip(total / (horizon * dt), v_min, v_max))
    targets = np.minimum(speed * dt * np.arange(1, horizon + 1), total)
    points = np.stack([np.interp(targets, s, path[:, 0]), np.interp(targets, s, path[:, 1])], axis=1)
    previous = np.vstack([path[:1], points[:-1]])
    velocity = (points - previous) / dt
    heading = np.empty(horizon)
    last = float(initial_heading)
    for k in range(horizon):
        if np.hypot(*velocity[k]) > 1e-3:
            last = math.atan2(velocity[k, 1], velocity[k, 0])
        heading[k] = last
    heading = _wrap(heading)
    yaw = _wrap(heading - np.concatenate([[initial_heading], heading[:-1]])) / dt
    return np.column_stack([velocity, heading, yaw]).astype(np.float32)


def build_anchor_actions(geodesic, land_sdf, origin_xy, cell_m, goal_xy, dt, initial_heading=0.0,
                         *, horizon: int = 15, v_min: float = 1.0, v_max: float = 10.0,
                         jitter_m: float = 0.0, rng: Optional[np.random.Generator] = None
                         ) -> Optional[np.ndarray]:
    """Physical ``[horizon, 4]`` anchor actions, or None if no clear path exists."""
    geodesic = np.asarray(geodesic)
    land_sdf = np.asarray(land_sdf)
    raw = geodesic_descent_path(geodesic, origin_xy, cell_m, (0.0, 0.0), goal_xy)
    if raw is None:
        return None
    chosen = None
    for stride, iterations in ((3, 6), (3, 3), (3, 1), (1, 0)):
        candidate = _smooth(_subsample(raw, stride), iterations)
        if path_is_clear(candidate, land_sdf, origin_xy, cell_m):
            chosen = candidate
            break
    if chosen is None:
        return None
    if jitter_m > 0.0 and rng is not None:
        jittered = _jitter(chosen, jitter_m, rng)
        if path_is_clear(jittered, land_sdf, origin_xy, cell_m):
            chosen = jittered
    actions = resample_to_actions(chosen, dt, horizon, initial_heading, v_min, v_max)
    if actions is None:
        return None
    # The executed chords (not just the polyline vertices) must also be clear.
    waypoints = np.vstack([[0.0, 0.0], np.cumsum(actions[:, :2], axis=0) * dt])
    if not path_is_clear(waypoints, land_sdf, origin_xy, cell_m):
        return None
    return actions
