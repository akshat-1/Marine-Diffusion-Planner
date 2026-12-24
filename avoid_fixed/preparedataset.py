import math
import os
import sys
import tempfile
import time
from pathlib import Path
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
from torch.utils.data import Dataset
# Assuming you use commonocean/commonroad XML readers, or a lightweight custom XML parser
from commonocean.common.file_reader import CommonOceanFileReader

from .maritime_raster import (
    DEFAULT_CELL_SIZE_M,
    DEFAULT_HALF_EXTENT_M,
    build_navigation_rasters,
)


DATASET_CONTRACT_VERSION = 5
INDEX_CACHE_FORMAT_VERSION = 1
INDEX_CACHE_LOCK_TIMEOUT_SECONDS = 120.0
INDEX_CACHE_STALE_LOCK_SECONDS = 600.0
CONTEXT_FEATURE_DIM = 7
CONTEXT_FEATURE_CHANNELS = (
    "x", "y", "vx_anchor", "vy_anchor", "relative_heading", "yaw_rate", "drift_angle",
)
CANONICAL_ACTION_CHANNELS = (2, 3, 4, 5)  # [vx_anchor, vy_anchor, relative_heading, yaw_rate]


from .checkpoint_contract import SCENARIO_SWAY_SIGN, SCENARIO_YAW_RATE_SIGN, STATE_SIGNS  # noqa: E402


def scenario_body_motion(state):
    """(surge u, sway v [+port], yaw rate r [+CCW]) of a scenario state, in the convention of
    ``orientation`` (math, counter-clockwise).  The scenario files store sway +starboard and yaw
    rate +clockwise (nautical); see checkpoint_contract.STATE_SIGNS and FIXES.md."""
    u = float(getattr(state, "velocity", 0.0) or 0.0)
    v = SCENARIO_SWAY_SIGN * float(getattr(state, "velocity_y", 0.0) or 0.0)
    r = SCENARIO_YAW_RATE_SIGN * float(getattr(state, "yaw_rate", 0.0) or 0.0)
    return u, v, r


def _synthetic_target_states(real_states, future):
    """State objects for a synthetic future: rows (x, y, orientation, velocity, velocityY, yawRate) in
    the scenario files' stored (nautical) convention, timestamps taken from the real target frames."""
    import types
    future = np.asarray(future, dtype=np.float64)
    if future.shape != (len(real_states), 6) or not np.all(np.isfinite(future)):
        raise ValueError(f"synthetic future must be finite with shape ({len(real_states)}, 6)")
    return [types.SimpleNamespace(position=np.array(row[:2]), orientation=float(row[2]), velocity=float(row[3]),
                                  velocity_y=float(row[4]), yaw_rate=float(row[5]),
                                  time_step=getattr(real, "time_step", None))
            for real, row in zip(real_states, future)]


def _state_time_step(state, fallback):
    """Read the CommonOcean timestamp instead of treating list position as time."""
    value = getattr(state, "time_step", fallback)
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid state.time_step={value!r}") from exc
    return value


def _ordered_states(obstacle):
    """Return one state per actual timestamp in chronological order."""
    if obstacle is None or not hasattr(obstacle, "initial_state"):
        return []
    states = [obstacle.initial_state]
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None) if prediction is not None else None
    if trajectory is not None:
        states.extend(list(getattr(trajectory, "state_list", [])))

    by_time = {}
    for fallback, state in enumerate(states):
        time_step = _state_time_step(state, fallback)
        # The initial state is authoritative when a trajectory redundantly
        # repeats the same timestamp.
        by_time.setdefault(time_step, state)
    return [by_time[t] for t in sorted(by_time)]


def _state_lookup(states):
    return {_state_time_step(state, i): state for i, state in enumerate(states)}


def _elapsed_seconds(previous, current, scenario_dt):
    """Return a finite positive elapsed time from CommonOcean timestamps."""
    previous_t = _state_time_step(previous, 0)
    current_t = _state_time_step(current, previous_t + 1)
    if current_t != previous_t + 1:
        raise ValueError(
            f"non-consecutive state interval ({previous_t} -> {current_t})"
        )
    elapsed = (current_t - previous_t) * float(scenario_dt)
    if not np.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError(
            f"invalid state interval ({previous_t} -> {current_t}) for scenario dt={scenario_dt}"
        )
    return float(elapsed)


def close_polygon_vertices(vertices):
    """Return finite polygon vertices with an explicit closing vertex."""
    values = np.asarray(vertices, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    values = values[:, :2]
    values = values[np.isfinite(values).all(axis=1)]
    if len(values) == 0:
        return values.reshape(0, 2)
    if len(values) > 1 and np.linalg.norm(values[0] - values[-1]) > 1e-6:
        values = np.vstack([values, values[0]])
    return values


def resample_closed_polygon(vertices, n_points=20):
    """Resample a closed polygon with the same endpoint convention as inference.

    The returned mask is ``True`` for padded points and ``False`` for actual
    polygon points.  For polygons shorter than ``n_points`` the explicit
    closing point is retained; longer polygons are uniformly sampled with
    ``endpoint=False`` so the first point is not duplicated.
    """
    n_points = int(n_points)
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    values = close_polygon_vertices(vertices)
    if len(values) == 0:
        return np.zeros((n_points, 2), dtype=np.float32), np.ones((n_points,), dtype=bool)
    if len(values) <= n_points:
        out = np.zeros((n_points, 2), dtype=np.float32)
        point_mask = np.ones((n_points,), dtype=bool)
        out[:len(values)] = values
        point_mask[:len(values)] = False
        return out, point_mask

    segment_lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if not np.isfinite(total) or total <= 1e-9:
        out = np.zeros((n_points, 2), dtype=np.float32)
        out[:] = values[0]
        return out, np.zeros((n_points,), dtype=bool)

    distances = np.linspace(0.0, total, n_points, endpoint=False)
    result = np.zeros((n_points, 2), dtype=np.float32)
    for i, distance in enumerate(distances):
        segment = min(max(int(np.searchsorted(cumulative, distance, side="right") - 1), 0), len(segment_lengths) - 1)
        fraction = (distance - cumulative[segment]) / max(segment_lengths[segment], 1e-9)
        result[i] = values[segment] + fraction * (values[segment + 1] - values[segment])
    return result, np.zeros((n_points,), dtype=bool)


def _shape_polygon_parts(shape):
    """Extract finite closed exterior rings from polygon-like shapes.

    A MultiPolygon is expanded into independent components so complete static
    supervision is not lost when the encoder's polyline cap is reached.  The
    compact tensor contract still represents each component as one closed ring;
    exact hole semantics remain a conservative land boundary for the safety
    loss rather than being silently discarded.
    """
    if shape is None:
        return []
    geometry = getattr(shape, "shapely_object", None)
    if geometry is None:
        geometry = shape
    if geometry is not None:
        if hasattr(geometry, "exterior"):
            vertices = close_polygon_vertices(np.asarray(geometry.exterior.coords))
            return [vertices] if len(vertices) else []
        parts = []
        for component in getattr(geometry, "geoms", ()) or ():
            if hasattr(component, "exterior"):
                vertices = close_polygon_vertices(np.asarray(component.exterior.coords))
                if len(vertices):
                    parts.append(vertices)
        if parts:
            return parts
    vertices = getattr(shape, "vertices", None)
    if callable(vertices):
        vertices = vertices()
    if vertices is None:
        getter = getattr(shape, "get_vertices", None)
        if callable(getter):
            vertices = getter()
    if vertices is None:
        polygon = getattr(shape, "shapely_object", None)
        if polygon is not None and hasattr(polygon, "exterior"):
            vertices = np.asarray(polygon.exterior.coords)
    closed = close_polygon_vertices(vertices if vertices is not None else [])
    return [closed] if len(closed) else []


def variable_size_collate(samples):
    """Stack the fixed-size 7D model tensors without raw geometry collation."""
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    batch = {}
    keys = set().union(*(sample.keys() for sample in samples))
    for key in sorted(keys):
        values = [sample[key] for sample in samples]
        if all(isinstance(value, torch.Tensor) for value in values):
            batch[key] = torch.stack(values, dim=0)
            continue
        try:
            batch[key] = torch.as_tensor(values)
        except (TypeError, ValueError, RuntimeError):
            batch[key] = values
    return batch



MAP_MODES = ("ring", "local_tiles")
MAP_CROP_RADIUS_M = 2000.0
MAP_TILE_M = 300.0
MAP_POINTS = 20


def _egocentric_xy(points, ego_x, ego_y, ego_theta):
    """Same rotation as ``AISScenarioDataset._transform_to_egocentric`` (positions only)."""
    pts = np.asarray(points, dtype=np.float64)
    dx = pts[:, 0] - ego_x
    dy = pts[:, 1] - ego_y
    cos_t = np.cos(-ego_theta)
    sin_t = np.sin(-ego_theta)
    return np.stack([cos_t * dx - sin_t * dy, sin_t * dx + cos_t * dy], axis=1).astype(np.float32)


def _ring_candidates(static_obstacles, ego_xy):
    """Legacy encoding: every polygon part, resampled to 20 points over its WHOLE perimeter."""
    candidates = []
    for obstacle in static_obstacles:
        shape = getattr(obstacle, "obstacle_shape", None)
        for part_idx, closed in enumerate(_shape_polygon_parts(shape)):
            distance = float(np.min(np.linalg.norm(closed - ego_xy, axis=1)))
            sampled, sampled_mask = resample_closed_polygon(closed, n_points=MAP_POINTS)
            candidates.append((distance, int(getattr(obstacle, "obstacle_id", 0)), part_idx, sampled, sampled_mask))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates


def _obstacle_geometry(obstacle):
    """Shapely land geometry of one static obstacle, or ``None``.

    Deliberately NOT repaired with ``buffer(0)`` / ``make_valid`` and never unioned: those
    constructive GEOS calls are unbounded in cost on large self-intersecting coastline polygons and
    cannot be interrupted from Python.  Callers only use ``clip_by_rect`` (robust to invalid input)
    and ``distance``; ``stress_geometry.py`` measured max 3.7 s / p99 0.48 s per window on 4,500
    coastal windows."""
    from shapely.geometry import Polygon

    shape = getattr(obstacle, "obstacle_shape", None)
    geometry = getattr(shape, "shapely_object", None) if shape is not None else None
    if geometry is None or getattr(geometry, "is_empty", True) or not hasattr(geometry, "area"):
        parts = [Polygon(p) for p in _shape_polygon_parts(shape) if len(p) >= 4]
        if not parts:
            return None
        from shapely.geometry import MultiPolygon
        geometry = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return None if geometry.is_empty else geometry


def _densify_closed(closed, step_m):
    """Insert vertices so no edge is longer than ``step_m``; the uniform arc-length resampler then
    spreads all 20 points along the ring (a bare 5-vertex rectangle would otherwise stay 5 points)."""
    pts = [closed[0]]
    for a, b in zip(closed[:-1], closed[1:]):
        k = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / max(step_m, 1e-6))))
        for t in range(1, k + 1):
            pts.append(a + (b - a) * (t / k))
    return np.asarray(pts, dtype=np.float64)


GEOMETRY_NAN_EVENTS = {"distance_nan": 0, "distance_unresolved": 0}


def _safe_distance(geometry, other):
    """``geometry.distance(other)`` that never silently yields NaN.

    GEOS returns NaN (with a RuntimeWarning) for some clipped/invalid coastline geometries.  Retry
    per component and take the finite minimum; return NaN only when no component gives a finite
    distance.  Events are counted in ``GEOMETRY_NAN_EVENTS`` (per process)."""
    with np.errstate(invalid="ignore"):
        d = float(geometry.distance(other))
        if math.isfinite(d):
            return d
        GEOMETRY_NAN_EVENTS["distance_nan"] += 1
        best = float("nan")
        for part in getattr(geometry, "geoms", [geometry]):
            if part is None or part.is_empty:
                continue
            for piece in ([part] if part.geom_type != "Polygon" else [part, part.exterior]):
                dp = float(piece.distance(other))
                if math.isfinite(dp) and not (dp >= best):
                    best = dp
        if not math.isfinite(best):
            GEOMETRY_NAN_EVENTS["distance_unresolved"] += 1
        return best


def _polygons_of(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]


def _tile_candidates(static_obstacles, ego_xy, crop_radius_m, tile_m):
    """Local encoding with the same tensor budget: land within ``crop_radius_m`` of the ship is cut
    into ``tile_m`` squares (``clip_by_rect`` per obstacle and tile, no unions); every tile piece that
    contains REAL coastline becomes one closed land polygon (~tile_m/5 point spacing). Nearest first.

    Pieces are genuine land polygons, so closed-ring semantics (inside = land) used by the encoder
    and by ``compute_ic_rcdl_obstacle_loss`` still hold; tile edges inside land are just land."""
    import shapely
    from shapely.errors import GEOSException
    from shapely.geometry import Point

    ex, ey = float(ego_xy[0]), float(ego_xy[1])
    ego = Point(ex, ey)
    r = float(crop_radius_m)
    n = int(math.ceil(r / tile_m))
    candidates = []
    for obstacle in static_obstacles:
        geometry = _obstacle_geometry(obstacle)
        if geometry is None:
            continue
        try:
            local = shapely.clip_by_rect(geometry, ex - r, ey - r, ex + r, ey + r)
            if local is None or local.is_empty or local.area <= 0.0:
                continue
            coast = shapely.clip_by_rect(geometry.boundary, ex - r, ey - r, ex + r, ey + r)
        except GEOSException:
            continue                              # malformed obstacle (e.g. 3-point ring): leave it out
        if coast is None or coast.is_empty:
            continue
        oid = int(getattr(obstacle, "obstacle_id", 0))
        lx0, ly0, lx1, ly1 = local.bounds
        for ix in range(-n, n):
            x0 = ex + ix * tile_m
            if x0 > lx1 or x0 + tile_m < lx0:
                continue
            for iy in range(-n, n):
                y0 = ey + iy * tile_m
                if y0 > ly1 or y0 + tile_m < ly0:
                    continue
                if math.hypot(max(x0 - ex, 0.0, ex - (x0 + tile_m)), max(y0 - ey, 0.0, ey - (y0 + tile_m))) > r:
                    continue                      # tile entirely outside the crop disk
                try:
                    tile_coast = shapely.clip_by_rect(coast, x0, y0, x0 + tile_m, y0 + tile_m)
                    if tile_coast is None or tile_coast.is_empty or tile_coast.length < 1.0:
                        continue                  # no real shoreline in this tile: interior land / water
                    piece = shapely.clip_by_rect(local, x0, y0, x0 + tile_m, y0 + tile_m)
                except GEOSException:
                    continue                      # GEOS rejects a degenerate ring: skip this tile's piece
                for k, poly in enumerate(_polygons_of(piece)):
                    if poly.area < 1.0:
                        continue
                    closed = _densify_closed(close_polygon_vertices(np.asarray(poly.exterior.coords)),
                                             step_m=tile_m / (2.0 * MAP_POINTS))
                    sampled, sampled_mask = resample_closed_polygon(closed, n_points=MAP_POINTS)
                    dist = _safe_distance(poly, ego)
                    if not math.isfinite(dist):
                        continue                  # malformed piece: leave it out of the encoding
                    candidates.append((dist, oid, (ix * 100003 + iy) * 64 + k, sampled, sampled_mask))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates


def expert_path_clear_exact(static_obstacles, path_world, ego_length_m, ego_width_m,
                            margin_m=25.0, crop_radius_m=3000.0):
    """True when the expert path (world-frame points, start first) keeps more than the hull radius
    (0.5*max(L, W) + margin, the reward's buffer) from every land polygon, judged on EXACT polygons
    (``distance``; no buffer/union construction).  Start-inside-land windows are False."""
    import shapely
    from shapely.geometry import LineString, Point
    from .maritime_raster import conservative_hull_radius

    pts = np.asarray(path_world, dtype=np.float64)[:, :2]
    if len(pts) < 1 or not np.isfinite(pts).all():
        return False
    radius = conservative_hull_radius(ego_length_m, ego_width_m, margin_m)
    path = LineString(pts.tolist()) if len(np.unique(np.round(pts, 6), axis=0)) >= 2 else Point(*pts[0])
    x0, y0 = pts.min(axis=0) - radius - 1.0
    x1, y1 = pts.max(axis=0) + radius + 1.0
    for obstacle in static_obstacles:
        geometry = _obstacle_geometry(obstacle)
        if geometry is None:
            continue
        local = shapely.clip_by_rect(geometry, x0, y0, x1, y1)
        if local is None or local.is_empty:
            continue
        d = _safe_distance(local, path)
        if not math.isfinite(d) or d <= radius:
            return False                          # too close, or unknown: do not count as clear
    return True


HISTORY_MARGIN_BEAM_FRAC = 0.5      # default hull margin of the history check: half the ship's beam (2026-12-20)


def history_margin_m(width_m, frac=HISTORY_MARGIN_BEAM_FRAC):
    """Hull margin of the history check: frac x beam; an unknown beam (missing / <= 1 m in AIS) counts as 10 m."""
    try:
        w = float(width_m)
    except (TypeError, ValueError):
        w = 0.0
    return float(frac) * (w if w > 1.0 else 10.0)


def history_crosses_land(hist_xy, land_geoms, margin_m=0.0):
    """True if the recorded history touches land: a history point lies inside land, the history polyline runs
    through land (criterion of audit_history_land.py), or -- with ``margin_m`` > 0 -- the polyline comes closer
    than ``margin_m`` to land (hull margin; callers pass half the ship's beam, so a hull sailing along the recorded
    centre line would overlap land).  Each polygon is first clipped to the history's bounding box grown by the
    margin (clip_by_rect is robust to invalid input; the cut edges stay > margin away), so the cost is bounded."""
    import shapely
    from shapely.geometry import LineString, Point
    pts = np.asarray(hist_xy, float)
    if not land_geoms or len(pts) == 0:
        return False
    m = max(0.0, float(margin_m or 0.0))
    x0, y0 = pts.min(axis=0) - m - 1.0
    x1, y1 = pts.max(axis=0) + m + 1.0
    P = shapely.points(pts)
    line = LineString(pts) if len(pts) > 1 else Point(*pts[0])
    for g in land_geoms:
        try:
            gx0, gy0, gx1, gy1 = g.bounds
            if gx0 > x1 or gx1 < x0 or gy0 > y1 or gy1 < y0:
                continue
            c = shapely.clip_by_rect(g, x0, y0, x1, y1)
            if c.is_empty:
                continue
            if bool(shapely.contains(c, P).any()):
                return True
            if len(pts) > 1 and line.intersects(c) and float(line.intersection(c).length) > 0.0:
                return True
            if m > 0.0 and float(c.distance(line)) < m:
                return True
        except shapely.errors.GEOSException:
            continue
    return False


def build_map_polylines(static_obstacles, ego_x, ego_y, ego_theta, *, max_polylines=20,
                        mode="ring", crop_radius_m=MAP_CROP_RADIUS_M, tile_m=MAP_TILE_M):
    """Encoder map tensor ``(map_lines [P,20,2] egocentric metres, map_mask [P], map_point_mask [P,20])``.

    Masks are True for padding.  ``mode="ring"`` reproduces the original (epoch-100 base) contract
    bit-for-bit; ``mode="local_tiles"`` is the fixed, locally resolved encoding.  Training and
    inference MUST use the same mode (it is recorded in checkpoints as ``map_mode``)."""
    if mode not in MAP_MODES:
        raise ValueError(f"map mode must be one of {MAP_MODES}, got {mode!r}")
    ego_xy = np.asarray([ego_x, ego_y], dtype=np.float64)
    if mode == "ring":
        candidates = _ring_candidates(static_obstacles, ego_xy)
    else:
        candidates = _tile_candidates(static_obstacles, ego_xy, float(crop_radius_m), float(tile_m))
    map_lines = np.zeros((max_polylines, MAP_POINTS, 2), dtype=np.float32)
    map_mask = np.ones((max_polylines,), dtype=bool)
    map_point_mask = np.ones((max_polylines, MAP_POINTS), dtype=bool)
    for line_idx, (_, _, _, sampled, sampled_mask) in enumerate(candidates[:max_polylines]):
        map_mask[line_idx] = False
        map_point_mask[line_idx] = sampled_mask
        map_lines[line_idx] = _egocentric_xy(sampled, ego_x, ego_y, ego_theta)
    return map_lines, map_mask, map_point_mask


class AISScenarioDataset(Dataset):
    def __init__(
        self,
        scenario_dir,
        obs_frames=20,
        pred_frames=20,
        max_agents=10,
        max_polylines=20,
        max_scenarios=None,
        *,
        build_reward_rasters=False,
        reward_raster_cell_size_m=DEFAULT_CELL_SIZE_M,
        reward_raster_half_extent_m=DEFAULT_HALF_EXTENT_M,
        reward_land_margin_m=0.0,
        map_mode="ring",
        map_crop_radius_m=MAP_CROP_RADIUS_M,
        map_tile_m=MAP_TILE_M,
        expert_clear_check=False,
        expert_clear_margin_m=25.0,
        expert_history_check=False,
        index_cache_file=None,
        clearance_raster=None,
        land_input_raster=None,
    ):
        super().__init__()
        # Optional raw-land signed-distance raster for the mid-training v2 barrier loss
        # (dict: cell_size_m, half_extent_m, visible_radius_m); see buffer_rule.land_clearance_raster.
        self.clearance_raster = dict(clearance_raster) if clearance_raster else None
        # Optional second raster, used only as the clearance-map MODEL INPUT (result["land_in_sdf"]), for evaluators
        # that score with a different raster than the land-map branch was trained on (2026-12-23, perception audit
        # P8: eval_buffer scores with all land, visible_radius None; train_midtrain_v2 feeds land within 2 km).
        self.land_input_raster = dict(land_input_raster) if land_input_raster else None
        if map_mode not in MAP_MODES:
            raise ValueError(f"map_mode must be one of {MAP_MODES}, got {map_mode!r}")
        self.map_mode = str(map_mode)
        self.map_crop_radius_m = float(map_crop_radius_m)
        self.map_tile_m = float(map_tile_m)
        # Optional per-window flag (exact geometry): does the expert itself stay out of buffered land?
        self.expert_clear_check = bool(expert_clear_check)
        self.expert_clear_margin_m = float(expert_clear_margin_m)
        self.expert_history_check = bool(expert_history_check)
        if scenario_dir is None:
            raise ValueError("scenario_dir is required")
        self.scenario_dir = str(Path(scenario_dir).expanduser().resolve())
        if not os.path.isdir(self.scenario_dir):
            raise FileNotFoundError(f"scenario directory does not exist: {self.scenario_dir}")
        self.obs_frames = int(obs_frames)
        self.pred_frames = int(pred_frames)
        if self.obs_frames <= 0 or self.pred_frames <= 0:
            raise ValueError("obs_frames and pred_frames must be positive")
        self.window_size = self.obs_frames + self.pred_frames
        self.max_agents = int(max_agents)
        self.max_polylines = int(max_polylines)
        if self.max_agents < 0 or self.max_polylines < 0:
            raise ValueError("max_agents and max_polylines cannot be negative")
        self.max_scenarios = None if max_scenarios is None else int(max_scenarios)
        if self.max_scenarios is not None and self.max_scenarios < 0:
            raise ValueError("max_scenarios cannot be negative")
        self.build_reward_rasters = bool(build_reward_rasters)
        self.reward_raster_cell_size_m = float(reward_raster_cell_size_m)
        self.reward_raster_half_extent_m = float(reward_raster_half_extent_m)
        self.reward_land_margin_m = float(reward_land_margin_m)
        if (
            not np.isfinite(self.reward_raster_cell_size_m)
            or self.reward_raster_cell_size_m <= 0.0
            or not np.isfinite(self.reward_raster_half_extent_m)
            or self.reward_raster_half_extent_m <= 0.0
            or not np.isfinite(self.reward_land_margin_m)
            or self.reward_land_margin_m < 0.0
        ):
            raise ValueError("reward raster dimensions/margin must be finite and valid")
        cache_override = os.environ.get("AIS_INDEX_CACHE")
        if index_cache_file is not None:          # explicit cache (e.g. a second, synthetic scenario dir)
            cache_override = str(index_cache_file)
            if not os.path.isfile(cache_override):
                cache_override = None
        self.cache_file = (
            str(index_cache_file) if (index_cache_file is not None and cache_override is None) else
            cache_override
            if cache_override and os.path.isfile(cache_override)
            else (os.path.join(self.scenario_dir, ".index_cache.pkl") if max_scenarios is None else None)
        )
        self.cache_key = {
            "version": DATASET_CONTRACT_VERSION,
            "obs_frames": self.obs_frames,
            "pred_frames": self.pred_frames,
            "max_agents": self.max_agents,
            "max_polylines": self.max_polylines,
            "max_scenarios": self.max_scenarios,
        }
        
        all_files = sorted(
            os.path.join(self.scenario_dir, f)
            for f in os.listdir(self.scenario_dir)
            if f.endswith('.xml')
        )
        if self.max_scenarios is not None and len(all_files) > self.max_scenarios:
            self.scenario_files = all_files[:self.max_scenarios]
        else:
            self.scenario_files = all_files

        self.index_map = []
        
        # Try loading index_map from disk cache to make startup instant
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                import pickle
                with open(self.cache_file, "rb") as f:
                    cached_data = pickle.load(f)
                if not isinstance(cached_data, dict):
                    raise ValueError("index cache payload must be a dictionary")
                cache_format_version = cached_data.get("format_version")
                if cache_format_version not in (None, INDEX_CACHE_FORMAT_VERSION):
                    raise ValueError("index cache format version does not match")
                cached_index_map = cached_data.get("index_map")
                cached_file_list = cached_data.get("files")
                if not isinstance(cached_index_map, list):
                    raise ValueError("index cache index_map must be a list")
                if not isinstance(cached_file_list, (set, list, tuple)):
                    raise ValueError("index cache files must be a sequence")
                cached_files = {
                    os.path.join(self.scenario_dir, os.path.basename(path))
                    for path in cached_file_list
                }
                self.index_map = cached_index_map
                for item in self.index_map:
                    if not isinstance(item, dict) or not {
                        "file_path", "ego_id", "start_frame"
                    }.issubset(item):
                        raise ValueError("index cache contains a malformed window entry")
                    item["file_path"] = os.path.join(
                        self.scenario_dir,
                        os.path.basename(str(item["file_path"])),
                    )
                cached_key = cached_data.get("cache_key")
                current_files = set(self.scenario_files)
                cache_shape_keys = (
                    "obs_frames", "pred_frames", "max_agents",
                    "max_polylines", "max_scenarios",
                )
                version_four_index_is_compatible = (
                    isinstance(cached_key, dict)
                    and cached_key.get("version") == DATASET_CONTRACT_VERSION - 1
                    and all(
                        cached_key.get(key) == self.cache_key.get(key)
                        for key in cache_shape_keys
                    )
                )
                if cached_key != self.cache_key and not version_four_index_is_compatible:
                    raise ValueError("index cache configuration/version does not match")
                
                # Check for any new XML files added since cache creation
                new_files = sorted(current_files - cached_files)   # sorted: index ids must not depend on set order
                removed_files = cached_files - current_files
                if removed_files:
                    print(f"Notice index cache has {len(removed_files)} removed scenario files; rebuilding index map...")
                    self._build_index_map()
                elif new_files:
                    print(f"⚡ Instant Cache Loaded ({len(self.index_map)} windows). Indexing {len(new_files)} new XML files...")
                    self._build_index_map(files_to_process=new_files)
                else:
                    print(f"⚡ Instant Cache Loaded: {len(self.index_map)} active sliding windows ready across {len(cached_files)} scenarios.")
            except Exception as e:
                print(f"Notice reading index cache ({e}), rebuilding index map...")
                self._build_index_map()
        else:
            self._build_index_map()

    def _save_cache(self):
        if self.cache_file:
            lock_path = self.cache_file + ".lock"
            lock_fd = None
            try:
                import pickle
                deadline = time.monotonic() + INDEX_CACHE_LOCK_TIMEOUT_SECONDS
                while lock_fd is None:
                    try:
                        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    except FileExistsError:
                        try:
                            if (
                                time.time() - os.path.getmtime(lock_path)
                                > INDEX_CACHE_STALE_LOCK_SECONDS
                            ):
                                os.unlink(lock_path)
                                continue
                        except FileNotFoundError:
                            continue
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"timed out waiting for index cache lock: {lock_path}")
                        time.sleep(0.05)
                cache_dir = os.path.dirname(self.cache_file)
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=cache_dir,
                    prefix=os.path.basename(self.cache_file) + ".",
                    suffix=".tmp", delete=False,
                ) as f:
                    temp_cache = f.name
                    pickle.dump(
                        {
                            "format_version": INDEX_CACHE_FORMAT_VERSION,
                            "cache_key": self.cache_key,
                            "files": set(self.scenario_files),
                            "index_map": self.index_map,
                        },
                        f,
                    )
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temp_cache, self.cache_file)
            except Exception:
                try:
                    if "temp_cache" in locals() and os.path.exists(temp_cache):
                        os.unlink(temp_cache)
                except OSError:
                    pass
                raise
            finally:
                if lock_fd is not None:
                    os.close(lock_fd)
                    try:
                        os.unlink(lock_path)
                    except FileNotFoundError:
                        pass

    def refresh(self):
        """Scans scenario_dir for newly generated XML files and incrementally updates the index map."""
        if not os.path.exists(self.scenario_dir):
            return 0
        current_files = set(self.scenario_files)
        new_files = [
            os.path.join(self.scenario_dir, f) for f in os.listdir(self.scenario_dir)
            if f.endswith('.xml') and os.path.join(self.scenario_dir, f) not in current_files
        ]
        if new_files:
            print(f"🔄 Discovered {len(new_files)} new scenario XML files in {self.scenario_dir}. Incrementally indexing new files...")
            self.scenario_files.extend(new_files)
            self._build_index_map(files_to_process=new_files)
        return len(new_files)

    def _build_index_map(self, files_to_process=None):
        """
        Scans XMLs, finds moving ships, and calculates valid sliding windows.
        """
        target_files = files_to_process if files_to_process is not None else self.scenario_files
        total_files = len(target_files)
        if files_to_process is None:
            print(f"Building initial sliding window index map for {total_files} scenario XML files...")
            self.index_map = []
        
        valid_file_count = 0
        for idx, file_path in enumerate(target_files, 1):
            try:
                scenario, _ = CommonOceanFileReader(file_path).open()
            except Exception as e:
                print(f"Skipping corrupted XML file {os.path.basename(file_path)}: {e}")
                continue
            valid_file_count += 1
            if valid_file_count % 50 == 0 or valid_file_count == total_files:
                print(f"📊 Indexed {valid_file_count}/{total_files} scenario XML files ({len(self.index_map)} active sliding windows built)")
            
            # Find all dynamic ships that have valid predictions and are NOT anchored
            try:
                scenario_dt = float(getattr(scenario, "dt"))
            except (TypeError, ValueError, AttributeError):
                scenario_dt = float("nan")
            if not np.isfinite(scenario_dt) or scenario_dt <= 0.0:
                print(f"Skipping {os.path.basename(file_path)}: invalid scenario dt={scenario_dt!r}")
                continue

            moving_ships = [
                obs for obs in scenario.dynamic_obstacles 
                if hasattr(obs, "prediction") and obs.prediction is not None
                and hasattr(obs.prediction, "trajectory") and obs.prediction.trajectory is not None
                and getattr(getattr(obs, "obstacle_type", None), "name", "") != "ANCHOREDVESSEL"
            ]
            
            for ship in moving_ships:
                # Get the length of this specific ship's trajectory
                # Add 1 because initial_state is the first frame, prediction holds the rest
                ship_states = _ordered_states(ship)
                traj_length = len(ship_states)
                
                # Calculate how many full sliding windows fit in this trajectory
                valid_windows = traj_length - self.window_size + 1
                
                for start_frame in range(valid_windows):
                    t_curr = start_frame + self.obs_frames - 1
                    try:
                        # Validate every temporal interval in the complete
                        # window.  A gap is not allowed to masquerade as one
                        # fixed-rate frame.
                        for left, right in zip(
                            ship_states[start_frame:start_frame + self.window_size - 1],
                            ship_states[start_frame + 1:start_frame + self.window_size],
                        ):
                            _elapsed_seconds(left, right, scenario_dt)
                    except ValueError:
                        continue
                    p0 = ship_states[start_frame].position
                    p_curr = ship_states[t_curr].position
                    disp = np.hypot(p0[0] - p_curr[0], p0[1] - p_curr[1])
                    if disp > 8000.0:  # Skip windows with excessive position jump > 8km
                        continue
                    fname = os.path.basename(file_path).lower()
                    if 'opensea' in fname:
                        category = 'opensea'
                    elif 'congested' in fname:
                        category = 'congested'
                    else:
                        category = 'coastal'

                    self.index_map.append({
                        'file_path': file_path,
                        'ego_id': ship.obstacle_id,
                        'start_frame': start_frame,
                        'start_time': _state_time_step(ship_states[start_frame], start_frame),
                        'category': category,
                    })
                    
        print(f"Dataset ready: {len(self.index_map)} total tensors generated from {valid_file_count} valid scenarios (out of {len(self.scenario_files)} files).")
        self._save_cache()

    def __len__(self):
        return len(self.index_map)

    def _extract_state_features(self, state):
        """Extract the force-free 7D state context used by the model."""
        u, v, r = scenario_body_motion(state)       # sway +port, yaw rate +CCW (contract 6)
        theta = float(getattr(state, "orientation", 0.0))
        vx_world = u * np.cos(theta) - v * np.sin(theta)
        vy_world = u * np.sin(theta) + v * np.cos(theta)
        cog = np.arctan2(vy_world, vx_world)

        beta = (cog - theta + np.pi) % (2.0 * np.pi) - np.pi
        return np.array([
            state.position[0], 
            state.position[1], 
            vx_world, 
            vy_world, 
            theta, 
            r,
            beta
        ], dtype=np.float32)

    def _resample_vertices(self, vertices, n_points=20):
        """Resample polygon vertices to uniform arc-length spacing."""
        return resample_closed_polygon(vertices, n_points=n_points)[0]

    def _transform_to_egocentric(self, features, ego_x, ego_y, ego_theta):
        """Applies translation and rotation to center the scene on the ego vessel."""
        if len(features) >= CONTEXT_FEATURE_DIM:
            x, y, vx, vy, theta, yaw_rate, beta = features[:CONTEXT_FEATURE_DIM]
        else:
            x, y, vx, vy, theta, yaw_rate = features[:6]
            beta = 0.0
        
        # Translate
        dx = x - ego_x
        dy = y - ego_y
        
        # Rotate positions
        cos_t = np.cos(-ego_theta)
        sin_t = np.sin(-ego_theta)
        rel_x = cos_t * dx - sin_t * dy
        rel_y = sin_t * dx + cos_t * dy
        
        # Rotate velocities
        rel_vx = cos_t * vx - sin_t * vy
        rel_vy = sin_t * vx + cos_t * vy
        
        # Relative heading
        rel_theta = (theta - ego_theta + np.pi) % (2 * np.pi) - np.pi
        
        return np.array([rel_x, rel_y, rel_vx, rel_vy, rel_theta, yaw_rate, beta], dtype=np.float32)

    def __getitem__(self, idx):
        return self._get_sample(idx)

    def _get_sample(self, idx, *, build_reward_rasters=None):
        """Build one sample with an optional per-call raster override.

        The override lets the RL disk cache request encoder fields without
        mutating ``self.build_reward_rasters``. This matters when independent
        threads or forked DataLoader workers access the same dataset object.
        """
        if not self.index_map:
            raise IndexError("cannot fetch from an empty AISScenarioDataset")
        if idx < 0:
            idx += len(self.index_map)
        if idx < 0 or idx >= len(self.index_map):
            raise IndexError(idx)

        mapping = self.index_map[idx]
        file_path = os.path.abspath(os.path.expanduser(str(mapping["file_path"])))
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"indexed scenario file does not exist: {file_path}")
        scenario, _ = CommonOceanFileReader(file_path).open()
        static_obs = list(getattr(scenario, "static_obstacles", None) or [])
        if mapping.get("extra_land"):
            # synthetic land inserted by synth_apf_astar.py --insert-land (training-only reference windows):
            # world-frame polygons added to this window's map, rasters and clearance checks
            import types
            from shapely.geometry import Polygon
            for ring in mapping["extra_land"]:
                static_obs.append(types.SimpleNamespace(obstacle_shape=types.SimpleNamespace(
                    shapely_object=Polygon(np.asarray(ring, dtype=np.float64)))))
        try:
            scenario_dt = float(getattr(scenario, "dt"))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"scenario has no valid dt: {file_path}") from exc
        if not np.isfinite(scenario_dt) or scenario_dt <= 0.0:
            raise ValueError(f"scenario dt must be finite and positive: {scenario_dt!r}")

        ego_id = mapping["ego_id"]
        ego_vessel = scenario.obstacle_by_id(ego_id)
        if ego_vessel is None:
            raise ValueError(f"indexed ego obstacle #{ego_id} is absent from {file_path}")
        ego_states = _ordered_states(ego_vessel)
        start_frame = int(mapping.get("start_frame", 0))
        end_frame = start_frame + self.window_size
        if start_frame < 0 or end_frame > len(ego_states):
            raise ValueError("indexed window is no longer available in scenario")
        window_states = ego_states[start_frame:end_frame]
        history_states = window_states[:self.obs_frames]
        target_states = window_states[self.obs_frames:]
        syn_future = mapping.get("syn_future")
        if syn_future is not None:
            # synthetic reference window (synth_apf_astar.py --ref-mode): the real scene with the ego's
            # 15 future states replaced; other vessels' futures are hidden below (the synthetic ego
            # never reacted to them), exactly like the trimmed synthetic XMLs.
            target_states = _synthetic_target_states(target_states, syn_future)
        anchor_state = history_states[-1]
        ego_x, ego_y = map(float, anchor_state.position[:2])
        ego_theta = float(getattr(anchor_state, "orientation", 0.0))

        ego_len = max(1.0, float(getattr(getattr(ego_vessel, "obstacle_shape", None), "length", 150.0)))
        ego_width = max(1.0, float(getattr(getattr(ego_vessel, "obstacle_shape", None), "width", 22.0)))

        def features_for(state):
            raw = self._extract_state_features(state)
            return self._transform_to_egocentric(raw, ego_x, ego_y, ego_theta)

        ego_history = np.stack(
            [features_for(state) for state in history_states], axis=0
        ).astype(np.float32)
        ego_target = np.stack(
            [features_for(state) for state in target_states], axis=0
        ).astype(np.float32)

        agents_history = np.zeros((self.max_agents, self.obs_frames, CONTEXT_FEATURE_DIM), dtype=np.float32)
        agent_history_mask = np.ones((self.max_agents, self.obs_frames), dtype=bool)
        agents_future = np.zeros((self.max_agents, self.pred_frames, CONTEXT_FEATURE_DIM), dtype=np.float32)
        agent_future_mask = np.ones((self.max_agents, self.pred_frames), dtype=bool)
        agent_mask = np.ones((self.max_agents,), dtype=bool)
        history_times = [_state_time_step(state, i) for i, state in enumerate(history_states)]
        target_times = [_state_time_step(state, self.obs_frames + i) for i, state in enumerate(target_states)]

        agent_candidates = []
        for obstacle in getattr(scenario, "dynamic_obstacles", []):
            if obstacle.obstacle_id == ego_id:
                continue
            obstacle_states = _ordered_states(obstacle)
            state_by_time = _state_lookup(obstacle_states)
            current = state_by_time.get(history_times[-1])
            # Preserve original inclusion logic exactly: an agent must be
            # visible in at least one history frame to enter the candidate list.
            # This keeps agents_history identical to what produced epoch-71 weights.
            has_history_state = any(time_step in state_by_time for time_step in history_times)
            if not has_history_state:
                continue
            if current is None:
                distance = float("inf")
            else:
                position = np.asarray(current.position, dtype=np.float64)
                distance = float(np.linalg.norm(position[:2] - np.asarray([ego_x, ego_y])))
            candidate = (distance, int(obstacle.obstacle_id), obstacle, obstacle_states, state_by_time)
            if current is not None:
                agent_candidates.append(candidate)
        agent_candidates.sort(key=lambda item: (item[0], item[1]))

        for agent_idx, (_, _, obstacle, obstacle_states, state_by_time) in enumerate(agent_candidates[:self.max_agents]):
            agent_mask[agent_idx] = False
            for i, time_step in enumerate(history_times):
                state = state_by_time.get(time_step)
                if state is None:
                    continue
                raw = self._extract_state_features(state)
                agents_history[agent_idx, i] = self._transform_to_egocentric(raw, ego_x, ego_y, ego_theta)
                agent_history_mask[agent_idx, i] = False
            for i, time_step in enumerate(target_times):
                state = state_by_time.get(time_step)
                if state is None:
                    continue
                raw = self._extract_state_features(state)
                agents_future[agent_idx, i] = self._transform_to_egocentric(raw, ego_x, ego_y, ego_theta)
                agent_future_mask[agent_idx, i] = False

        if syn_future is not None:
            agents_future[:] = 0.0
            agent_future_mask[:] = True

        map_lines, map_mask, map_point_mask = build_map_polylines(
            static_obs, ego_x, ego_y, ego_theta,
            max_polylines=self.max_polylines, mode=self.map_mode,
            crop_radius_m=self.map_crop_radius_m, tile_m=self.map_tile_m,
        )

        result = {
            "context_feature_dim": torch.tensor(CONTEXT_FEATURE_DIM, dtype=torch.int64),
            "ego_history": torch.tensor(ego_history),
            "agents_history": torch.tensor(agents_history),
            "agent_history_mask": torch.tensor(agent_history_mask),
            # Future agent states for RL reward evaluation (traffic avoidance).
            # Shape: [max_agents, pred_frames, 7].  True in the mask = padded.
            "agents_future": torch.tensor(agents_future),
            "agent_future_mask": torch.tensor(agent_future_mask),
            "map_lines": torch.tensor(map_lines),
            "agent_mask": torch.tensor(agent_mask),
            "map_mask": torch.tensor(map_mask),
            "map_point_mask": torch.tensor(map_point_mask),
            "ego_target": torch.tensor(ego_target),
            "action_target": torch.tensor(ego_target[:, CANONICAL_ACTION_CHANNELS]),
            "local_goal": torch.tensor(ego_target[-1, :2], dtype=torch.float32),
            "dt": torch.tensor(scenario_dt, dtype=torch.float32),
            # 1 = local_goal is an explicit goal override (rollout-pool waypoint row), not the label endpoint
            "goal_override": torch.tensor(mapping.get("goal_xy") is not None),
            "ego_length": torch.tensor(ego_len, dtype=torch.float32),
        }
        if mapping.get("goal_xy") is not None:
            # waypoint row (build_rollout_pool.py): the A* waypoint goal the model was given at this step, world xy
            gx, gy = map(float, mapping["goal_xy"])
            c, s_ = np.cos(-ego_theta), np.sin(-ego_theta)
            dx, dy = gx - ego_x, gy - ego_y
            result["local_goal"] = torch.tensor([c * dx - s_ * dy, s_ * dx + c * dy], dtype=torch.float32)
        if getattr(self, "clearance_raster", None):
            from .buffer_rule import land_clearance_raster
            result["clear_sdf"] = torch.from_numpy(land_clearance_raster(
                static_obs, (ego_x, ego_y), ego_theta,
                cell_size_m=float(self.clearance_raster.get("cell_size_m", 25.0)),
                half_extent_m=float(self.clearance_raster.get("half_extent_m", 3000.0)),
                visible_radius_m=self.clearance_raster.get("visible_radius_m")))
            result["ego_width"] = torch.tensor(ego_width, dtype=torch.float32)
        if getattr(self, "land_input_raster", None):
            from .buffer_rule import land_clearance_raster
            result["land_in_sdf"] = torch.from_numpy(land_clearance_raster(
                static_obs, (ego_x, ego_y), ego_theta,
                cell_size_m=float(self.land_input_raster.get("cell_size_m", 25.0)),
                half_extent_m=float(self.land_input_raster.get("half_extent_m", 3000.0)),
                visible_radius_m=self.land_input_raster.get("visible_radius_m")))
        if self.expert_clear_check:
            path_world = np.asarray([[ego_x, ego_y]] + [list(st.position[:2]) for st in target_states],
                                    dtype=np.float64)
            try:
                clear = expert_path_clear_exact(static_obs, path_world,
                                                ego_len, ego_width, margin_m=self.expert_clear_margin_m)
            except Exception as exc:
                from .geom_guard import note as _geom_note
                _geom_note("preparedataset.expert_path_clear_exact", exc)
                clear = True          # geometry failure: keep the window (counted and printed by geom_guard)
            if clear and self.expert_history_check:
                # 2026-12-20: the recorded HISTORY runs through land (piers / mis-mapped harbours, ~7% of windows):
                # the scene contradicts its own map, so do not imitate it either
                try:
                    hist_world = np.asarray([list(st.position[:2]) for st in history_states], dtype=np.float64)
                    geoms = [g for g in (_obstacle_geometry(o) for o in static_obs) if g is not None and not g.is_empty]
                    clear = not history_crosses_land(hist_world, geoms,
                                                     margin_m=history_margin_m(
                                                         getattr(getattr(ego_vessel, "obstacle_shape", None), "width", 0.0)))
                except Exception as exc:
                    from .geom_guard import note as _geom_note
                    _geom_note("preparedataset.history_crosses_land", exc)     # keep the window, as above
            result["expert_clear"] = torch.tensor(bool(clear))
        include_reward_rasters = (
            self.build_reward_rasters
            if build_reward_rasters is None
            else bool(build_reward_rasters)
        )
        if include_reward_rasters:
            raster = build_navigation_rasters(
                static_obs,
                anchor_xy=(ego_x, ego_y),
                anchor_heading=ego_theta,
                goal_xy_local=ego_target[-1, :2],
                ego_length_m=ego_len,
                ego_width_m=ego_width,
                cell_size_m=self.reward_raster_cell_size_m,
                half_extent_m=self.reward_raster_half_extent_m,
                land_margin_m=self.reward_land_margin_m,
                compute_geodesic=True,
            )
            result.update({
                "reward_land_sdf": torch.from_numpy(raster["land_sdf"]),
                "reward_land_mask": torch.from_numpy(raster["land_mask"]),
                "reward_geodesic": torch.from_numpy(raster["geodesic"]),
                "reward_raster_origin": torch.from_numpy(raster["origin_xy"]),
                "reward_raster_cell_size": torch.tensor(raster["cell_size_m"], dtype=torch.float32),
                "reward_raster_half_extent": torch.tensor(raster["half_extent_m"], dtype=torch.float32),
                "reward_geodesic_valid": torch.tensor(raster["goal_valid"], dtype=torch.bool),
                "reward_hull_buffer_m": torch.tensor(raster["footprint_radius_m"], dtype=torch.float32),
            })
        return result
