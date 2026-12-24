#!/usr/bin/env python3
"""Differentiable, frame-local safety and goal rewards for RL rollouts.

The reward API uses one common local frame:

* ``pred_trajectories[..., :2]`` are physical metre waypoints from the ego
  anchor (the first waypoint is reached from the origin).
* ``pred_trajectories[..., 2]`` is the physical heading in that frame and
  ``[..., 3]`` is the physical yaw rate.  These are the third and fourth
  fixed-anchor policy actions, respectively; heading is never inferred from
  the velocity course when those channels are present.
* ``surrounding_agents`` is ``[x, y, vx, vy, cos_heading, sin_heading]`` in
  the same frame.  ``True`` in either mask means padding/invalid data.
* Entries in ``static_obstacles_list`` must also already be expressed in the
  same local frame.  Polygon geometry is used, rather than an obstacle
  centre.  Tensor map lines follow the dataset's ``[B, P, K, 2]`` polygon
  contract and ``True`` map masks identify padding.

The static clearance term is a conservative centre-point proxy when vessel
dimensions are unavailable.  If dimensions are supplied, the clearance is
reduced by the half-diagonal of the rectangular footprint before applying
the safety margin.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


# Reward revision.  v2: (a) TCPA divides by |relative velocity|^2 instead of
# |relative position|^2, (b) invalid (out-of-raster) samples can no longer turn
# the land term into NaN, (c) optional lower bound on unbounded components.
# Pass ``legacy_cpa=True`` to reproduce v1 traffic rewards exactly.
REWARD_VERSION = 2

_EPS = 1.0e-6
_DEFAULT_LAND_CLEARANCE_M = 100.0
_DEFAULT_SEGMENT_SAMPLE_SPACING_M = 25.0


def estimate_k_heel_from_ais(
    vessel_type: int | None = None,
    draught: float | None = None,
    beam: float | None = None,
) -> float:
    """Return a conservative empirical heel-lever ratio for the proxy term."""
    if vessel_type is not None:
        if 70 <= vessel_type <= 79:
            d = draught if draught and draught > 0 else 5.0
            kg = 1.2 * d if draught else 6.0
            gm_t = 1.4 if draught else 1.8
            return (kg - d / 2.0) / max(0.1, gm_t)
        if 80 <= vessel_type <= 89:
            d = draught if draught and draught > 0 else 6.0
            kg = 0.75 * d if draught else 4.5
            return (kg - d / 2.0) / 3.5
        if 40 <= vessel_type <= 49:
            return 1.83
        if vessel_type == 52:
            return 1.0

    d = draught if draught and draught > 0 else 5.0
    b = beam if beam and beam > 0 else 22.0
    gm_t = 0.08 * b if beam else 1.8
    return (6.0 - d / 2.0) / max(0.1, gm_t)


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")


def _validate_dt(dt: float | torch.Tensor, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(dt):
        dt_batch = dt.to(device=device, dtype=dtype)
        if dt_batch.ndim == 0:
            dt_batch = dt_batch.expand(batch)
        elif dt_batch.ndim == 1 and dt_batch.shape[0] == batch:
            pass
        else:
            raise ValueError(f"dt must be a scalar or shape [B={batch}], got {tuple(dt_batch.shape)}")
    else:
        dt_batch = torch.full((batch,), float(dt), device=device, dtype=dtype)
    _require_finite("dt", dt_batch)
    if (dt_batch <= 0).any():
        raise ValueError("dt must be finite and strictly positive")
    return dt_batch


def _validate_optional_shape(name: str, value: torch.Tensor | None, shape: Sequence[int]) -> None:
    if value is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}")


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _masked_mean(values: torch.Tensor, valid: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
    """Mean only valid entries; an all-padding reduction is exactly zero."""
    valid_f = valid.to(dtype=values.dtype)
    numerator = (values * valid_f).sum(dim=dim)
    count = valid_f.sum(dim=dim)
    return torch.where(count > 0, numerator / count.clamp_min(1.0), torch.zeros_like(numerator))


def _as_batch_scalar(
    name: str,
    value: float | torch.Tensor,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize one scalar or one value per scenario to shape ``[B]``."""
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.expand(batch)
    elif tensor.ndim == 1 and tensor.shape[0] == batch:
        pass
    else:
        raise ValueError(f"{name} must be a scalar or shape [B={batch}], got {tuple(tensor.shape)}")
    _require_finite(name, tensor)
    return tensor


def _validate_raster_field(
    name: str,
    field: torch.Tensor | None,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if field is None:
        return None
    field = torch.as_tensor(field, device=device, dtype=dtype)
    if field.ndim != 3 or field.shape[0] != batch or min(field.shape[-2:]) < 2:
        raise ValueError(f"{name} must have shape [B, H, W] with H,W >= 2")
    return field


def _sample_raster_bilinear(
    field: torch.Tensor,
    points_xy: torch.Tensor,
    origin_xy: torch.Tensor,
    cell_size_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly query a local raster without clamping out-of-field points.

    Array row increases with local y and column increases with local x. Returned
    validity also excludes interpolation involving NaN/Inf cells, which is used
    by the geodesic field to mark unreachable water and land.
    """
    batch, height, width = field.shape
    if points_xy.ndim < 3 or points_xy.shape[0] != batch or points_xy.shape[-1] != 2:
        raise ValueError("points_xy must have shape [B, ..., 2]")
    if tuple(origin_xy.shape) != (batch, 2):
        raise ValueError(f"raster_origin_xy must have shape {(batch, 2)}")
    if tuple(cell_size_m.shape) != (batch,):
        raise ValueError(f"raster_cell_size_m must have shape {(batch,)}")
    if (cell_size_m <= 0.0).any():
        raise ValueError("raster_cell_size_m must be strictly positive")

    query_shape = points_xy.shape[1:-1]
    flat_points = points_xy.reshape(batch, -1, 2)
    coordinates = (flat_points - origin_xy[:, None]) / cell_size_m[:, None, None]
    x_index = coordinates[..., 0]
    y_index = coordinates[..., 1]
    in_bounds = (
        torch.isfinite(coordinates).all(dim=-1)
        & (x_index >= 0.0)
        & (x_index <= float(width - 1))
        & (y_index >= 0.0)
        & (y_index <= float(height - 1))
    )

    # align_corners=True maps integer raster indices exactly to pixel centres.
    grid_x = 2.0 * x_index / float(width - 1) - 1.0
    grid_y = 2.0 * y_index / float(height - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(2)
    finite_field = torch.isfinite(field)
    safe_field = torch.where(finite_field, field, torch.zeros_like(field))
    sampled = F.grid_sample(
        safe_field[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0]
    # A bilinear value is valid only if all cells carrying non-zero weight are
    # finite. Nearest sampling would incorrectly bridge unreachable regions.
    sampled_finite_weight = F.grid_sample(
        finite_field.to(dtype=field.dtype)[:, None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0, :, 0]
    valid = in_bounds & (sampled_finite_weight >= 1.0 - 1.0e-5)
    sampled = torch.where(valid, sampled, torch.full_like(sampled, float("nan")))
    return sampled.reshape(batch, *query_shape), valid.reshape(batch, *query_shape)


def _sample_trajectory_segments(
    waypoints_xy: torch.Tensor,
    spacing_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample anchor-to-waypoint segments at no more than ``spacing_m``.

    The fixed-size representation is padded to the largest segment sample count
    in the batch. The returned segment indices allow diagnostics to distinguish
    anchor/segment crossings from waypoint-only clearance.
    """
    spacing = float(spacing_m)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("segment_sample_spacing_m must be finite and positive")
    batch, time = waypoints_xy.shape[:2]
    anchor = torch.zeros((batch, 1, 2), device=waypoints_xy.device, dtype=waypoints_xy.dtype)
    starts = torch.cat((anchor, waypoints_xy[:, :-1]), dim=1)
    deltas = waypoints_xy - starts
    lengths = torch.linalg.vector_norm(deltas, dim=-1)
    intervals = torch.ceil(lengths / spacing).to(torch.long).clamp_min(1)
    max_intervals = int(intervals.max().item())
    sample_numbers = torch.arange(
        1, max_intervals + 1, device=waypoints_xy.device, dtype=torch.long
    ).reshape(1, 1, -1)
    valid = sample_numbers <= intervals.unsqueeze(-1)
    fractions = sample_numbers.to(dtype=waypoints_xy.dtype) / intervals.unsqueeze(-1).to(
        dtype=waypoints_xy.dtype
    )
    fractions = fractions.clamp_max(1.0)
    samples = starts.unsqueeze(2) + fractions.unsqueeze(-1) * deltas.unsqueeze(2)
    segment_index = torch.arange(time, device=waypoints_xy.device).reshape(1, time, 1)
    segment_index = segment_index.expand(batch, time, max_intervals)
    return samples, valid, segment_index


def _vertices_from_object(value: Any) -> Optional[np.ndarray]:
    """Best-effort extraction of polygon vertices from CommonOcean shapes."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        arr = value
    elif torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    else:
        arr = None

    if arr is not None:
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] >= 2:
            return arr[:, :2]

    for attr in ("vertices", "get_vertices"):
        candidate = getattr(value, attr, None)
        if candidate is not None:
            try:
                candidate = candidate() if callable(candidate) else candidate
                vertices = _vertices_from_object(candidate)
                if vertices is not None:
                    return vertices
            except Exception:
                pass
    return None


def _geometry_candidates(obstacle: Any) -> Iterable[Any]:
    """Yield a CommonOcean obstacle's polygon-like objects."""
    if obstacle is None:
        return
    # Shapely geometries expose geom_type and distance/contains methods.
    if hasattr(obstacle, "geom_type") and hasattr(obstacle, "distance"):
        yield obstacle
        return
    for candidate in (
        obstacle,
        getattr(obstacle, "polygon", None),
        getattr(obstacle, "geometry", None),
        getattr(obstacle, "shapely_object", None),
        getattr(obstacle, "_polygon", None),
        getattr(obstacle, "obstacle_shape", None),
    ):
        if candidate is None:
            continue
        if hasattr(candidate, "geom_type") and hasattr(candidate, "distance"):
            yield candidate
        else:
            vertices = _vertices_from_object(candidate)
            if vertices is not None:
                yield vertices


def _iter_polygons(entry: Any) -> List[Any]:
    """Normalize one scenario's static obstacle collection."""
    if entry is None:
        return []
    if isinstance(entry, np.ndarray) or torch.is_tensor(entry):
        vertices = _vertices_from_object(entry)
        return [] if vertices is None else [vertices]
    if isinstance(entry, (list, tuple)):
        # A single Nx2 vertex list is one polygon, not a list of obstacles.
        arr = np.asarray(entry, dtype=object)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            vertices = _vertices_from_object(np.asarray(entry, dtype=float))
            return [] if vertices is None else [vertices]
        result: List[Any] = []
        for item in entry:
            result.extend(_iter_polygons(item))
        return result
    return list(_geometry_candidates(entry))


def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= _EPS:
        return float(np.linalg.norm(point - a))
    projection = np.clip(float(np.dot(point - a, ab) / denom), 0.0, 1.0)
    return float(np.linalg.norm(point - (a + projection * ab)))


def _point_inside(vertices: np.ndarray, point: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    inside = False
    for i in range(len(vertices)):
        x1, y1 = vertices[i - 1]
        x2, y2 = vertices[i]
        intersects = ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + _EPS) + x1)
        if intersects:
            inside = not inside
    return inside


def _signed_geometry_distance(point: np.ndarray, geometry: Any) -> float:
    """Signed distance: negative inside, positive outside."""
    if hasattr(geometry, "distance") and hasattr(geometry, "contains"):
        try:
            from shapely.geometry import Point

            p = Point(float(point[0]), float(point[1]))
            distance = float(geometry.boundary.distance(p))
            inside = bool(geometry.contains(p) or geometry.touches(p))
            return -distance if inside else distance
        except Exception:
            pass

    vertices = _vertices_from_object(geometry)
    if vertices is None or len(vertices) < 2:
        return float("inf")
    distance = min(
        _point_segment_distance(point, vertices[i], vertices[(i + 1) % len(vertices)])
        for i in range(len(vertices))
    )
    if len(vertices) >= 3 and _point_inside(vertices, point):
        return -distance
    return distance


def _static_list_clearance(points: torch.Tensor, static_obstacles_list: list | None) -> torch.Tensor:
    batch, time = points.shape[:2]
    result = np.full((batch, time), np.inf, dtype=np.float32)
    if not static_obstacles_list:
        return torch.as_tensor(result, device=points.device, dtype=points.dtype)

    # A single list of obstacles is a valid broadcast for all candidates in a
    # batch; otherwise require one local-frame collection per batch item.
    if batch == 1 and len(static_obstacles_list) != 1:
        entries = [static_obstacles_list]
    elif len(static_obstacles_list) == batch:
        # ``[polygon_vertices]`` for B=1 is ambiguous; the branch above keeps
        # that common single-scenario form as one obstacle collection.
        entries = list(static_obstacles_list)
    else:
        raise ValueError("static_obstacles_list must contain one local-frame collection per batch item")

    points_np = points.detach().cpu().numpy()
    for b, entry in enumerate(entries):
        geometries = _iter_polygons(entry)
        if not geometries:
            continue
        for t in range(time):
            distances = [_signed_geometry_distance(points_np[b, t], geometry) for geometry in geometries]
            result[b, t] = min(distances) if distances else np.inf
    return torch.as_tensor(result, device=points.device, dtype=points.dtype)


def _fallback_polygon_clearance(
    points: torch.Tensor,
    map_lines: torch.Tensor,
    map_mask: torch.Tensor,
    map_point_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU fallback for the shared utils polygon-clearance contract."""
    batch, time = points.shape[:2]
    output = np.full((batch, time), np.inf, dtype=np.float32)
    lines_np = map_lines.detach().cpu().numpy()
    map_mask_np = map_mask.detach().cpu().numpy().astype(bool)
    point_mask_np = None if map_point_mask is None else map_point_mask.detach().cpu().numpy().astype(bool)
    points_np = points.detach().cpu().numpy()
    for b in range(batch):
        for poly_idx in range(lines_np.shape[1]):
            if map_mask_np[b, poly_idx]:
                continue
            valid = np.ones(lines_np.shape[2], dtype=bool)
            if point_mask_np is not None:
                valid &= ~point_mask_np[b, poly_idx]
            vertices = lines_np[b, poly_idx, valid]
            if len(vertices) < 2:
                continue
            for t in range(time):
                value = _signed_geometry_distance(points_np[b, t], vertices)
                output[b, t] = min(output[b, t], value)
    return torch.as_tensor(output, device=points.device, dtype=points.dtype)


def _map_clearance(
    points: torch.Tensor,
    map_lines: torch.Tensor | None,
    map_mask: torch.Tensor | None,
    map_point_mask: torch.Tensor | None,
) -> torch.Tensor:
    if map_lines is None:
        return torch.full(points.shape[:2], float("inf"), device=points.device, dtype=points.dtype)
    # The shared utility is imported lazily to avoid model <-> utils import cycles.
    try:
        from .utils import polygon_clearance  # type: ignore
    except (ImportError, AttributeError):
        polygon_clearance = _fallback_polygon_clearance
    try:
        clearance = polygon_clearance(points, map_lines, map_mask, map_point_mask)
    except (AttributeError, TypeError, NotImplementedError):
        clearance = _fallback_polygon_clearance(points, map_lines, map_mask, map_point_mask)
    if tuple(clearance.shape) != tuple(points.shape[:2]):
        raise ValueError(
            f"polygon_clearance must return [B, T]={tuple(points.shape[:2])}, got {tuple(clearance.shape)}"
        )
    return clearance.to(device=points.device, dtype=points.dtype)


def _extract_agent_masks(
    surrounding_agents: torch.Tensor,
    agent_mask: torch.Tensor | None,
    agent_time_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, agents, time = surrounding_agents.shape[:3]
    if agent_mask is None:
        agent_mask = torch.zeros((batch, agents), dtype=torch.bool, device=surrounding_agents.device)
    else:
        if tuple(agent_mask.shape) != (batch, agents):
            raise ValueError(f"agent_mask must have shape {(batch, agents)}, got {tuple(agent_mask.shape)}")
        agent_mask = agent_mask.to(device=surrounding_agents.device, dtype=torch.bool)
    if agent_time_mask is None:
        agent_time_mask = torch.zeros((batch, agents, time), dtype=torch.bool, device=surrounding_agents.device)
    else:
        if tuple(agent_time_mask.shape) != (batch, agents, time):
            raise ValueError(
                f"agent_time_mask must have shape {(batch, agents, time)}, got {tuple(agent_time_mask.shape)}"
            )
        agent_time_mask = agent_time_mask.to(device=surrounding_agents.device, dtype=torch.bool)
    valid = ~(agent_mask.unsqueeze(-1) | agent_time_mask)
    valid &= torch.isfinite(surrounding_agents).all(dim=-1)
    return agent_mask, agent_time_mask, valid


def compute_maritime_rewards(
    pred_trajectories: torch.Tensor,
    local_goals: torch.Tensor,
    static_obstacles_list: list | None = None,
    surrounding_agents: torch.Tensor | None = None,
    dt: float | torch.Tensor = 1.0,
    w_dist: float = 4.0,
    w_upright: float = 3.0,
    w_goal: float = 0.5,
    w_kinematics: float = 2.0,
    w_comfort: float = 1.5,
    w_colregs: float = 3.5,
    vessel_type: int | None = None,
    k_heel: float | None = None,
    gm_t: float | None = None,
    kg: float | None = None,
    draft: float | None = None,
    beam: float | None = None,
    return_components: bool = False,
    *,
    agent_mask: torch.Tensor | None = None,
    agent_time_mask: torch.Tensor | None = None,
    static_map_lines: torch.Tensor | None = None,
    static_map_mask: torch.Tensor | None = None,
    static_map_point_mask: torch.Tensor | None = None,
    initial_velocity: torch.Tensor | None = None,
    initial_heading: torch.Tensor | None = None,
    initial_yaw_rate: torch.Tensor | None = None,
    ego_length: float | None = None,
    ego_width: float | None = None,
    land_sdf: torch.Tensor | None = None,
    geodesic_cost: torch.Tensor | None = None,
    raster_origin_xy: torch.Tensor | Sequence[float] | None = None,
    raster_cell_size_m: float | torch.Tensor | None = None,
    geodesic_valid: torch.Tensor | None = None,
    segment_sample_spacing_m: float = _DEFAULT_SEGMENT_SAMPLE_SPACING_M,
    land_clearance_m: float = _DEFAULT_LAND_CLEARANCE_M,
    crossing_penalty: float = 5.0,
    penetration_weight: float = 1.0,
    w_geodesic: float = 1.0,
    legacy_cpa: bool = False,
    component_floor: float | None = None,
    rule_margin_m: torch.Tensor | None = None,
    rule_deficit: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute one scalar reward per candidate trajectory.

    ``dt`` remains in its historical positional slot. New inputs are
    keyword-only so older callers keep their meaning. When ``land_sdf`` is
    provided it takes precedence over compressed map geometry and is queried at
    every waypoint plus samples no more than 25 m apart along every segment.
    ``geodesic_cost`` adds free-space progress shaping on the same grid.

    ``legacy_cpa=True`` restores the v1 (dimensionally wrong) TCPA.
    ``component_floor`` (e.g. -5.0) lower-bounds ``r_kinematics`` and
    ``r_upright``, which are otherwise unbounded below; one wild sample then
    cannot dominate a group's z-scored advantages.

    ``rule_margin_m`` / ``rule_deficit`` ([B], from guidance.rule_terms; 2026-12-15): the v5 land rule (tier buffer
    4L / 2L / confined L from the start clearance, goal corridor) on the eval clearance raster.  Where the margin is
    finite (rule applicable), a negative margin counts like a crossing (``rule_violation``) and the flat
    ``land_clearance_m`` shaping is replaced by the rule deficit (mean over the path of the buffer shortfall / B).
    Rows with a non-finite margin (start inside even the confined buffer) keep the legacy terms.  Physical crossing,
    out-of-raster and penetration depth are unchanged.
    """
    if not torch.is_tensor(pred_trajectories) or pred_trajectories.ndim != 3:
        raise ValueError("pred_trajectories must have shape [B, T, D]")
    batch, time, channels = pred_trajectories.shape
    if time == 0:
        raise ValueError("pred_trajectories must contain at least one timestep")
    if channels < 2:
        raise ValueError("pred_trajectories must contain at least x and y")
    _require_finite("pred_trajectories", pred_trajectories)

    device = pred_trajectories.device
    dtype = pred_trajectories.dtype if pred_trajectories.is_floating_point() else torch.float32
    pred_trajectories = pred_trajectories.to(dtype=dtype)
    if not torch.is_tensor(local_goals) or tuple(local_goals.shape) != (batch, 2):
        raise ValueError(f"local_goals must have shape {(batch, 2)}")
    local_goals = local_goals.to(device=device, dtype=dtype)
    _require_finite("local_goals", local_goals)
    dt_batch = _validate_dt(dt, batch, device, dtype)

    land_clearance_m = float(land_clearance_m)
    crossing_penalty = float(crossing_penalty)
    penetration_weight = float(penetration_weight)
    w_geodesic = float(w_geodesic)
    if component_floor is not None:
        component_floor = float(component_floor)
        if not math.isfinite(component_floor):
            raise ValueError("component_floor must be finite or None")
    for name, value in (
        ("land_clearance_m", land_clearance_m),
        ("crossing_penalty", crossing_penalty),
        ("penetration_weight", penetration_weight),
        ("w_geodesic", w_geodesic),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    land_sdf = _validate_raster_field("land_sdf", land_sdf, batch, device, dtype)
    geodesic_cost = _validate_raster_field(
        "geodesic_cost", geodesic_cost, batch, device, dtype
    )
    if land_sdf is not None and geodesic_cost is not None and land_sdf.shape != geodesic_cost.shape:
        raise ValueError("land_sdf and geodesic_cost must have the same shape")
    if land_sdf is not None or geodesic_cost is not None:
        if raster_origin_xy is None or raster_cell_size_m is None:
            raise ValueError(
                "raster_origin_xy and raster_cell_size_m are required with raster fields"
            )
        raster_origin_xy = torch.as_tensor(raster_origin_xy, device=device, dtype=dtype)
        if raster_origin_xy.ndim == 1 and tuple(raster_origin_xy.shape) == (2,):
            raster_origin_xy = raster_origin_xy.unsqueeze(0).expand(batch, -1)
        elif tuple(raster_origin_xy.shape) != (batch, 2):
            raise ValueError(f"raster_origin_xy must have shape {(batch, 2)} or [2]")
        _require_finite("raster_origin_xy", raster_origin_xy)
        raster_cell_size_m = _as_batch_scalar(
            "raster_cell_size_m", raster_cell_size_m, batch, device, dtype
        )
        if (raster_cell_size_m <= 0.0).any():
            raise ValueError("raster_cell_size_m must be strictly positive")
    if geodesic_valid is None:
        geodesic_valid = torch.ones(batch, device=device, dtype=torch.bool)
    else:
        geodesic_valid = torch.as_tensor(geodesic_valid, device=device, dtype=torch.bool)
        if tuple(geodesic_valid.shape) != (batch,):
            raise ValueError(f"geodesic_valid must have shape {(batch,)}")

    _validate_optional_shape("initial_velocity", initial_velocity, (batch, 2))
    _validate_optional_shape("initial_heading", initial_heading, (batch,))
    _validate_optional_shape("initial_yaw_rate", initial_yaw_rate, (batch,))
    if initial_velocity is not None:
        initial_velocity = initial_velocity.to(device=device, dtype=dtype)
        _require_finite("initial_velocity", initial_velocity)
    if initial_heading is not None:
        initial_heading = initial_heading.to(device=device, dtype=dtype)
        _require_finite("initial_heading", initial_heading)
    if initial_yaw_rate is not None:
        initial_yaw_rate = initial_yaw_rate.to(device=device, dtype=dtype)
        _require_finite("initial_yaw_rate", initial_yaw_rate)

    pts_xy = pred_trajectories[..., :2]
    dt_time = dt_batch[:, None, None]

    # The first waypoint is integrated from the fixed anchor at t=0.
    first_velocity = pts_xy[:, :1] / dt_time
    if time > 1:
        subsequent_velocity = (pts_xy[:, 1:] - pts_xy[:, :-1]) / dt_time
        vel_xy = torch.cat((first_velocity, subsequent_velocity), dim=1)
    else:
        vel_xy = first_velocity
    speeds = torch.linalg.vector_norm(vel_xy, dim=-1)

    if channels >= 4:
        heading = _wrap_angle(pred_trajectories[..., 2])
        yaw_rate = pred_trajectories[..., 3]
        # Action channel 2 is already the relative heading in the fixed
        # anchor frame.  Do not add the vessel's global heading: positions,
        # agent features, and map polygons are all expressed in this frame.
    else:
        # Kept as a compatibility path for old waypoint-only callers.  RL
        # rollouts always provide the explicit physical heading channel.
        heading = torch.atan2(vel_xy[..., 1], vel_xy[..., 0])
        if time > 1:
            yaw_rate = _wrap_angle(heading[:, 1:] - heading[:, :-1]) / dt_batch[:, None]
            yaw_rate = torch.cat((yaw_rate[:, :1], yaw_rate), dim=1)
        else:
            yaw_rate = torch.zeros_like(heading)
    _require_finite("predicted heading/yaw rate", torch.stack((heading, yaw_rate), dim=-1))

    if initial_velocity is None:
        initial_velocity = vel_xy[:, 0].detach()
    if initial_heading is None:
        initial_heading = heading[:, 0].detach()
    if initial_yaw_rate is None:
        initial_yaw_rate = yaw_rate[:, 0].detach()

    # Acceleration includes the transition from the actual observed state to
    # the first predicted state, rather than silently duplicating frame 1.
    accel_long = (speeds[:, :1] - torch.linalg.vector_norm(initial_velocity, dim=-1, keepdim=True)) / dt_batch[:, None]
    if time > 1:
        accel_long = torch.cat((accel_long, (speeds[:, 1:] - speeds[:, :-1]) / dt_batch[:, None]), dim=1)
    # The explicit yaw-rate action is rewarded directly, while the first
    # heading transition is still compared with the observed anchor heading.
    # This keeps the initial state in the first-step heading acceleration term.
    first_heading_rate = _wrap_angle(heading[:, 0] - initial_heading) / dt_batch
    angular_accel = (first_heading_rate[:, None] - initial_yaw_rate[:, None]) / dt_batch[:, None]
    if time > 1:
        angular_accel = torch.cat((angular_accel, (yaw_rate[:, 1:] - yaw_rate[:, :-1]) / dt_batch[:, None]), dim=1)
    jerk = torch.zeros_like(accel_long)
    if time > 1:
        jerk[:, 1:] = (accel_long[:, 1:] - accel_long[:, :-1]) / dt_batch[:, None]
    accel_lat = speeds * torch.abs(yaw_rate)

    # ------------------------------------------------------------------ land
    segment_clearance_min = torch.full((batch,), float("inf"), device=device, dtype=dtype)
    penetration_depth_max = torch.zeros(batch, device=device, dtype=dtype)
    crossing_flag = torch.zeros(batch, device=device, dtype=torch.bool)
    out_of_raster_flag = torch.zeros(batch, device=device, dtype=torch.bool)
    first_crossing_segment = torch.full((batch,), -1, device=device, dtype=torch.long)
    raster_valid_fraction = torch.zeros(batch, device=device, dtype=dtype)
    rule_violation = torch.zeros(batch, device=device, dtype=torch.bool)
    if land_sdf is not None:
        clearance, waypoint_valid = _sample_raster_bilinear(
            land_sdf, pts_xy, raster_origin_xy, raster_cell_size_m
        )
        segment_points, segment_padding_valid, segment_indices = _sample_trajectory_segments(
            pts_xy, segment_sample_spacing_m
        )
        segment_clearance, segment_field_valid = _sample_raster_bilinear(
            land_sdf, segment_points, raster_origin_xy, raster_cell_size_m
        )
        segment_valid = segment_padding_valid & segment_field_valid
        segment_safe = torch.where(
            segment_valid, segment_clearance, torch.full_like(segment_clearance, float("inf"))
        )
        segment_clearance_min = segment_safe.flatten(1).min(dim=1).values
        valid_clearance = waypoint_valid
        combined_valid_count = waypoint_valid.sum(dim=1) + segment_valid.sum(dim=(1, 2))
        combined_count = waypoint_valid.shape[1] + segment_padding_valid.sum(dim=(1, 2))
        raster_valid_fraction = combined_valid_count.to(dtype) / combined_count.clamp_min(1).to(dtype)
        out_of_raster_flag = raster_valid_fraction < 1.0

        penetrating = segment_valid & (segment_clearance <= 0.0)
        crossing_flag = penetrating.any(dim=(1, 2))
        penetration_depth_max = torch.where(
            segment_valid,
            F.relu(-segment_clearance),
            torch.zeros_like(segment_clearance),
        ).flatten(1).max(dim=1).values
        crossing_by_segment = penetrating.any(dim=2)
        first_indices = torch.where(
            crossing_by_segment,
            segment_indices[:, :, 0],
            torch.full_like(segment_indices[:, :, 0], time),
        ).min(dim=1).values
        first_crossing_segment = torch.where(
            crossing_flag, first_indices, torch.full_like(first_indices, -1)
        )

        # Out-of-raster queries are NaN by design.  ``NaN * 0`` is still NaN, so
        # replace them with a neutral value *before* masked reductions; the
        # out-of-raster penalty below then applies instead of a NaN reward.
        clearance_finite = torch.where(
            waypoint_valid, clearance, torch.full_like(clearance, land_clearance_m)
        )
        segment_finite = torch.where(
            segment_valid, segment_clearance, torch.full_like(segment_clearance, land_clearance_m)
        )
        clearance_deficit = F.relu(land_clearance_m - clearance_finite) / max(land_clearance_m, _EPS)
        segment_deficit = F.relu(land_clearance_m - segment_finite) / max(
            land_clearance_m, _EPS
        )
        waypoint_penalty = _masked_mean(clearance_deficit, waypoint_valid, dim=1)
        segment_penalty = _masked_mean(segment_deficit, segment_valid, dim=(1, 2))
        shaping = 0.5 * waypoint_penalty + 0.5 * segment_penalty
        unsafe_land = crossing_flag
        if rule_margin_m is not None:
            if rule_deficit is None or tuple(rule_margin_m.shape) != (batch,) or tuple(rule_deficit.shape) != (batch,):
                raise ValueError(f"rule_margin_m and rule_deficit must both have shape {(batch,)}")
            rule_margin_m = rule_margin_m.to(device=device, dtype=dtype)
            rule_deficit = rule_deficit.to(device=device, dtype=dtype)
            applicable = torch.isfinite(rule_margin_m)
            rule_violation = applicable & (rule_margin_m < 0.0)
            shaping = torch.where(applicable, torch.nan_to_num(rule_deficit, nan=0.0), shaping)
            unsafe_land = crossing_flag | rule_violation
        r_land = -(
            shaping
            + crossing_penalty * unsafe_land.to(dtype)
            + crossing_penalty * out_of_raster_flag.to(dtype)
            + penetration_weight * penetration_depth_max / max(land_clearance_m, _EPS)
        )
    else:
        if static_map_lines is not None:
            if static_map_lines.ndim != 4 or static_map_lines.shape[0] != batch or static_map_lines.shape[-1] != 2:
                raise ValueError("static_map_lines must have shape [B, P, K, 2]")
            static_map_lines = static_map_lines.to(device=device, dtype=dtype)
            _require_finite("static_map_lines", static_map_lines)
            if static_map_mask is None:
                static_map_mask = torch.zeros(
                    (batch, static_map_lines.shape[1]), dtype=torch.bool, device=device
                )
            elif tuple(static_map_mask.shape) != (batch, static_map_lines.shape[1]):
                raise ValueError(
                    f"static_map_mask must have shape {(batch, static_map_lines.shape[1])}"
                )
            else:
                static_map_mask = static_map_mask.to(device=device, dtype=torch.bool)
            if static_map_point_mask is not None:
                if tuple(static_map_point_mask.shape) != static_map_lines.shape[:-1]:
                    raise ValueError(
                        f"static_map_point_mask must have shape {tuple(static_map_lines.shape[:-1])}"
                    )
                static_map_point_mask = static_map_point_mask.to(device=device, dtype=torch.bool)
        map_clearance = _map_clearance(pts_xy, static_map_lines, static_map_mask, static_map_point_mask)
        list_clearance = _static_list_clearance(pts_xy, static_obstacles_list)
        clearance = torch.minimum(map_clearance, list_clearance)
        if ego_length is not None or ego_width is not None:
            length = float(ego_length if ego_length is not None else 0.0)
            width = float(ego_width if ego_width is not None else 0.0)
            if length < 0 or width < 0:
                raise ValueError("ego_length and ego_width must be non-negative")
            clearance = clearance - math.hypot(length / 2.0, width / 2.0)
        valid_clearance = torch.isfinite(clearance)
        # Compatibility path for callers that have not yet supplied a raster.
        r_land = -_masked_mean(
            F.relu(land_clearance_m - clearance) / max(land_clearance_m, _EPS),
            valid_clearance,
            dim=1,
        )

    # --------------------------------------------------------------- traffic
    r_traffic = torch.zeros(batch, device=device, dtype=dtype)
    r_cpa = torch.zeros_like(r_traffic)
    overtaking_fraction = torch.zeros_like(r_traffic)
    if surrounding_agents is not None:
        if surrounding_agents.ndim != 4 or surrounding_agents.shape[0] != batch or surrounding_agents.shape[2] != time:
            raise ValueError("surrounding_agents must have shape [B, N, T, D] with matching B and T")
        if surrounding_agents.shape[-1] < 4:
            raise ValueError("surrounding_agents must contain x, y, vx, vy")
        if surrounding_agents.shape[1] == 0:
            surrounding_agents = None
    if surrounding_agents is not None:
        surrounding_agents = surrounding_agents.to(device=device, dtype=dtype)
        agent_mask, agent_time_mask, valid_agents = _extract_agent_masks(
            surrounding_agents, agent_mask, agent_time_mask
        )
        # Padded agent features are ignored by every reduction.  Sanitizing
        # them before arithmetic also keeps NaN padding from propagating via
        # the otherwise-safe ``value * 0`` masking pattern.
        surrounding_agents = torch.where(
            torch.isfinite(surrounding_agents), surrounding_agents, torch.zeros_like(surrounding_agents)
        )
        ag_xy = surrounding_agents[..., :2]
        rel_pos = ag_xy - pts_xy[:, None]
        ag_vel = surrounding_agents[..., 2:4]
        rel_vel = ag_vel - vel_xy[:, None]
        dist = torch.linalg.vector_norm(rel_pos, dim=-1)

        ego_cos = torch.cos(heading)[:, None]
        ego_sin = torch.sin(heading)[:, None]
        x_rel = rel_pos[..., 0] * ego_cos + rel_pos[..., 1] * ego_sin
        y_rel = -rel_pos[..., 0] * ego_sin + rel_pos[..., 1] * ego_cos
        r_fore = torch.where(x_rel >= 0, 300.0, 100.0)
        r_side = torch.where(y_rel < 0, 150.0, 100.0)
        domain_metric = torch.sqrt((x_rel / r_fore) ** 2 + (y_rel / r_side) ** 2 + _EPS)
        domain_violation = F.relu(1.0 - domain_metric)
        domain_penalty = -5.0 * _masked_mean(domain_violation, valid_agents, dim=(1, 2))

        valid_distance = valid_agents & torch.isfinite(dist)
        collision = torch.where(valid_distance, dist, torch.full_like(dist, float("inf")))
        collision_penalty = torch.where(
            torch.isfinite(collision.min(dim=1).values.min(dim=1).values),
            (collision.min(dim=1).values.min(dim=1).values < 30.0).to(dtype) * -10.0,
            torch.zeros(batch, device=device, dtype=dtype),
        )

        # Time-to-CPA and distance-at-CPA for every valid target/time pair.
        dist_sq = (rel_pos * rel_pos).sum(dim=-1).clamp_min(1.0e-4)
        closing_rate = -(rel_pos * rel_vel).sum(dim=-1) / dist.clamp_min(1.0e-3)
        if legacy_cpa:
            tcpa = -((rel_pos * rel_vel).sum(dim=-1)) / dist_sq
        else:
            # t_cpa = -(r . v) / |v|^2  (seconds); static relative motion gives
            # a huge value that the horizon test below excludes.
            vel_sq = (rel_vel * rel_vel).sum(dim=-1).clamp_min(1.0e-6)
            tcpa = -((rel_pos * rel_vel).sum(dim=-1)) / vel_sq
        tcpa = tcpa.clamp_min(0.0)
        dcpa = torch.linalg.vector_norm(rel_pos + rel_vel * tcpa[..., None], dim=-1)
        horizon = dt_batch[:, None, None] * max(time - 1, 1)
        cpa_valid = valid_agents & (closing_rate > 0.0) & (tcpa <= horizon)
        cpa_strength = F.relu(1.0 - dcpa / 100.0) * torch.exp(-tcpa / horizon.clamp_min(_EPS))
        r_cpa = -3.0 * _masked_mean(cpa_strength, cpa_valid, dim=(1, 2))
        r_traffic = domain_penalty + collision_penalty + r_cpa

        # ---------------------------------------------------------- COLREGS
        t_mid = min(time // 2, time - 1)
        valid_mid = valid_agents[:, :, t_mid]
        ego_p = pts_xy[:, t_mid]
        ego_v = vel_xy[:, t_mid]
        ego_h = heading[:, t_mid]
        ego_rot = yaw_rate[:, t_mid]
        # Keep one penalty value per agent so masked agent-wise penalties can
        # be reduced against the same ``colregs_count`` denominator below.
        colregs_sum = torch.zeros_like(valid_mid, dtype=dtype)
        colregs_count = valid_mid.to(dtype).sum(dim=1)
        overtaking_count = torch.zeros_like(r_traffic)

        if surrounding_agents.shape[-1] >= 6:
            target_heading = torch.atan2(
                surrounding_agents[:, :, t_mid, 5], surrounding_agents[:, :, t_mid, 4]
            )
        else:
            target_heading = torch.atan2(
                surrounding_agents[:, :, t_mid, 3], surrounding_agents[:, :, t_mid, 2]
            )
        target_p = surrounding_agents[:, :, t_mid, :2]
        target_v = surrounding_agents[:, :, t_mid, 2:4]
        relative = target_p - ego_p[:, None]
        distance_mid = torch.linalg.vector_norm(relative, dim=-1)
        target_bearing = torch.atan2(relative[..., 1], relative[..., 0])
        ego_bearing = _wrap_angle(target_bearing - ego_h[:, None])
        relative_heading = _wrap_angle(target_heading - ego_h[:, None])
        closing_mid = -((relative * (target_v - ego_v[:, None])).sum(dim=-1)) > 0.0
        risk_mid = valid_mid & (distance_mid < 400.0) & closing_mid
        bearing_deg = ego_bearing * (180.0 / math.pi)
        heading_deg = relative_heading * (180.0 / math.pi)

        head_on = risk_mid & (torch.abs(heading_deg) >= 160.0) & (torch.abs(bearing_deg) <= 15.0)
        # CCW local yaw is positive to port/left; positive yaw violates the
        # starboard alteration expected in a head-on encounter.
        colregs_sum += head_on.to(dtype) * (ego_rot[:, None] > 0.01).to(dtype) * -5.0

        crossing_giveway = risk_mid & (bearing_deg >= -112.5) & (bearing_deg <= -5.0) & (torch.abs(heading_deg) >= 45.0)
        colregs_sum += crossing_giveway.to(dtype) * (ego_rot[:, None] > 0.01).to(dtype) * -4.0

        # Classify overtaking from the target's view: the ego is in the aft
        # sector of the target, is behind it, and is closing faster.
        target_forward = torch.stack((torch.cos(target_heading), torch.sin(target_heading)), dim=-1)
        ego_from_target = ego_p[:, None] - target_p
        ego_bearing_in_target = _wrap_angle(torch.atan2(ego_from_target[..., 1], ego_from_target[..., 0]) - target_heading)
        ego_behind = (ego_from_target * target_forward).sum(dim=-1) < 0.0
        ego_speed_along_target = (ego_v[:, None] * target_forward).sum(dim=-1)
        target_speed_along_target = (target_v * target_forward).sum(dim=-1)
        faster = ego_speed_along_target > target_speed_along_target
        overtaking = (
            valid_mid
            & (distance_mid < 400.0)
            & ego_behind
            & (torch.abs(ego_bearing_in_target * (180.0 / math.pi)) >= 112.5)
            & faster
            & closing_mid
        )
        overtaking_count = overtaking.to(dtype).sum(dim=1)
        overtaking_fraction = torch.where(
            colregs_count > 0, overtaking_count / colregs_count.clamp_min(1.0), torch.zeros_like(overtaking_count)
        )
        close_overtake = overtaking & (distance_mid < 100.0)
        colregs_sum += close_overtake.to(dtype) * -3.0
        r_colregs = torch.where(
            colregs_count > 0,
            colregs_sum.sum(dim=1) / colregs_count.clamp_min(1.0),
            torch.zeros_like(colregs_count),
        )
    else:
        r_colregs = torch.zeros_like(r_traffic)

    r_safe_dist = r_land + r_traffic

    # --------------------------------------------------------------- stability
    if k_heel is not None:
        heel_lever_ratio = float(k_heel)
    elif gm_t is not None and kg is not None and draft is not None:
        heel_lever_ratio = max(0.1, float(kg) - float(draft) / 2.0) / max(0.1, float(gm_t))
    else:
        heel_lever_ratio = estimate_k_heel_from_ais(vessel_type, draft, beam)
    phi_deg = torch.abs(torch.atan((accel_lat / 9.81) * heel_lever_ratio)) * (180.0 / math.pi)
    excess_heel = F.relu(phi_deg - 10.0)
    r_upright = (1.0 - (excess_heel / 10.0) ** 2).mean(dim=1)
    if component_floor is not None:
        r_upright = r_upright.clamp_min(component_floor)

    # ------------------------------------------------------------------ goal
    end_distance = torch.linalg.vector_norm(pts_xy[:, -1] - local_goals, dim=-1)
    initial_distance = torch.linalg.vector_norm(local_goals, dim=-1).clamp_min(_EPS)
    r_goal_dist = torch.exp(-end_distance / initial_distance)
    to_goal = local_goals[:, None] - pts_xy
    goal_direction = to_goal / torch.linalg.vector_norm(to_goal, dim=-1, keepdim=True).clamp_min(_EPS)
    velocity_direction = vel_xy / speeds[..., None].clamp_min(_EPS)
    r_goal_dir = F.relu((velocity_direction * goal_direction).sum(dim=-1)).mean(dim=1)
    r_goal = 0.5 * r_goal_dist + 0.5 * r_goal_dir

    # ------------------------------------------------------------- geodesic C2G
    r_geodesic = torch.zeros(batch, device=device, dtype=dtype)
    geodesic_start = torch.full((batch,), float("nan"), device=device, dtype=dtype)
    geodesic_end = torch.full((batch,), float("nan"), device=device, dtype=dtype)
    geodesic_progress_m = torch.zeros(batch, device=device, dtype=dtype)
    geodesic_query_valid = torch.zeros(batch, device=device, dtype=torch.bool)
    if geodesic_cost is not None:
        anchor_points = torch.zeros((batch, 1, 2), device=device, dtype=dtype)
        geodesic_start_values, start_valid = _sample_raster_bilinear(
            geodesic_cost, anchor_points, raster_origin_xy, raster_cell_size_m
        )
        geodesic_end_values, end_valid = _sample_raster_bilinear(
            geodesic_cost, pts_xy[:, -1:], raster_origin_xy, raster_cell_size_m
        )
        geodesic_start = geodesic_start_values[:, 0]
        geodesic_end = geodesic_end_values[:, 0]
        geodesic_query_valid = (
            geodesic_valid & start_valid[:, 0] & end_valid[:, 0]
        )
        geodesic_progress_m = torch.where(
            geodesic_query_valid,
            geodesic_start - geodesic_end,
            torch.zeros_like(geodesic_start),
        )
        # Normalize by the initial free-space cost. Positive means true
        # progress around barriers, while moving Euclidean-closer through land
        # is already rejected by the dense crossing term above.
        r_geodesic = torch.where(
            geodesic_query_valid,
            geodesic_progress_m / geodesic_start.abs().clamp_min(land_clearance_m),
            torch.zeros_like(geodesic_progress_m),
        ).clamp(min=-1.0, max=1.0)

    # ------------------------------------------------------------- kinematics
    excess_speed = F.relu(speeds - 12.0) / 12.0
    excess_accel = F.relu(torch.abs(accel_long) - 0.8) / 0.8
    excess_rot = F.relu(torch.abs(yaw_rate) - (3.0 * math.pi / 180.0)) / (3.0 * math.pi / 180.0)
    r_kinematics = 1.0 - (excess_speed.square() + excess_accel.square() + excess_rot.square()).mean(dim=1)
    if component_floor is not None:
        r_kinematics = r_kinematics.clamp_min(component_floor)

    r_comfort = 1.0 - torch.tanh(0.5 * torch.abs(jerk).mean(dim=1) + torch.abs(angular_accel).mean(dim=1))
    total_reward = (
        w_dist * r_safe_dist
        + w_upright * r_upright
        + w_goal * r_goal
        + w_kinematics * r_kinematics
        + w_comfort * r_comfort
        + w_colregs * r_colregs
        + w_geodesic * r_geodesic
    )
    if not torch.isfinite(total_reward).all():
        raise FloatingPointError("maritime reward became non-finite")

    if return_components:
        return total_reward, {
            "r_safe_dist": r_safe_dist,
            "r_land": r_land,
            "r_traffic": r_traffic,
            "r_cpa": r_cpa,
            "r_upright": r_upright,
            "r_goal": r_goal,
            "r_geodesic": r_geodesic,
            "r_kinematics": r_kinematics,
            "r_comfort": r_comfort,
            "r_colregs": r_colregs,
            "overtaking_fraction": overtaking_fraction,
            "phi_max_deg": phi_deg.max(dim=1).values,
            "clearance_min": torch.where(valid_clearance, clearance, torch.full_like(clearance, float("inf"))).min(dim=1).values,
            "segment_clearance_min": segment_clearance_min,
            "crossing_flag": crossing_flag,
            "rule_violation": rule_violation,
            "out_of_raster_flag": out_of_raster_flag,
            "first_crossing_segment": first_crossing_segment,
            "penetration_depth_max": penetration_depth_max,
            "raster_valid_fraction": raster_valid_fraction,
            "geodesic_valid": geodesic_query_valid,
            "geodesic_start_m": geodesic_start,
            "geodesic_end_m": geodesic_end,
            "geodesic_progress_m": geodesic_progress_m,
        }
    return total_reward
