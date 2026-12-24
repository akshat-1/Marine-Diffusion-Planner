"""Differentiable geometry and physical waypoint losses.

All coordinates accepted by this module are physical metres.  Padding is
represented by boolean masks rather than by sentinel coordinates, which keeps
invalid map values out of both the distance calculation and its gradients.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint


def physical_waypoint_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    scale: float = 100.0,
) -> torch.Tensor:
    """Return MSE after normalising metre residuals by ``scale``.

    A shared scale makes waypoint and endpoint terms comparable to the
    normalised action loss while retaining the physical meaning of the
    inputs.  ``scale`` is deliberately validated instead of silently falling
    back to a different unit.
    """
    scale_value = float(scale)
    if not torch.isfinite(torch.tensor(scale_value)) or scale_value <= 0.0:
        raise ValueError("physical waypoint loss scale must be finite and positive")
    return F.mse_loss(pred / scale_value, target / scale_value)


def _finite_coordinates(values: torch.Tensor) -> torch.Tensor:
    """Replace invalid coordinates without creating invalid arithmetic."""
    return torch.where(torch.isfinite(values), values, torch.zeros_like(values))


def _polygon_segments(
    map_lines: torch.Tensor,
    map_mask: torch.Tensor,
    map_point_mask: Optional[torch.Tensor],
):
    """Build adjacent and closing segments from padded polygon point arrays."""
    if map_lines.ndim != 4 or map_lines.shape[-1] != 2:
        raise ValueError("map_lines must have shape [B, N_polygon, N_point, 2]")
    batch, polygons, points, _ = map_lines.shape
    if map_mask.shape != (batch, polygons):
        raise ValueError("map_mask must have shape [B, N_polygon]")

    if map_point_mask is None:
        point_valid = torch.ones(
            (batch, polygons, points), dtype=torch.bool, device=map_lines.device
        )
    else:
        if map_point_mask.shape != (batch, polygons, points):
            raise ValueError("map_point_mask must match map_lines without its last dimension")
        point_valid = ~map_point_mask.to(dtype=torch.bool)

    polygon_valid = ~map_mask.to(dtype=torch.bool)
    point_valid = point_valid & polygon_valid.unsqueeze(-1)
    safe_lines = _finite_coordinates(map_lines)

    # Compact valid points while preserving their original order.  Dataset
    # padding is prefix-shaped, but accepting a non-prefix mask here prevents
    # malformed or externally collated geometry from connecting a real vertex
    # to a padded zero vertex.
    if points:
        order = torch.argsort((~point_valid).to(torch.int64), dim=-1, stable=True)
        safe_lines = safe_lines.gather(
            2, order.unsqueeze(-1).expand(-1, -1, -1, 2)
        )
        point_valid = point_valid.gather(2, order)

    # The explicit closing segment makes the distance and point-in-polygon
    # calculation a true closed-polygon calculation rather than a vertex test.
    if points > 1:
        start_adj = safe_lines[:, :, :-1, :]
        end_adj = safe_lines[:, :, 1:, :]
        valid_adj = point_valid[:, :, :-1] & point_valid[:, :, 1:]
    else:
        start_adj = safe_lines[:, :, :0, :]
        end_adj = safe_lines[:, :, :0, :]
        valid_adj = point_valid[:, :, :0]

    valid_count = point_valid.sum(dim=-1)
    has_closing_edge = valid_count >= 2
    if points:
        first = safe_lines[:, :, 0, :]
        last_indices = (valid_count.clamp_min(1) - 1).unsqueeze(-1).unsqueeze(-1)
        last = torch.gather(
            safe_lines,
            dim=2,
            index=last_indices.expand(-1, -1, 1, 2),
        ).squeeze(2)
    else:
        first = safe_lines.new_zeros((batch, polygons, 2))
        last = first
    close_start = last.unsqueeze(2)
    close_end = first.unsqueeze(2)
    close_valid = has_closing_edge.unsqueeze(-1)

    starts = torch.cat([start_adj, close_start], dim=2)
    ends = torch.cat([end_adj, close_end], dim=2)
    segment_valid = torch.cat([valid_adj, close_valid], dim=2)
    polygon_has_edge = segment_valid.any(dim=-1)
    polygon_has_area = valid_count >= 3
    return starts, ends, segment_valid, polygon_has_edge, polygon_has_area, safe_lines, point_valid


def polygon_clearance(
    points: torch.Tensor,
    map_lines: torch.Tensor,
    map_mask: torch.Tensor,
    map_point_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return signed clearance from closed map polygons in metres.

    Args:
        points: ``[B, T, 2]`` physical waypoint coordinates.
        map_lines: ``[B, N, P, 2]`` physical polygon vertices.
        map_mask: ``[B, N]`` where ``True`` means a padded polygon.
        map_point_mask: optional ``[B, N, P]`` point padding mask.

    Positive values are outside all polygons, negative values are inside at
    least one polygon, and the magnitude is the shortest distance to an edge.
    ``inf`` is returned only for batches with no usable polygon edges.  Map
    padding and non-finite padded coordinates are sanitised before arithmetic,
    so they cannot contaminate gradients of valid geometry.
    """
    if points.ndim != 3 or points.shape[-1] != 2:
        raise ValueError("points must have shape [B, T, 2]")
    if map_lines.shape[0] != points.shape[0]:
        raise ValueError("points and map_lines must have the same batch size")

    starts, ends, segment_valid, polygon_has_edge, polygon_has_area, safe_lines, point_valid = _polygon_segments(
        map_lines, map_mask, map_point_mask
    )
    safe_points = _finite_coordinates(points)
    batch, steps, _ = safe_points.shape
    polygons, segments = map_lines.shape[1], starts.shape[2]

    p = safe_points[:, :, None, None, :]  # B,T,1,1,2
    a = starts[:, None, :, :, :]         # B,1,N,S,2
    b = ends[:, None, :, :, :]
    ab = b - a
    denom = (ab * ab).sum(dim=-1).clamp_min(torch.finfo(safe_points.dtype).eps)
    projection = ((p - a) * ab).sum(dim=-1) / denom
    projection = projection.clamp(0.0, 1.0)
    closest = a + projection.unsqueeze(-1) * ab
    distance = torch.linalg.vector_norm(p - closest, dim=-1)
    distance = distance.masked_fill(~segment_valid[:, None, :, :], float("inf"))
    polygon_distance = distance.min(dim=-1).values  # B,T,N
    clearance_distance = polygon_distance.min(dim=-1).values  # B,T

    # Ray crossing is used only for the sign.  The selected distance remains a
    # differentiable segment distance, so gradients are meaningful away from
    # the usual measure-zero polygon boundaries.
    px = safe_points[:, :, 0][:, :, None, None]
    py = safe_points[:, :, 1][:, :, None, None]
    ax = a[..., 0]
    ay = a[..., 1]
    bx = b[..., 0]
    by = b[..., 1]
    crosses_y = (ay > py) != (by > py)
    x_intersection = ax + (py - ay) * (bx - ax) / (by - ay + torch.finfo(safe_points.dtype).eps)
    crosses = crosses_y & (px < x_intersection) & segment_valid[:, None, :, :]
    crossing_count = crosses.to(torch.int64).sum(dim=-1)
    inside_polygon = (crossing_count.remainder(2) == 1) & polygon_has_area[:, None, :]
    inside_any = inside_polygon.any(dim=-1)

    signed = torch.where(inside_any, -clearance_distance, clearance_distance)
    has_any_polygon = polygon_has_edge.any(dim=-1)
    return torch.where(has_any_polygon[:, None], signed, torch.full_like(signed, float("inf")))


def compute_ic_rcdl_obstacle_loss(
    pred_wpt_phys: torch.Tensor,
    target_wpt_phys: torch.Tensor,
    map_lines_phys: torch.Tensor,
    map_mask: torch.Tensor,
    map_point_mask: Optional[torch.Tensor] = None,
    delta_margin: Optional[float] = None,
    ship_length_m: Optional[torch.Tensor] = None,
    boundary_factor: float = 4.0,
) -> torch.Tensor:
    """Penalise predicted clearance deficits relative to the AIS path.

    Empty map batches contribute an exact finite zero with a zero gradient.
    Finite valid waypoint pairs use signed polygon clearance, including the
    inside/outside sign, instead of distances to padded or isolated vertices.
    In the current contract ``ship_length_m`` is supplied per sample and the
    relative-clearance tolerance is ``4 * ship_length_m``.  This is a
    vessel-scale safety boundary; the old fixed 10 m tolerance remains only as
    an explicit legacy fallback when callers pass ``delta_margin`` themselves.
    """
    if pred_wpt_phys.ndim != 3 or target_wpt_phys.shape != pred_wpt_phys.shape:
        raise ValueError("pred_wpt_phys and target_wpt_phys must both have shape [B, T, 2]")
    factor = float(boundary_factor)
    if not torch.isfinite(torch.as_tensor(factor)) or factor < 4.0:
        raise ValueError("boundary_factor must be finite and at least 4.0")
    if ship_length_m is None and delta_margin is None:
        raise ValueError("ship_length_m is required unless an explicit legacy delta_margin is supplied")
    if ship_length_m is not None:
        margin = torch.as_tensor(ship_length_m, device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype)
        if margin.ndim == 0:
            margin = margin.expand(pred_wpt_phys.shape[0])
        margin = margin.reshape(-1)
        if margin.numel() != pred_wpt_phys.shape[0]:
            raise ValueError("ship_length_m must be scalar or have one value per batch item")
        if not torch.isfinite(margin).all() or (margin <= 0.0).any():
            raise ValueError("ship_length_m must contain finite positive metres")
        # The IC-RCDL safety boundary is vessel-scale: a prediction must not
        # trade away four vessel lengths of clearance relative to the expert.
        margin = margin * factor
        if delta_margin is not None:
            legacy_margin = float(delta_margin)
            if not torch.isfinite(torch.as_tensor(legacy_margin)):
                raise ValueError("delta_margin must be finite")
            margin = torch.maximum(margin, torch.full_like(margin, legacy_margin))
    else:
        legacy_margin = float(delta_margin)
        if not torch.isfinite(torch.as_tensor(legacy_margin)) or legacy_margin < 0.0:
            raise ValueError("delta_margin must be finite and non-negative")
        margin = torch.full((pred_wpt_phys.shape[0],), legacy_margin, device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype)

    pred_clearance = polygon_clearance(
        pred_wpt_phys, map_lines_phys, map_mask, map_point_mask
    )
    target_clearance = polygon_clearance(
        target_wpt_phys, map_lines_phys, map_mask, map_point_mask
    )
    finite = torch.isfinite(pred_clearance) & torch.isfinite(target_clearance)
    if not finite.any():
        finite_pred = torch.where(
            torch.isfinite(pred_wpt_phys), pred_wpt_phys, torch.zeros_like(pred_wpt_phys)
        )
        return finite_pred.sum() * 0.0

    deficit = F.relu(target_clearance - pred_clearance - margin[:, None]).square()
    deficit = torch.where(finite, deficit, torch.zeros_like(deficit))
    counts = finite.sum(dim=-1).clamp_min(1)
    per_batch = deficit.sum(dim=-1) / counts.to(deficit.dtype)
    valid_batches = finite.any(dim=-1)
    if valid_batches.any():
        return per_batch[valid_batches].mean()
    finite_pred = torch.where(
        torch.isfinite(pred_wpt_phys), pred_wpt_phys, torch.zeros_like(pred_wpt_phys)
    )
    return finite_pred.sum() * 0.0


# The physical losses below deliberately use one normalization in one place.
# A deficit is measured in metres, reduced by ``CLEARANCE_NORMALIZATION_M``
# once, squared, and then aggregated.  Callers must not divide these losses
# again (the previous trainer divided the relative IC-RCDL term a second time).
CLEARANCE_NORMALIZATION_M = 100.0


def conservative_circle_radius(
    dimensions: torch.Tensor,
    *,
    fallback_radius_m: float = 0.0,
) -> torch.Tensor:
    """Return the radius of a circle conservatively enclosing ``L x W`` hulls."""
    dims = torch.as_tensor(dimensions)
    if dims.shape[-1] != 2:
        raise ValueError("dimensions must have a final [length, width] dimension")
    dims = dims.to(dtype=torch.get_default_dtype()) if not dims.is_floating_point() else dims
    dims = torch.nan_to_num(dims, nan=0.0, posinf=0.0, neginf=0.0).abs()
    radius = 0.5 * torch.linalg.vector_norm(dims, dim=-1)
    if fallback_radius_m:
        fallback = torch.as_tensor(
            float(fallback_radius_m), device=radius.device, dtype=radius.dtype
        )
        radius = torch.where(radius > 0.0, radius, fallback)
    return radius


def _validate_normalization(normalization_m):
    value = float(normalization_m)
    if not torch.isfinite(torch.as_tensor(value)) or value <= 0.0:
        raise ValueError("normalization_m must be finite and positive")
    return value


def _as_batch_anchor(anchor, batch, reference):
    if anchor is None:
        return reference.new_zeros((batch, 2)), torch.ones((batch,), dtype=torch.bool, device=reference.device)
    anchor = torch.as_tensor(anchor, device=reference.device, dtype=reference.dtype)
    if anchor.ndim == 1:
        anchor = anchor.unsqueeze(0).expand(batch, -1)
    if anchor.shape != (batch, 2):
        raise ValueError("anchor_position must have shape [B, 2] or [2]")
    valid = torch.isfinite(anchor).all(dim=-1)
    return _finite_coordinates(anchor), valid


def _path_segments(pred_wpt, anchor_position=None, future_mask=None):
    if pred_wpt.ndim != 3 or pred_wpt.shape[-1] != 2:
        raise ValueError("predicted waypoints must have shape [B, T, 2]")
    batch, steps, _ = pred_wpt.shape
    anchor, anchor_valid = _as_batch_anchor(anchor_position, batch, pred_wpt)
    safe_pred = _finite_coordinates(pred_wpt)
    if future_mask is None:
        waypoint_valid = torch.isfinite(pred_wpt).all(dim=-1)
    else:
        waypoint_valid = future_mask.to(device=pred_wpt.device, dtype=torch.bool)
        if waypoint_valid.shape != (batch, steps):
            raise ValueError("future_position_mask must have shape [B, T]")
        waypoint_valid = waypoint_valid & torch.isfinite(pred_wpt).all(dim=-1)
    path = torch.cat((anchor.unsqueeze(1), safe_pred), dim=1)
    valid = torch.cat((anchor_valid.unsqueeze(1), waypoint_valid), dim=1)
    return path[:, :-1], path[:, 1:], valid[:, :-1] & valid[:, 1:]


def _cross_2d(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _point_to_segment_distance(point, start, end):
    vector = end - start
    denom = (vector * vector).sum(dim=-1).clamp_min(torch.finfo(point.dtype).eps)
    fraction = ((point - start) * vector).sum(dim=-1) / denom
    fraction = fraction.clamp(0.0, 1.0)
    closest = start + fraction.unsqueeze(-1) * vector
    return torch.linalg.vector_norm(point - closest, dim=-1)


def _segment_to_segment_distance(p0, p1, q0, q1):
    """Differentiable 2-D segment distance with an explicit crossing branch."""
    direct_candidates = torch.stack((
        _point_to_segment_distance(p0, q0, q1),
        _point_to_segment_distance(p1, q0, q1),
        _point_to_segment_distance(q0, p0, p1),
        _point_to_segment_distance(q1, p0, p1),
    ), dim=-1)
    direct_distance = direct_candidates.min(dim=-1).values
    first = p1 - p0
    second = q1 - q0
    denominator = _cross_2d(first, second)
    offset = q0 - p0
    safe_denominator = torch.where(
        denominator.abs() > torch.finfo(p0.dtype).eps,
        denominator,
        torch.ones_like(denominator),
    )
    first_fraction = _cross_2d(offset, second) / safe_denominator
    second_fraction = _cross_2d(offset, first) / safe_denominator
    crosses = (
        (denominator.abs() > torch.finfo(p0.dtype).eps)
        & (first_fraction >= 0.0)
        & (first_fraction <= 1.0)
        & (second_fraction >= 0.0)
        & (second_fraction <= 1.0)
    )
    return torch.where(crosses, torch.zeros_like(direct_distance), direct_distance)


def _point_in_polygons(points, starts, ends, segment_valid, polygon_has_area):
    """Return [B, M, N] point-in-polygon indicators for padded polygons."""
    # ``points`` is [B, K, M, 2], where K is the path interval and M contains
    # start/end/midpoint samples.  Keep both axes explicit before broadcasting
    # against polygon segments [B, N, S, 2].  The previous implementation
    # dropped the M axis, which only failed once the runtime batch size was
    # larger than the prediction horizon.
    px = points[..., 0].unsqueeze(-1).unsqueeze(-1)  # [B, K, M, 1, 1]
    py = points[..., 1].unsqueeze(-1).unsqueeze(-1)
    ax = starts[:, None, None, ..., 0]  # [B, 1, 1, N, S]
    ay = starts[:, None, None, ..., 1]
    bx = ends[:, None, None, ..., 0]
    by = ends[:, None, None, ..., 1]
    crosses_y = (ay > py) != (by > py)
    epsilon = torch.finfo(points.dtype).eps
    x_intersection = ax + (py - ay) * (bx - ax) / (by - ay + epsilon)
    crosses = crosses_y & (px < x_intersection) & segment_valid[:, None, None, ...]
    crossing_count = crosses.to(torch.int64).sum(dim=-1)
    return (crossing_count.remainder(2) == 1) & polygon_has_area[:, None, None, :]


def _land_interval_clearance(
    path_start,
    path_end,
    interval_valid,
    static_obstacle_lines,
    static_obstacle_mask,
    static_obstacle_point_mask=None,
    _batch_chunk_size=1,
):
    # Full-obstacle supervision can be much larger than the encoder tensors.
    # Evaluate one batch slice at a time to bound the temporary
    # [batch, interval, polygon, segment] distance tensor. Concatenation keeps
    # the autograd graph connected while avoiding multi-GiB allocations at the
    # trainer's normal batch size.
    batch = path_start.shape[0]
    if _batch_chunk_size and batch > _batch_chunk_size:
        signed_parts = []
        valid_parts = []
        for start in range(0, batch, _batch_chunk_size):
            stop = min(start + _batch_chunk_size, batch)
            signed_part, valid_part = _land_interval_clearance(
                path_start[start:stop],
                path_end[start:stop],
                interval_valid[start:stop],
                static_obstacle_lines[start:stop],
                static_obstacle_mask[start:stop],
                None if static_obstacle_point_mask is None else static_obstacle_point_mask[start:stop],
                _batch_chunk_size=0,
            )
            signed_parts.append(signed_part)
            valid_parts.append(valid_part)
        return torch.cat(signed_parts, dim=0), torch.cat(valid_parts, dim=0)

    starts, ends, segment_valid, polygon_has_edge, polygon_has_area, _, _ = _polygon_segments(
        static_obstacle_lines,
        static_obstacle_mask,
        static_obstacle_point_mask,
    )
    # [B, K, N, S, 2] versus [B, K, N, S, 2]
    p0 = path_start[:, :, None, None, :]
    p1 = path_end[:, :, None, None, :]
    q0 = starts[:, None, :, :, :]
    q1 = ends[:, None, :, :, :]
    distances = _segment_to_segment_distance(p0, p1, q0, q1)
    distances = distances.masked_fill(~segment_valid[:, None, :, :], float("inf"))
    polygon_distance = distances.min(dim=-1).values  # [B, K, N]

    # A path entirely inside a polygon must be negative clearance even if it
    # never intersects an edge.  Endpoint/midpoint tests cover the practical
    # waypoint case; edge crossings already have distance zero.
    midpoint = 0.5 * (path_start + path_end)
    inside = _point_in_polygons(
        torch.stack((path_start, path_end, midpoint), dim=2),
        starts,
        ends,
        segment_valid,
        polygon_has_area,
    ).any(dim=2)
    signed = torch.where(inside, -polygon_distance, polygon_distance)
    valid = interval_valid[:, :, None] & polygon_has_edge[:, None, :]
    return signed, valid


def _aggregate_clearance_deficit(deficit, valid, normalization_m, reference):
    """Max over intervals/obstacles per sample, then mean valid samples."""
    normalization = _validate_normalization(normalization_m)
    safe_deficit = torch.where(valid, torch.relu(deficit), torch.zeros_like(deficit))
    if safe_deficit.numel() == 0 or 0 in safe_deficit.shape[1:]:
        empty_max = reference.new_zeros((reference.shape[0],))
        empty_valid = torch.zeros((reference.shape[0],), dtype=torch.bool, device=reference.device)
        safe_reference = torch.where(
            torch.isfinite(reference), reference, torch.zeros_like(reference)
        )
        return safe_reference.sum() * 0.0, empty_max, empty_valid
    if safe_deficit.ndim == 3:
        sample_has_value = valid.any(dim=(1, 2))
        sample_max = safe_deficit.amax(dim=(1, 2))
    elif safe_deficit.ndim == 2:
        sample_has_value = valid.any(dim=1)
        sample_max = safe_deficit.amax(dim=1)
    else:
        raise ValueError("clearance deficits must have shape [B, K] or [B, N, K]")
    normalized = (sample_max / normalization).square()
    if sample_has_value.any():
        return normalized[sample_has_value].mean(), sample_max, sample_has_value
    # Preserve a connected, finite zero for empty/padded batches.
    return reference.sum() * 0.0, sample_max, sample_has_value


def _compute_absolute_land_clearance_loss_on_device(
    pred_wpt_phys: torch.Tensor,
    static_obstacle_lines_phys: torch.Tensor,
    static_obstacle_mask: torch.Tensor,
    *,
    anchor_position: Optional[torch.Tensor] = None,
    ego_length_m=None,
    ego_width_m=None,
    ego_radius_m=None,
    land_clearance_m: Optional[float] = None,
    land_clearance_factor: float = 4.0,
    static_obstacle_point_mask: Optional[torch.Tensor] = None,
    future_position_mask: Optional[torch.Tensor] = None,
    normalization_m: float = CLEARANCE_NORMALIZATION_M,
    return_diagnostics: bool = False,
):
    """Penalise absolute land-hull clearance deficits along every path interval.

    Hulls are conservatively represented by circumscribed circles.  The path
    includes the anchor-to-first-waypoint segment and every between-waypoint
    segment.  Static geometry is never compared with the expert trajectory,
    making this an absolute physical constraint rather than IC-RCDL.
    """
    if static_obstacle_lines_phys.ndim != 4 or static_obstacle_lines_phys.shape[-1] != 2:
        raise ValueError("static_obstacle_lines_phys must have shape [B, N, P, 2]")
    batch = pred_wpt_phys.shape[0]
    if static_obstacle_mask.shape != (batch, static_obstacle_lines_phys.shape[1]):
        raise ValueError("static_obstacle_mask must have shape [B, N]")
    if ego_radius_m is None:
        if ego_length_m is None or ego_width_m is None:
            raise ValueError("ego_length_m and ego_width_m are required when ego_radius_m is absent")
        ego_dimensions = torch.stack(
            (
                torch.as_tensor(ego_length_m, device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype),
                torch.as_tensor(ego_width_m, device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype),
            ), dim=-1,
        )
        ego_radius = conservative_circle_radius(ego_dimensions)
    else:
        ego_radius = torch.as_tensor(ego_radius_m, device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype)
    if ego_radius.ndim == 0:
        ego_radius = ego_radius.expand(batch)
    if ego_radius.shape != (batch,) or not torch.isfinite(ego_radius).all() or (ego_radius < 0).any():
        raise ValueError("ego radius must be finite and non-negative per batch item")

    path_start, path_end, interval_valid = _path_segments(
        pred_wpt_phys, anchor_position=anchor_position, future_mask=future_position_mask
    )
    signed, valid = _land_interval_clearance(
        path_start,
        path_end,
        interval_valid,
        static_obstacle_lines_phys,
        static_obstacle_mask,
        static_obstacle_point_mask,
    )
    effective_clearance = signed - ego_radius[:, None, None]
    if land_clearance_m is None:
        factor = float(land_clearance_factor)
        if not torch.isfinite(torch.as_tensor(factor)) or factor < 0.0:
            raise ValueError("land_clearance_factor must be finite and non-negative")
        length = torch.as_tensor(ego_length_m, device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype)
        if length.ndim == 0:
            length = length.expand(batch)
        if length.shape != (batch,) or not torch.isfinite(length).all() or (length < 0).any():
            raise ValueError("ego_length_m must be finite and non-negative per batch item")
        required = factor * length[:, None, None]
    else:
        required = torch.as_tensor(float(land_clearance_m), device=pred_wpt_phys.device, dtype=pred_wpt_phys.dtype)
        if not torch.isfinite(required) or required < 0:
            raise ValueError("land_clearance_m must be finite and non-negative")
    deficit = torch.relu(required - effective_clearance)
    loss, sample_max, sample_has_value = _aggregate_clearance_deficit(
        deficit, valid, normalization_m, pred_wpt_phys
    )
    if return_diagnostics:
        return loss, {
            "max_deficit_m": sample_max,
            "valid_sample_mask": sample_has_value,
            "valid_mask": valid,
            "effective_clearance_m": effective_clearance,
            "interval_deficit_m": torch.where(valid, deficit, torch.zeros_like(deficit)),
        }
    return loss


def _slice_batch_value(value, start: int, stop: int, batch: int):
    """Slice a batch-shaped optional value without slicing scalars/constants."""
    if value is None or not isinstance(value, torch.Tensor):
        return value
    if value.ndim > 0 and value.shape[0] == batch:
        return value[start:stop]
    return value


def _diagnostics_to_cpu(diagnostics):
    """Detach logging diagnostics so they do not retain accelerator graphs."""
    return {
        key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for key, value in diagnostics.items()
    }


def compute_absolute_land_clearance_loss(
    pred_wpt_phys: torch.Tensor,
    static_obstacle_lines_phys: torch.Tensor,
    static_obstacle_mask: torch.Tensor,
    *,
    anchor_position: Optional[torch.Tensor] = None,
    ego_length_m=None,
    ego_width_m=None,
    ego_radius_m=None,
    land_clearance_m: Optional[float] = None,
    land_clearance_factor: float = 4.0,
    static_obstacle_point_mask: Optional[torch.Tensor] = None,
    future_position_mask: Optional[torch.Tensor] = None,
    normalization_m: float = CLEARANCE_NORMALIZATION_M,
    return_diagnostics: bool = False,
    geometry_batch_chunk_size: int = 1,
):
    """Compute land clearance while optionally offloading raw geometry.

    The model prediction remains on the accelerator, while CPU-resident raw
    polygons are copied one batch slice at a time.  This bounds the peak GPU
    allocation without detaching the clearance gradients from ``pred_wpt_phys``.
    When geometry already lives on the prediction device, the original
    vectorized implementation is used directly.
    """
    if static_obstacle_lines_phys.device == pred_wpt_phys.device:
        static_obstacle_mask = static_obstacle_mask.to(
            device=pred_wpt_phys.device, dtype=torch.bool
        )
        if static_obstacle_point_mask is not None:
            static_obstacle_point_mask = static_obstacle_point_mask.to(
                device=pred_wpt_phys.device, dtype=torch.bool
            )
        return _compute_absolute_land_clearance_loss_on_device(
            pred_wpt_phys,
            static_obstacle_lines_phys,
            static_obstacle_mask,
            anchor_position=anchor_position,
            ego_length_m=ego_length_m,
            ego_width_m=ego_width_m,
            ego_radius_m=ego_radius_m,
            land_clearance_m=land_clearance_m,
            land_clearance_factor=land_clearance_factor,
            static_obstacle_point_mask=static_obstacle_point_mask,
            future_position_mask=future_position_mask,
            normalization_m=normalization_m,
            return_diagnostics=return_diagnostics,
        )

    chunk_size = int(geometry_batch_chunk_size)
    if chunk_size <= 0:
        raise ValueError("geometry_batch_chunk_size must be positive")
    # Normalize every raw geometry tensor to host memory before creating chunk
    # closures.  This prevents a mixed-device caller from accidentally keeping
    # a large GPU mask/coordinate tensor alive for the whole backward pass.
    lines_cpu = static_obstacle_lines_phys.detach().cpu()
    obstacle_mask_cpu = static_obstacle_mask.detach().cpu()
    point_mask_cpu = (
        None if static_obstacle_point_mask is None
        else static_obstacle_point_mask.detach().cpu()
    )
    batch = pred_wpt_phys.shape[0]
    if lines_cpu.shape[0] != batch:
        raise ValueError("static geometry and predictions must have the same batch size")

    chunk_specs = []
    diagnostics = [] if return_diagnostics else None
    total_valid_samples = 0
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        lines = lines_cpu[start:stop].to(
            device=pred_wpt_phys.device, non_blocking=True
        )
        obstacle_mask = obstacle_mask_cpu[start:stop].to(
            device=pred_wpt_phys.device, non_blocking=True
        )
        point_mask = None
        if point_mask_cpu is not None:
            point_mask = point_mask_cpu[start:stop].to(
                device=pred_wpt_phys.device, non_blocking=True
            )
        chunk_anchor = _slice_batch_value(anchor_position, start, stop, batch)
        chunk_length = _slice_batch_value(ego_length_m, start, stop, batch)
        chunk_width = _slice_batch_value(ego_width_m, start, stop, batch)
        chunk_radius = _slice_batch_value(ego_radius_m, start, stop, batch)
        chunk_future_mask = _slice_batch_value(future_position_mask, start, stop, batch)

        # A no-grad probe supplies the valid-sample count and logging values.
        # The differentiable loss below is activation-checkpointed so geometry
        # temporaries are recomputed during backward rather than retained for
        # every CPU-offloaded chunk.
        with torch.no_grad():
            _, diag = _compute_absolute_land_clearance_loss_on_device(
                pred_wpt_phys[start:stop].detach(),
                lines,
                obstacle_mask,
                anchor_position=chunk_anchor,
                ego_length_m=chunk_length,
                ego_width_m=chunk_width,
                ego_radius_m=chunk_radius,
                land_clearance_m=land_clearance_m,
                land_clearance_factor=land_clearance_factor,
                static_obstacle_point_mask=point_mask,
                future_position_mask=chunk_future_mask,
                normalization_m=normalization_m,
                return_diagnostics=True,
            )
        valid_count = int(diag["valid_sample_mask"].sum().item())
        total_valid_samples += valid_count
        if diagnostics is not None:
            diagnostics.append(_diagnostics_to_cpu(diag))
        chunk_specs.append(
            (
                start,
                stop,
                lines_cpu[start:stop],
                obstacle_mask_cpu[start:stop],
                None if point_mask_cpu is None else point_mask_cpu[start:stop],
                chunk_anchor,
                chunk_length,
                chunk_width,
                chunk_radius,
                chunk_future_mask,
                valid_count,
            )
        )

    if not chunk_specs:
        zero = pred_wpt_phys.sum() * 0.0
        return (zero, {}) if return_diagnostics else zero

    if total_valid_samples:
        normalization = _validate_normalization(normalization_m)
        chunk_losses = []
        for (
            start, stop, lines, obstacle_mask, point_mask, chunk_anchor,
            chunk_length, chunk_width, chunk_radius, chunk_future_mask, valid_count,
        ) in chunk_specs:
            if not valid_count:
                continue

            def _chunk_loss(
                pred_chunk,
                _lines=lines,
                _obstacle_mask=obstacle_mask,
                _point_mask=point_mask,
                _anchor=chunk_anchor,
                _length=chunk_length,
                _width=chunk_width,
                _radius=chunk_radius,
                _future_mask=chunk_future_mask,
                _valid_count=valid_count,
            ):
                _lines = _lines.to(device=pred_chunk.device, non_blocking=True)
                _obstacle_mask = _obstacle_mask.to(
                    device=pred_chunk.device, non_blocking=True
                )
                if _point_mask is not None:
                    _point_mask = _point_mask.to(
                        device=pred_chunk.device, non_blocking=True
                    )
                value = _compute_absolute_land_clearance_loss_on_device(
                    pred_chunk,
                    _lines,
                    _obstacle_mask,
                    anchor_position=_anchor,
                    ego_length_m=_length,
                    ego_width_m=_width,
                    ego_radius_m=_radius,
                    land_clearance_m=land_clearance_m,
                    land_clearance_factor=land_clearance_factor,
                    static_obstacle_point_mask=_point_mask,
                    future_position_mask=_future_mask,
                    normalization_m=normalization_m,
                    return_diagnostics=False,
                )
                return value * (float(_valid_count) / float(total_valid_samples))

            chunk_losses.append(
                activation_checkpoint(
                    _chunk_loss,
                    pred_wpt_phys[start:stop],
                    use_reentrant=False,
                )
            )
        loss = sum(chunk_losses) if chunk_losses else pred_wpt_phys.sum() * 0.0
    else:
        loss = pred_wpt_phys.sum() * 0.0

    if not return_diagnostics:
        return loss

    max_deficit = torch.cat([item["max_deficit_m"] for item in diagnostics], dim=0)
    valid_samples = torch.cat(
        [item["valid_sample_mask"] for item in diagnostics], dim=0
    )
    combined = {
        "max_deficit_m": max_deficit,
        "valid_sample_mask": valid_samples,
        "valid_mask": torch.cat([item["valid_mask"] for item in diagnostics], dim=0),
        "effective_clearance_m": torch.cat(
            [item["effective_clearance_m"] for item in diagnostics], dim=0
        ),
        "interval_deficit_m": torch.cat(
            [item["interval_deficit_m"] for item in diagnostics], dim=0
        ),
    }
    return (loss, combined) if return_diagnostics else loss


def _compute_absolute_ship_clearance_loss_on_device(
    pred_wpt_phys: torch.Tensor,
    dynamic_obstacle_anchor_positions: torch.Tensor,
    dynamic_obstacle_future_positions: torch.Tensor,
    dynamic_obstacle_dimensions: torch.Tensor,
    dynamic_obstacle_mask: torch.Tensor,
    *,
    ego_anchor_position: Optional[torch.Tensor] = None,
    dynamic_obstacle_anchor_mask: Optional[torch.Tensor] = None,
    dynamic_obstacle_future_mask: Optional[torch.Tensor] = None,
    ego_length_m=None,
    ego_width_m=None,
    ego_radius_m=None,
    ship_clearance_m: Optional[float] = None,
    ship_clearance_factor: float = 4.0,
    normalization_m: float = CLEARANCE_NORMALIZATION_M,
    future_position_mask: Optional[torch.Tensor] = None,
    return_diagnostics: bool = False,
):
    """Penalise absolute conservative-circle separation deficits from moving ships."""
    if pred_wpt_phys.ndim != 3 or pred_wpt_phys.shape[-1] != 2:
        raise ValueError("pred_wpt_phys must have shape [B, T, 2]")
    batch, steps, _ = pred_wpt_phys.shape
    anchor = torch.as_tensor(
        dynamic_obstacle_anchor_positions,
        device=pred_wpt_phys.device,
        dtype=pred_wpt_phys.dtype,
    )
    future = torch.as_tensor(
        dynamic_obstacle_future_positions,
        device=pred_wpt_phys.device,
        dtype=pred_wpt_phys.dtype,
    )
    dimensions = torch.as_tensor(
        dynamic_obstacle_dimensions,
        device=pred_wpt_phys.device,
        dtype=pred_wpt_phys.dtype,
    )
    obstacle_mask = dynamic_obstacle_mask.to(device=pred_wpt_phys.device, dtype=torch.bool)
    if anchor.ndim != 3 or anchor.shape[0] != batch or anchor.shape[-1] != 2:
        raise ValueError("dynamic obstacle anchors must have shape [B, N, 2]")
    if future.ndim != 4 or future.shape[:2] != anchor.shape[:2] or future.shape[-1] != 2:
        raise ValueError("dynamic obstacle futures must have shape [B, N, T, 2]")
    if future.shape[2] != steps:
        raise ValueError("dynamic obstacle futures must share the predicted horizon")
    if dimensions.shape != (*anchor.shape[:2], 2) or obstacle_mask.shape != anchor.shape[:2]:
        raise ValueError("dynamic obstacle dimensions/mask do not match anchors")
    n_obstacles = anchor.shape[1]
    if dynamic_obstacle_anchor_mask is None:
        anchor_valid = torch.ones((batch, n_obstacles), dtype=torch.bool, device=anchor.device)
    else:
        anchor_valid = dynamic_obstacle_anchor_mask.to(device=anchor.device, dtype=torch.bool)
    if dynamic_obstacle_future_mask is None:
        future_valid = torch.ones((batch, n_obstacles, steps), dtype=torch.bool, device=anchor.device)
    else:
        future_valid = dynamic_obstacle_future_mask.to(device=anchor.device, dtype=torch.bool)
    if anchor_valid.shape != (batch, n_obstacles) or future_valid.shape != (batch, n_obstacles, steps):
        raise ValueError("dynamic obstacle position masks have invalid shapes")
    anchor_valid = anchor_valid & torch.isfinite(anchor).all(dim=-1)
    future_valid = future_valid & torch.isfinite(future).all(dim=-1)
    obstacle_valid = (~obstacle_mask) & torch.isfinite(dimensions).all(dim=-1) & (dimensions > 0).any(dim=-1)
    ship_radius = conservative_circle_radius(dimensions)
    if ego_radius_m is None:
        if ego_length_m is None or ego_width_m is None:
            raise ValueError("ego_length_m and ego_width_m are required when ego_radius_m is absent")
        ego_dimensions = torch.stack(
            (
                torch.as_tensor(ego_length_m, device=anchor.device, dtype=anchor.dtype),
                torch.as_tensor(ego_width_m, device=anchor.device, dtype=anchor.dtype),
            ), dim=-1,
        )
        ego_radius = conservative_circle_radius(ego_dimensions)
    else:
        ego_radius = torch.as_tensor(ego_radius_m, device=anchor.device, dtype=anchor.dtype)
    if ego_radius.ndim == 0:
        ego_radius = ego_radius.expand(batch)
    if ego_radius.shape != (batch,) or not torch.isfinite(ego_radius).all() or (ego_radius < 0).any():
        raise ValueError("ego radius must be finite and non-negative per batch item")

    path_start, path_end, interval_valid = _path_segments(
        pred_wpt_phys, anchor_position=ego_anchor_position, future_mask=future_position_mask
    )
    other_positions = torch.cat((anchor.unsqueeze(2), _finite_coordinates(future)), dim=2)
    other_valid = torch.cat((anchor_valid.unsqueeze(2), future_valid), dim=2)
    other_start = other_positions[:, :, :-1, :].unsqueeze(1)  # [B, 1, N, K, 2]
    other_end = other_positions[:, :, 1:, :].unsqueeze(1)
    ego_start = path_start.unsqueeze(2)  # [B, K, 1, 2]
    ego_end = path_end.unsqueeze(2)
    # Reorder to [B, N, K, 2] for the per-obstacle aggregation contract.
    distance_parts = []
    # Keep the dynamic-ship distance tensor bounded for the same reason as the
    # static-land path above. Each slice retains gradients to its prediction
    # coordinates and is concatenated after the geometric operation.
    for start in range(0, batch):
        stop = start + 1
        distance_parts.append(
            _segment_to_segment_distance(
                ego_start[start:stop].expand(-1, -1, n_obstacles, -1),
                ego_end[start:stop].expand(-1, -1, n_obstacles, -1),
                other_start[start:stop].squeeze(1).transpose(1, 2),
                other_end[start:stop].squeeze(1).transpose(1, 2),
            ).transpose(1, 2)
        )
    distances = torch.cat(distance_parts, dim=0)
    moving_interval_valid = (
        interval_valid[:, None, :]
        & other_valid[:, :, :-1]
        & other_valid[:, :, 1:]
        & obstacle_valid[:, :, None]
    )
    effective_clearance = distances - ego_radius[:, None, None] - ship_radius[:, :, None]
    if ship_clearance_m is None:
        factor = float(ship_clearance_factor)
        if not torch.isfinite(torch.as_tensor(factor)) or factor < 0.0:
            raise ValueError("ship_clearance_factor must be finite and non-negative")
        ego_length = torch.as_tensor(ego_length_m, device=anchor.device, dtype=anchor.dtype)
        if ego_length.ndim == 0:
            ego_length = ego_length.expand(batch)
        if ego_length.shape != (batch,) or not torch.isfinite(ego_length).all() or (ego_length < 0).any():
            raise ValueError("ego_length_m must be finite and non-negative per batch item")
        required = factor * torch.maximum(
            ego_length[:, None], dimensions[..., 0]
        ).unsqueeze(-1)
    else:
        required = torch.as_tensor(float(ship_clearance_m), device=anchor.device, dtype=anchor.dtype)
        if not torch.isfinite(required) or required < 0:
            raise ValueError("ship_clearance_m must be finite and non-negative")
    deficit = torch.relu(required - effective_clearance)
    loss, sample_max, sample_has_value = _aggregate_clearance_deficit(
        deficit, moving_interval_valid, normalization_m, pred_wpt_phys
    )
    if return_diagnostics:
        return loss, {
            "max_deficit_m": sample_max,
            "valid_sample_mask": sample_has_value,
            "valid_mask": moving_interval_valid,
            "effective_clearance_m": effective_clearance,
            "interval_deficit_m": torch.where(
                moving_interval_valid, deficit, torch.zeros_like(deficit)
            ),
        }
    return loss


def compute_absolute_ship_clearance_loss(
    pred_wpt_phys: torch.Tensor,
    dynamic_obstacle_anchor_positions: torch.Tensor,
    dynamic_obstacle_future_positions: torch.Tensor,
    dynamic_obstacle_dimensions: torch.Tensor,
    dynamic_obstacle_mask: torch.Tensor,
    *,
    ego_anchor_position: Optional[torch.Tensor] = None,
    dynamic_obstacle_anchor_mask: Optional[torch.Tensor] = None,
    dynamic_obstacle_future_mask: Optional[torch.Tensor] = None,
    ego_length_m=None,
    ego_width_m=None,
    ego_radius_m=None,
    ship_clearance_m: Optional[float] = None,
    ship_clearance_factor: float = 4.0,
    normalization_m: float = CLEARANCE_NORMALIZATION_M,
    future_position_mask: Optional[torch.Tensor] = None,
    return_diagnostics: bool = False,
    geometry_batch_chunk_size: int = 1,
):
    """Compute moving-ship clearance while offloading raw tracks by chunk."""
    if dynamic_obstacle_anchor_positions.device == pred_wpt_phys.device:
        dynamic_obstacle_future_positions = dynamic_obstacle_future_positions.to(
            device=pred_wpt_phys.device
        )
        dynamic_obstacle_dimensions = dynamic_obstacle_dimensions.to(
            device=pred_wpt_phys.device
        )
        dynamic_obstacle_mask = dynamic_obstacle_mask.to(
            device=pred_wpt_phys.device, dtype=torch.bool
        )
        if dynamic_obstacle_anchor_mask is not None:
            dynamic_obstacle_anchor_mask = dynamic_obstacle_anchor_mask.to(
                device=pred_wpt_phys.device, dtype=torch.bool
            )
        if dynamic_obstacle_future_mask is not None:
            dynamic_obstacle_future_mask = dynamic_obstacle_future_mask.to(
                device=pred_wpt_phys.device, dtype=torch.bool
            )
        return _compute_absolute_ship_clearance_loss_on_device(
            pred_wpt_phys,
            dynamic_obstacle_anchor_positions,
            dynamic_obstacle_future_positions,
            dynamic_obstacle_dimensions,
            dynamic_obstacle_mask,
            ego_anchor_position=ego_anchor_position,
            dynamic_obstacle_anchor_mask=dynamic_obstacle_anchor_mask,
            dynamic_obstacle_future_mask=dynamic_obstacle_future_mask,
            ego_length_m=ego_length_m,
            ego_width_m=ego_width_m,
            ego_radius_m=ego_radius_m,
            ship_clearance_m=ship_clearance_m,
            ship_clearance_factor=ship_clearance_factor,
            normalization_m=normalization_m,
            future_position_mask=future_position_mask,
            return_diagnostics=return_diagnostics,
        )

    chunk_size = int(geometry_batch_chunk_size)
    if chunk_size <= 0:
        raise ValueError("geometry_batch_chunk_size must be positive")
    anchor_cpu = dynamic_obstacle_anchor_positions.detach().cpu()
    future_cpu = dynamic_obstacle_future_positions.detach().cpu()
    dimensions_cpu = dynamic_obstacle_dimensions.detach().cpu()
    obstacle_mask_cpu = dynamic_obstacle_mask.detach().cpu()
    anchor_mask_cpu = (
        None if dynamic_obstacle_anchor_mask is None
        else dynamic_obstacle_anchor_mask.detach().cpu()
    )
    future_mask_cpu = (
        None if dynamic_obstacle_future_mask is None
        else dynamic_obstacle_future_mask.detach().cpu()
    )
    batch = pred_wpt_phys.shape[0]
    if anchor_cpu.shape[0] != batch:
        raise ValueError("dynamic geometry and predictions must have the same batch size")

    chunk_specs = []
    diagnostics = [] if return_diagnostics else None
    total_valid_samples = 0
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        anchor = anchor_cpu[start:stop].to(
            device=pred_wpt_phys.device, non_blocking=True
        )
        future = future_cpu[start:stop].to(
            device=pred_wpt_phys.device, non_blocking=True
        )
        dimensions = dimensions_cpu[start:stop].to(
            device=pred_wpt_phys.device, non_blocking=True
        )
        obstacle_mask = obstacle_mask_cpu[start:stop].to(
            device=pred_wpt_phys.device, non_blocking=True
        )
        anchor_mask = None
        if anchor_mask_cpu is not None:
            anchor_mask = anchor_mask_cpu[start:stop].to(
                device=pred_wpt_phys.device, non_blocking=True
            )
        future_mask = None
        if future_mask_cpu is not None:
            future_mask = future_mask_cpu[start:stop].to(
                device=pred_wpt_phys.device, non_blocking=True
            )
        chunk_ego_anchor = _slice_batch_value(ego_anchor_position, start, stop, batch)
        chunk_length = _slice_batch_value(ego_length_m, start, stop, batch)
        chunk_width = _slice_batch_value(ego_width_m, start, stop, batch)
        chunk_radius = _slice_batch_value(ego_radius_m, start, stop, batch)
        chunk_future_mask = _slice_batch_value(future_position_mask, start, stop, batch)
        with torch.no_grad():
            _, diag = _compute_absolute_ship_clearance_loss_on_device(
                pred_wpt_phys[start:stop].detach(),
                anchor,
                future,
                dimensions,
                obstacle_mask,
                ego_anchor_position=chunk_ego_anchor,
                dynamic_obstacle_anchor_mask=anchor_mask,
                dynamic_obstacle_future_mask=future_mask,
                ego_length_m=chunk_length,
                ego_width_m=chunk_width,
                ego_radius_m=chunk_radius,
                ship_clearance_m=ship_clearance_m,
                ship_clearance_factor=ship_clearance_factor,
                normalization_m=normalization_m,
                future_position_mask=chunk_future_mask,
                return_diagnostics=True,
            )
        valid_count = int(diag["valid_sample_mask"].sum().item())
        total_valid_samples += valid_count
        if diagnostics is not None:
            diagnostics.append(_diagnostics_to_cpu(diag))
        chunk_specs.append(
            (
                start,
                stop,
                anchor_cpu[start:stop],
                future_cpu[start:stop],
                dimensions_cpu[start:stop],
                obstacle_mask_cpu[start:stop],
                None if anchor_mask_cpu is None else anchor_mask_cpu[start:stop],
                None if future_mask_cpu is None else future_mask_cpu[start:stop],
                chunk_ego_anchor,
                chunk_length,
                chunk_width,
                chunk_radius,
                chunk_future_mask,
                valid_count,
            )
        )

    if not chunk_specs:
        zero = pred_wpt_phys.sum() * 0.0
        return (zero, {}) if return_diagnostics else zero

    if total_valid_samples:
        _validate_normalization(normalization_m)
        chunk_losses = []
        for (
            start, stop, anchor, future, dimensions, obstacle_mask,
            anchor_mask, future_mask, chunk_ego_anchor, chunk_length,
            chunk_width, chunk_radius, chunk_future_mask, valid_count,
        ) in chunk_specs:
            if not valid_count:
                continue

            def _chunk_loss(
                pred_chunk,
                _anchor=anchor,
                _future=future,
                _dimensions=dimensions,
                _obstacle_mask=obstacle_mask,
                _anchor_mask=anchor_mask,
                _future_mask=future_mask,
                _ego_anchor=chunk_ego_anchor,
                _length=chunk_length,
                _width=chunk_width,
                _radius=chunk_radius,
                _chunk_future_mask=chunk_future_mask,
                _valid_count=valid_count,
            ):
                _anchor = _anchor.to(device=pred_chunk.device, non_blocking=True)
                _future = _future.to(device=pred_chunk.device, non_blocking=True)
                _dimensions = _dimensions.to(device=pred_chunk.device, non_blocking=True)
                _obstacle_mask = _obstacle_mask.to(
                    device=pred_chunk.device, non_blocking=True
                )
                if _anchor_mask is not None:
                    _anchor_mask = _anchor_mask.to(
                        device=pred_chunk.device, non_blocking=True
                    )
                if _future_mask is not None:
                    _future_mask = _future_mask.to(
                        device=pred_chunk.device, non_blocking=True
                    )
                value = _compute_absolute_ship_clearance_loss_on_device(
                    pred_chunk,
                    _anchor,
                    _future,
                    _dimensions,
                    _obstacle_mask,
                    ego_anchor_position=_ego_anchor,
                    dynamic_obstacle_anchor_mask=_anchor_mask,
                    dynamic_obstacle_future_mask=_future_mask,
                    ego_length_m=_length,
                    ego_width_m=_width,
                    ego_radius_m=_radius,
                    ship_clearance_m=ship_clearance_m,
                    ship_clearance_factor=ship_clearance_factor,
                    normalization_m=normalization_m,
                    future_position_mask=_chunk_future_mask,
                    return_diagnostics=False,
                )
                return value * (float(_valid_count) / float(total_valid_samples))

            chunk_losses.append(
                activation_checkpoint(
                    _chunk_loss,
                    pred_wpt_phys[start:stop],
                    use_reentrant=False,
                )
            )
        loss = sum(chunk_losses) if chunk_losses else pred_wpt_phys.sum() * 0.0
    else:
        loss = pred_wpt_phys.sum() * 0.0

    if not return_diagnostics:
        return loss

    max_deficit = torch.cat([item["max_deficit_m"] for item in diagnostics], dim=0)
    valid_samples = torch.cat(
        [item["valid_sample_mask"] for item in diagnostics], dim=0
    )
    combined = {
        "max_deficit_m": max_deficit,
        "valid_sample_mask": valid_samples,
        "valid_mask": torch.cat([item["valid_mask"] for item in diagnostics], dim=0),
        "effective_clearance_m": torch.cat(
            [item["effective_clearance_m"] for item in diagnostics], dim=0
        ),
        "interval_deficit_m": torch.cat(
            [item["interval_deficit_m"] for item in diagnostics], dim=0
        ),
    }
    return (loss, combined) if return_diagnostics else loss


def compute_absolute_clearance_losses(
    pred_wpt_phys: torch.Tensor,
    *,
    static_obstacle_lines_phys: torch.Tensor,
    static_obstacle_mask: torch.Tensor,
    dynamic_obstacle_anchor_positions: torch.Tensor,
    dynamic_obstacle_future_positions: torch.Tensor,
    dynamic_obstacle_dimensions: torch.Tensor,
    dynamic_obstacle_mask: torch.Tensor,
    **kwargs,
):
    """Compute independent land/ship losses and diagnostics for the trainer."""
    land_loss, land_diag = compute_absolute_land_clearance_loss(
        pred_wpt_phys,
        static_obstacle_lines_phys,
        static_obstacle_mask,
        return_diagnostics=True,
        **{key: value for key, value in kwargs.items() if key in {
            "anchor_position", "ego_length_m", "ego_width_m", "ego_radius_m",
            "land_clearance_m", "land_clearance_factor", "static_obstacle_point_mask", "future_position_mask",
            "normalization_m", "geometry_batch_chunk_size",
        }},
    )
    ship_loss, ship_diag = compute_absolute_ship_clearance_loss(
        pred_wpt_phys,
        dynamic_obstacle_anchor_positions,
        dynamic_obstacle_future_positions,
        dynamic_obstacle_dimensions,
        dynamic_obstacle_mask,
        return_diagnostics=True,
        **{key: value for key, value in kwargs.items() if key in {
            "ego_anchor_position", "dynamic_obstacle_anchor_mask", "dynamic_obstacle_future_mask",
            "ego_length_m", "ego_width_m", "ego_radius_m", "ship_clearance_m", "ship_clearance_factor",
            "normalization_m", "future_position_mask", "geometry_batch_chunk_size",
        }},
    )
    return {
        "land": land_loss,
        "ship": ship_loss,
        "land_max_deficit_m": land_diag["max_deficit_m"],
        "ship_max_deficit_m": ship_diag["max_deficit_m"],
        "land_valid_sample_mask": land_diag["valid_sample_mask"],
        "ship_valid_sample_mask": ship_diag["valid_sample_mask"],
        "land_diagnostics": land_diag,
        "ship_diagnostics": ship_diag,
    }


# Short aliases keep the physical supervision API discoverable for callers
# that do not need the ``compute_`` prefix.  The implementations and
# normalization semantics remain identical.
absolute_land_clearance_loss = compute_absolute_land_clearance_loss
absolute_ship_clearance_loss = compute_absolute_ship_clearance_loss
absolute_hull_clearance_losses = compute_absolute_clearance_losses


__all__ = [
    "CLEARANCE_NORMALIZATION_M",
    "conservative_circle_radius",
    "compute_absolute_clearance_losses",
    "compute_absolute_land_clearance_loss",
    "compute_absolute_ship_clearance_loss",
    "absolute_land_clearance_loss",
    "absolute_ship_clearance_loss",
    "absolute_hull_clearance_losses",
    "compute_ic_rcdl_obstacle_loss",
    "physical_waypoint_loss",
    "polygon_clearance",
]
