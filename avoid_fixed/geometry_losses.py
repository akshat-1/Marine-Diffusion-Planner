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


__all__ = [
    "physical_waypoint_loss",
    "polygon_clearance",
    "compute_ic_rcdl_obstacle_loss",
]
