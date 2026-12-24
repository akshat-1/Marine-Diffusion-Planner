#!/usr/bin/env python3
"""Full-resolution raster geometry for avoid_fixed trajectory rewards.

The encoder's capped, resampled map tensor is deliberately not used here.
Dataloader workers build fixed-anchor local fields from every available land
polygon.  The resulting signed-distance and free-space cost-to-go grids are
small, fixed-shape tensors that can be queried efficiently on the accelerator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Iterable, Optional, Sequence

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
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


DEFAULT_CELL_SIZE_M = 50.0
DEFAULT_HALF_EXTENT_M = 10_000.0
DEFAULT_SEGMENT_SAMPLE_SPACING_M = 25.0


@dataclass(frozen=True)
class RasterFieldSpec:
    """Definition of a square, cell-centred local raster."""

    cell_size_m: float = DEFAULT_CELL_SIZE_M
    half_extent_m: float = DEFAULT_HALF_EXTENT_M

    def __post_init__(self) -> None:
        cell = float(self.cell_size_m)
        extent = float(self.half_extent_m)
        if not math.isfinite(cell) or cell <= 0.0:
            raise ValueError("cell_size_m must be finite and positive")
        if not math.isfinite(extent) or extent <= 0.0:
            raise ValueError("half_extent_m must be finite and positive")
        cells_from_center = extent / cell
        if not math.isclose(cells_from_center, round(cells_from_center), abs_tol=1e-9):
            raise ValueError("half_extent_m must be an integer multiple of cell_size_m")

    @property
    def size(self) -> int:
        return 2 * int(round(self.half_extent_m / self.cell_size_m)) + 1

    @property
    def origin_xy(self) -> tuple[float, float]:
        return -float(self.half_extent_m), -float(self.half_extent_m)

    @property
    def coordinates(self) -> np.ndarray:
        return np.linspace(
            -float(self.half_extent_m),
            float(self.half_extent_m),
            self.size,
            dtype=np.float64,
        )


def _finite_vertices(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        vertices = value
    else:
        try:
            import torch

            vertices = value.detach().cpu().numpy() if torch.is_tensor(value) else None
        except ImportError:
            vertices = None
    if vertices is None:
        candidate = getattr(value, "vertices", None)
        if callable(candidate):
            candidate = candidate()
        if candidate is None:
            getter = getattr(value, "get_vertices", None)
            candidate = getter() if callable(getter) else None
        if candidate is None:
            return None
        vertices = candidate
    try:
        vertices = np.asarray(vertices, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if vertices.ndim != 2 or vertices.shape[1] < 2:
        return None
    vertices = vertices[:, :2]
    vertices = vertices[np.isfinite(vertices).all(axis=1)]
    return vertices if len(vertices) >= 3 else None


def _polygon_parts(geometry: Any) -> Iterable[Any]:
    """Yield valid Shapely polygon components without discarding holes."""
    if geometry is None or getattr(geometry, "is_empty", True):
        return
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    try:
        from shapely.validation import make_valid
    except ImportError:  # pragma: no cover, old Shapely fallback
        make_valid = None

    if isinstance(geometry, Polygon):
        if geometry.is_valid:
            yield geometry
        else:
            repaired = make_valid(geometry) if make_valid is not None else geometry.buffer(0)
            yield from _polygon_parts(repaired)
        return
    for component in getattr(geometry, "geoms", ()) or ():
        yield from _polygon_parts(component)


def geometry_from_static_obstacles(static_obstacles: Sequence[Any] | None):
    """Return a repaired union of all full-resolution static land polygons."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polygons = []
    for obstacle in static_obstacles or ():
        shape = getattr(obstacle, "obstacle_shape", obstacle)
        try:
            geometry = getattr(shape, "shapely_object", shape)
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            geometry = None
        parts = list(_polygon_parts(geometry))
        if not parts:
            vertices = _finite_vertices(shape)
            if vertices is not None:
                try:
                    parts = list(_polygon_parts(Polygon(vertices)))
                except (TypeError, ValueError, OverflowError):
                    parts = []
        polygons.extend(parts)
    if not polygons:
        return None
    geometry = unary_union(polygons)
    return None if geometry.is_empty else geometry


def localize_geometry(geometry: Any, anchor_xy: Sequence[float], anchor_heading: float):
    """Translate/rotate world geometry into the dataset's fixed-anchor frame."""
    if geometry is None:
        return None
    from shapely import affinity

    anchor = np.asarray(anchor_xy, dtype=np.float64)
    if anchor.shape != (2,) or not np.all(np.isfinite(anchor)):
        raise ValueError("anchor_xy must be a finite 2-D position")
    heading = float(anchor_heading)
    if not math.isfinite(heading):
        raise ValueError("anchor_heading must be finite")
    shifted = affinity.translate(geometry, xoff=-float(anchor[0]), yoff=-float(anchor[1]))
    return affinity.rotate(shifted, -math.degrees(heading), origin=(0.0, 0.0), use_radians=False)


def conservative_hull_radius(ego_length_m: float, ego_width_m: float, margin_m: float) -> float:
    """Conservative circular hull footprint plus an explicit water margin."""
    length = float(ego_length_m)
    width = float(ego_width_m)
    margin = float(margin_m)
    if any(not math.isfinite(value) or value < 0.0 for value in (length, width, margin)):
        raise ValueError("ego dimensions and land margin must be finite and non-negative")
    # Requested cheap conservative footprint: half the larger hull dimension.
    return 0.5 * max(length, width) + margin


def buffer_land_for_hull(
    land_geometry: Any,
    ego_length_m: float,
    ego_width_m: float,
    margin_m: float = 0.0,
):
    """Expand full-resolution land by the conservative reward-time footprint."""
    radius = conservative_hull_radius(ego_length_m, ego_width_m, margin_m)
    if land_geometry is None or getattr(land_geometry, "is_empty", True):
        return None
    forbidden = land_geometry.buffer(radius, join_style=2)
    return None if forbidden.is_empty else forbidden


def point_clear_of_forbidden_land(forbidden_land: Any, position: Sequence[float]) -> bool:
    """Return whether a finite center point is strictly outside forbidden land."""
    from shapely.geometry import Point

    coordinates = np.asarray(position, dtype=np.float64)
    if coordinates.shape != (2,) or not np.all(np.isfinite(coordinates)):
        return False
    if forbidden_land is None or getattr(forbidden_land, "is_empty", True):
        return True
    return not forbidden_land.intersects(Point(float(coordinates[0]), float(coordinates[1])))


def transition_clear_of_forbidden_land(
    forbidden_land: Any,
    start_xy: Sequence[float],
    end_xy: Sequence[float],
) -> bool:
    """Continuously validate a complete centerline segment.

    Boundary contact is unsafe. Unlike sampled point checks, this predicate
    cannot skip a thin island or cross land between integration frames.
    """
    from shapely.geometry import LineString

    start = np.asarray(start_xy, dtype=np.float64)
    end = np.asarray(end_xy, dtype=np.float64)
    if (start.shape != (2,) or end.shape != (2,) or
            not np.all(np.isfinite(start)) or not np.all(np.isfinite(end))):
        return False
    if forbidden_land is None or getattr(forbidden_land, "is_empty", True):
        return True
    segment = LineString((start.tolist(), end.tolist()))
    return not forbidden_land.intersects(segment)


def _rasterize_land(geometry: Any, spec: RasterFieldSpec) -> np.ndarray:
    """Conservatively rasterize land while preserving polygon topology."""
    size = spec.size
    if geometry is None or getattr(geometry, "is_empty", True):
        return np.zeros((size, size), dtype=bool)

    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    # rasterio rows run from north to south. Flip once so array row increases
    # with local y, matching grid_sample and the public origin convention.
    cell = float(spec.cell_size_m)
    extent = float(spec.half_extent_m)
    transform = from_origin(
        -extent - 0.5 * cell,
        extent + 0.5 * cell,
        cell,
        cell,
    )
    mask_north_first = rasterize(
        [(geometry, 1)],
        out_shape=(size, size),
        transform=transform,
        fill=0,
        # A touched cell is forbidden. This avoids missing a thin coastline or
        # a barrier passing between two grid centres.
        all_touched=True,
        dtype=np.uint8,
    )
    return np.flipud(mask_north_first).astype(bool, copy=False)


def signed_distance_field(land_mask: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Return positive water clearance and negative land penetration in metres."""
    land = np.asarray(land_mask, dtype=bool)
    if land.ndim != 2:
        raise ValueError("land_mask must be a 2-D array")
    cell = float(cell_size_m)
    if not math.isfinite(cell) or cell <= 0.0:
        raise ValueError("cell_size_m must be finite and positive")
    # EDT measures centre-to-centre distance to the nearest opposite cell. A
    # half-cell correction approximates distance to their shared boundary and
    # keeps the sign conservative on both sides.
    water_distance = np.maximum(
        ndimage.distance_transform_edt(~land, sampling=cell) - 0.5 * cell, 0.0
    )
    land_distance = np.maximum(
        ndimage.distance_transform_edt(land, sampling=cell) - 0.5 * cell, 0.0
    )
    signed = water_distance
    signed[land] = -np.maximum(land_distance[land], 0.5 * cell)
    return signed.astype(np.float32)


def _grid_adjacency(free_mask: np.ndarray, cell_size_m: float):
    """Build an 8-neighbour sparse graph with diagonal corner cutting disabled."""
    free = np.asarray(free_mask, dtype=bool)
    height, width = free.shape
    node_id = np.arange(height * width, dtype=np.int32).reshape(height, width)
    row_parts = []
    col_parts = []
    weight_parts = []
    moves = (
        (0, 1, float(cell_size_m)),
        (1, 0, float(cell_size_m)),
        (1, 1, float(cell_size_m) * math.sqrt(2.0)),
        (1, -1, float(cell_size_m) * math.sqrt(2.0)),
    )
    for dy, dx, cost in moves:
        source_rows = np.arange(0, height - dy, dtype=np.int32)
        source_cols = (
            np.arange(0, width - dx, dtype=np.int32)
            if dx > 0
            else np.arange(-dx, width, dtype=np.int32)
        )
        source_y, source_x = np.ix_(source_rows, source_cols)
        target_y = source_y + dy
        target_x = source_x + dx
        valid = free[source_y, source_x] & free[target_y, target_x]
        if dy and dx:
            # A diagonal transition is legal only when both adjacent cardinal
            # cells are water. This prevents paths leaking through land corners.
            valid &= free[target_y, source_x] & free[source_y, target_x]
        sources = node_id[source_y, source_x][valid]
        targets = node_id[target_y, target_x][valid]
        if sources.size == 0:
            continue
        weights = np.full(sources.shape, cost, dtype=np.float32)
        row_parts.extend((sources, targets))
        col_parts.extend((targets, sources))
        weight_parts.extend((weights, weights))
    if not row_parts:
        return coo_matrix((height * width, height * width), dtype=np.float32).tocsr()
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    weights = np.concatenate(weight_parts)
    return coo_matrix(
        (weights, (rows, cols)),
        shape=(height * width, height * width),
        dtype=np.float32,
    ).tocsr()


def _nearest_free_cell(free_mask: np.ndarray, row: int, col: int) -> Optional[tuple[int, int]]:
    height, width = free_mask.shape
    row = int(np.clip(row, 0, height - 1))
    col = int(np.clip(col, 0, width - 1))
    if free_mask[row, col]:
        return row, col
    free_rows, free_cols = np.nonzero(free_mask)
    if free_rows.size == 0:
        return None
    distances_sq = (free_rows - row) ** 2 + (free_cols - col) ** 2
    index = int(np.argmin(distances_sq))
    return int(free_rows[index]), int(free_cols[index])


def geodesic_cost_to_goal(
    land_mask: np.ndarray,
    goal_xy: Sequence[float],
    spec: RasterFieldSpec,
) -> tuple[np.ndarray, bool]:
    """Compute grid-Dijkstra free-space distance to the goal in metres.

    Infinite/unreachable cells are returned as NaN. ``goal_valid`` is false
    when the true goal lies outside this fixed field or no water cell exists.
    """
    land = np.asarray(land_mask, dtype=bool)
    if land.shape != (spec.size, spec.size):
        raise ValueError("land_mask shape does not match RasterFieldSpec")
    goal = np.asarray(goal_xy, dtype=np.float64)
    if goal.shape != (2,) or not np.all(np.isfinite(goal)):
        raise ValueError("goal_xy must be a finite 2-D position")
    extent = float(spec.half_extent_m)
    goal_in_bounds = bool(np.all(np.abs(goal) <= extent))
    if not goal_in_bounds:
        return np.full(land.shape, np.nan, dtype=np.float32), False

    cell = float(spec.cell_size_m)
    col = int(round((float(goal[0]) + extent) / cell))
    row = int(round((float(goal[1]) + extent) / cell))
    free = ~land
    source = _nearest_free_cell(free, row, col)
    if source is None:
        return np.full(land.shape, np.nan, dtype=np.float32), False

    graph = _grid_adjacency(free, cell)
    source_index = source[0] * spec.size + source[1]
    distances = dijkstra(
        graph,
        directed=False,
        indices=source_index,
        return_predecessors=False,
    ).reshape(land.shape)
    distances[~np.isfinite(distances)] = np.nan
    distances[land] = np.nan
    return distances.astype(np.float32), True


def build_navigation_rasters(
    static_obstacles: Sequence[Any] | None,
    anchor_xy: Sequence[float],
    anchor_heading: float,
    goal_xy_local: Sequence[float],
    ego_length_m: float,
    ego_width_m: float,
    *,
    cell_size_m: float = DEFAULT_CELL_SIZE_M,
    half_extent_m: float = DEFAULT_HALF_EXTENT_M,
    land_margin_m: float = 0.0,
    compute_geodesic: bool = True,
) -> dict[str, np.ndarray | np.float32 | np.bool_]:
    """Build buffered-land SDF and geodesic fields from full-resolution geometry."""
    from shapely.geometry import box

    spec = RasterFieldSpec(cell_size_m=cell_size_m, half_extent_m=half_extent_m)
    world_land = geometry_from_static_obstacles(static_obstacles)
    local_land = localize_geometry(world_land, anchor_xy, anchor_heading)
    footprint_radius = conservative_hull_radius(ego_length_m, ego_width_m, land_margin_m)
    forbidden = buffer_land_for_hull(
        local_land, ego_length_m, ego_width_m, land_margin_m
    )

    extent = float(spec.half_extent_m)
    raster_bounds = box(-extent, -extent, extent, extent)
    clipped = None
    if forbidden is not None:
        clipped = forbidden.intersection(raster_bounds)
        if clipped.is_empty:
            clipped = None
    land_mask = _rasterize_land(clipped, spec)
    sdf = signed_distance_field(land_mask, spec.cell_size_m)
    if compute_geodesic:
        geodesic, goal_valid = geodesic_cost_to_goal(land_mask, goal_xy_local, spec)
    else:
        geodesic = np.full(land_mask.shape, np.nan, dtype=np.float32)
        goal_valid = False

    origin = np.asarray(spec.origin_xy, dtype=np.float32)
    return {
        "land_sdf": sdf,
        "land_mask": land_mask,
        "geodesic": geodesic,
        "origin_xy": origin,
        "cell_size_m": np.float32(spec.cell_size_m),
        "half_extent_m": np.float32(spec.half_extent_m),
        "goal_valid": np.bool_(goal_valid),
        "footprint_radius_m": np.float32(footprint_radius),
    }


__all__ = [
    "DEFAULT_CELL_SIZE_M",
    "DEFAULT_HALF_EXTENT_M",
    "DEFAULT_SEGMENT_SAMPLE_SPACING_M",
    "RasterFieldSpec",
    "buffer_land_for_hull",
    "build_navigation_rasters",
    "conservative_hull_radius",
    "geodesic_cost_to_goal",
    "geometry_from_static_obstacles",
    "localize_geometry",
    "point_clear_of_forbidden_land",
    "signed_distance_field",
    "transition_clear_of_forbidden_land",
]
