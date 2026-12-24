"""Land checks that fail closed: count shapely errors and fall back to the land's raw outline.

Shapely / GEOS can raise on bad coastline polygons (self-intersections, precision problems).  The land checks used to
skip the land part on such an error: land vanished from the clearance raster and contacts went uncounted, and nobody
knew how often.  Callers now do two things on an error:

* ``note(site, exc)`` counts it per call site and prints the first few (and every 1000th) to stderr, so the rate
  shows up in job logs.  ``counts()`` / ``total()`` read the counters of the current process.
* they evaluate the land from its raw outline instead: even-odd point-in-polygon, point-to-segment distance and
  segment crossing in numpy (``outline_distance``, ``outline_intersects``), or GDAL rasterisation of the rings
  (``buffer_rule.land_clearance_raster``).  None of these uses a GEOS overlay, so they work on invalid polygons.

Shapely repairs (``make_valid`` / ``buffer(0)``) are not used as the fallback: on large self-intersecting coastline
polygons they are unbounded in cost and cannot be interrupted (see ``preparedataset.py`` and ``stress_geometry.py``).
If even the raw outline cannot be read, the callers treat the land as hit (fail closed).
"""
from __future__ import annotations

import collections
import math
import sys

import numpy as np

COUNTS: collections.Counter = collections.Counter()
PRINT_FIRST = 5
PRINT_EVERY = 1000


def note(site: str, exc: BaseException) -> None:
    """Count a geometry error at ``site``; print the first PRINT_FIRST and then every PRINT_EVERY-th."""
    COUNTS[site] += 1
    n = COUNTS[site]
    if n <= PRINT_FIRST or n % PRINT_EVERY == 0:
        print(f"⚠️ geometry error #{n} at {site}: {type(exc).__name__}: {exc} (handled by the raw-outline fallback)",
              file=sys.stderr, flush=True)


def counts() -> dict:
    return dict(COUNTS)


def total() -> int:
    return int(sum(COUNTS.values()))


def reset() -> None:
    COUNTS.clear()


def polygon_rings(geom) -> list:
    """``[[exterior, *holes], ...]``: one entry per polygon in ``geom`` (Polygon, Multi*, GeometryCollection), each
    ring a float64 [K, 2] array, read without any validity check.  Rings with fewer than 4 points or non-finite
    coordinates are dropped.  Raises if the coordinates cannot be read at all (callers then fail closed)."""
    out = []
    stack = [geom]
    while stack:
        g = stack.pop()
        if g is None or getattr(g, "is_empty", False):
            continue
        kind = getattr(g, "geom_type", "")
        if kind == "Polygon":
            rings = [np.asarray(g.exterior.coords, dtype=np.float64)[:, :2]]
            rings += [np.asarray(r.coords, dtype=np.float64)[:, :2] for r in g.interiors]
            rings = [_closed(r) for r in rings if len(r) >= 3 and np.isfinite(r).all()]
            rings = [r for r in rings if len(r) >= 4]
            if rings:
                out.append(rings)
        elif hasattr(g, "geoms"):
            stack.extend(reversed(list(g.geoms)))
        elif kind in ("Point", "LineString", "LinearRing"):
            continue                                   # no area (e.g. a degenerate member of a collection)
        else:
            raise TypeError(f"no polygon outline in a {kind or type(g).__name__}")
    return out


def _closed(r: np.ndarray) -> np.ndarray:
    return r if np.array_equal(r[0], r[-1]) else np.vstack([r, r[:1]])


def _inside_even_odd(rings, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Even-odd rule over all rings of one polygon for points (x, y) [P]: True inside (holes excluded)."""
    inside = np.zeros(np.shape(x), dtype=bool)
    for r in rings:
        x0, y0, x1, y1 = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        straddle = (y0[None, :] > y[:, None]) != (y1[None, :] > y[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0[None, :] + (y[:, None] - y0[None, :]) * (x1 - x0)[None, :] / (y1 - y0)[None, :]
        inside ^= (np.count_nonzero(straddle & (x[:, None] < xc), axis=1) % 2).astype(bool)
    return inside


def _segment_distance(r: np.ndarray, x: float, y: float) -> float:
    a, b = r[:-1], r[1:]
    ab = b - a
    ap = np.array([x, y]) - a
    den = (ab * ab).sum(axis=1)
    t = np.clip(np.divide((ap * ab).sum(axis=1), den, out=np.zeros_like(den), where=den > 0), 0.0, 1.0)
    d = a + t[:, None] * ab - np.array([x, y])
    return float(np.sqrt((d * d).sum(axis=1)).min())


def outline_distance(geom, x: float, y: float) -> float:
    """Distance (m) from (x, y) to the land in ``geom``; 0 inside it.  inf when geom holds no polygon."""
    best = math.inf
    px, py = np.array([float(x)]), np.array([float(y)])
    for rings in polygon_rings(geom):
        if _inside_even_odd(rings, px, py)[0]:
            return 0.0
        best = min(best, min(_segment_distance(r, x, y) for r in rings))
    return best


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _on_segment(p, q, r):
    """r lies in the bounding box of segment p-q (used for collinear cases)."""
    return ((np.minimum(p[..., 0], q[..., 0]) <= r[..., 0]) & (r[..., 0] <= np.maximum(p[..., 0], q[..., 0]))
            & (np.minimum(p[..., 1], q[..., 1]) <= r[..., 1]) & (r[..., 1] <= np.maximum(p[..., 1], q[..., 1])))


def _segments_cross(p1, p2, q1, q2) -> np.ndarray:
    """Segments p1-p2 [E, 1, 2] against q1-q2 [1, M, 2]: [E, M] True where they intersect or touch."""
    o1, o2 = np.sign(_cross(p1, p2, q1)), np.sign(_cross(p1, p2, q2))
    o3, o4 = np.sign(_cross(q1, q2, p1)), np.sign(_cross(q1, q2, p2))
    hit = (o1 != o2) & (o3 != o4)
    hit |= (o1 == 0) & _on_segment(p1, p2, q1)
    hit |= (o2 == 0) & _on_segment(p1, p2, q2)
    hit |= (o3 == 0) & _on_segment(q1, q2, p1)
    hit |= (o4 == 0) & _on_segment(q1, q2, p2)
    return hit


def outline_intersects(geom, poly_xy) -> bool:
    """Does the polygon ``poly_xy`` [K, 2] (e.g. a ship hull) touch the land in ``geom``?  True when a hull vertex
    lies in the land, a land vertex lies in the hull, or a hull edge meets a land edge."""
    hull = _closed(np.asarray(poly_xy, dtype=np.float64)[:, :2])
    hx0, hy0 = hull[:, 0].min(), hull[:, 1].min()
    hx1, hy1 = hull[:, 0].max(), hull[:, 1].max()
    for rings in polygon_rings(geom):
        if _inside_even_odd(rings, hull[:-1, 0], hull[:-1, 1]).any():
            return True
        for r in rings:
            near = ((r[:, 0] >= hx0) & (r[:, 0] <= hx1) & (r[:, 1] >= hy0) & (r[:, 1] <= hy1))
            if near.any() and _inside_even_odd([hull], r[near, 0], r[near, 1]).any():
                return True
            if _segments_cross(hull[:-1, None, :], hull[1:, None, :], r[None, :-1, :], r[None, 1:, :]).any():
                return True
    return False


__all__ = ["note", "counts", "total", "reset", "polygon_rings", "outline_distance", "outline_intersects"]
