"""Land-avoidance buffer rule (user decision 2026-12-11) and the raw-land clearance raster used by the barrier loss.

Required clearance, measured from the HULL EDGE (hull = circle of radius r = L~/2 around the AIS position):

    L~ = L        if MIN_PLAUSIBLE_L <= L <= MAX_PLAUSIBLE_L   (AIS length; ~10 % of AIS lengths are ~1 m garbage)
         DEFAULT_L otherwise
    B_k = max(k * L~, FLOOR_M)         k = 4 (open / coastal transit), k = 2 (port / narrow-channel fallback)

A path P is compliant at tier k when  min_{p in P} d(p) - r >= B_k,  d = distance from p to land.
Tier choice ("feasibility cascade"): tier 4 when the start (and, for planned paths, a route) satisfies B_4,
else tier 2 when it satisfies B_2, else tier 0 = infeasible (no safety terms).  We have no port polygons,
so "near a port / in a narrow channel" is defined by the start already being inside the 4L zone.

Extensions (user decision 2026-12-13, data audit):
  * confined tier k = 1: B_1 = max(L~, CONF_FLOOR_M = 30 m) for ships already inside the 2L zone (channels, inner
    harbours; 51.5k moving training windows had a median clearance of 17 m and were "infeasible" before).
    Cascade 4 -> 2 -> 1 -> 0; tier 0 now only means "starts closer than max(L~, 30 m)" (moored / map errors).
  * approach corridor for goals INSIDE the buffer (21k real detours): the required clearance tapers linearly from
    the tier buffer B, at distance >= T = max(2 B, 200 m) from the goal, down to the goal's own clearance at the
    goal (never below 0).  Far from the goal the full rule holds; the destination itself stays reachable.
"""
from __future__ import annotations

import math

import numpy as np

MIN_PLAUSIBLE_L = 10.0
MAX_PLAUSIBLE_L = 450.0
DEFAULT_L = 50.0
FLOOR_M = 100.0
K_OPEN = 4.0
K_PORT = 2.0
K_CONF = 1.0
CONF_FLOOR_M = 30.0
CORRIDOR_TAPER_B = 2.0
CORRIDOR_TAPER_MIN_M = 200.0
TIERS = (K_OPEN, K_PORT, K_CONF)


def effective_length(length_m):
    """Sanitised hull length (numpy array, torch tensor or float)."""
    try:
        import torch
        if isinstance(length_m, torch.Tensor):
            ok = (length_m >= MIN_PLAUSIBLE_L) & (length_m <= MAX_PLAUSIBLE_L) & torch.isfinite(length_m)
            return torch.where(ok, length_m, torch.full_like(length_m, DEFAULT_L))
    except ImportError:            # pragma: no cover
        pass
    arr = np.asarray(length_m, dtype=np.float64)
    out = np.where(np.isfinite(arr) & (arr >= MIN_PLAUSIBLE_L) & (arr <= MAX_PLAUSIBLE_L), arr, DEFAULT_L)
    return float(out) if out.ndim == 0 else out


def effective_width(width_m, length_eff):
    """Sanitised beam: implausible values (or wider than the length) -> L~/6."""
    w = float(width_m) if width_m is not None else float("nan")
    if not math.isfinite(w) or w < 2.0 or w > min(float(length_eff), 80.0):
        return float(length_eff) / 6.0
    return w


def hull_radius(length_eff):
    return 0.5 * length_eff


def required_buffer(length_eff, k=K_OPEN):
    """B_k = max(k * L~, floor) with floor FLOOR_M for k >= 2 and CONF_FLOOR_M for the confined tier k = 1."""
    floor = FLOOR_M if k >= K_PORT else CONF_FLOOR_M
    try:
        import torch
        if isinstance(length_eff, torch.Tensor):
            return torch.clamp(k * length_eff, min=floor)
    except ImportError:            # pragma: no cover
        pass
    out = np.maximum(k * np.asarray(length_eff, dtype=np.float64), floor)
    return float(out) if out.ndim == 0 else out


def tier_from_start_clearance(start_land_distance_m, length_eff):
    """4 / 2 / 1 / 0 from the start's distance to land (centre point).  Works on floats / numpy / torch."""
    r = hull_radius(length_eff)
    c = start_land_distance_m - r
    b4, b2 = required_buffer(length_eff, K_OPEN), required_buffer(length_eff, K_PORT)
    b1 = required_buffer(length_eff, K_CONF)
    try:
        import torch
        if isinstance(c, torch.Tensor):
            return torch.where(c >= b4, torch.full_like(c, K_OPEN), torch.where(
                c >= b2, torch.full_like(c, K_PORT), torch.where(c >= b1, torch.full_like(c, K_CONF), torch.zeros_like(c))))
    except ImportError:            # pragma: no cover
        pass
    return np.where(c >= b4, K_OPEN, np.where(c >= b2, K_PORT, np.where(c >= b1, K_CONF, 0.0)))


def tier_buffer(length_eff, tier):
    """Required clearance B for a tier value (4 / 2 / 1; 0 -> 0).  torch / numpy / float."""
    b4, b2 = required_buffer(length_eff, K_OPEN), required_buffer(length_eff, K_PORT)
    b1 = required_buffer(length_eff, K_CONF)
    try:
        import torch
        if isinstance(tier, torch.Tensor) or isinstance(length_eff, torch.Tensor):
            tier = torch.as_tensor(tier, dtype=torch.float32, device=b4.device if isinstance(b4, torch.Tensor) else None)
            return torch.where(tier >= K_OPEN, b4, torch.where(tier >= K_PORT, b2, torch.where(
                tier >= K_CONF, b1, torch.zeros_like(torch.as_tensor(b4, dtype=torch.float32)))))
    except ImportError:            # pragma: no cover
        pass
    t = np.asarray(tier, dtype=np.float64)
    out = np.where(t >= K_OPEN, b4, np.where(t >= K_PORT, b2, np.where(t >= K_CONF, b1, 0.0)))
    return float(out) if out.ndim == 0 else out


def corridor_required(dist_to_goal, buffer_m, goal_clearance_m):
    """Required hull-edge clearance at points dist_to_goal (m) from the goal: B far from the goal, tapering linearly
    over T = max(2 B, 200 m) to max(goal clearance, 0) at the goal when the goal itself lies inside the buffer.
    Shapes broadcast (e.g. [B, N] distances with [B, 1] buffer / goal clearance).  torch or numpy."""
    try:
        import torch
        if isinstance(dist_to_goal, torch.Tensor):
            B = torch.as_tensor(buffer_m, dtype=dist_to_goal.dtype, device=dist_to_goal.device)
            gc = torch.as_tensor(goal_clearance_m, dtype=dist_to_goal.dtype, device=dist_to_goal.device)
            T = torch.clamp(CORRIDOR_TAPER_B * B, min=CORRIDOR_TAPER_MIN_M)
            # gc >= B (incl. inf = "no corridor") -> B: keeps BOTH torch.where branches finite; an inf here gave
            # inf - inf = NaN in the unselected branch, and 0 * NaN = NaN gradients (midv5 smoke, 2026-12-14)
            g0 = torch.clamp(torch.minimum(gc, B), min=0.0)
            req = g0 + (B - g0) * torch.clamp(dist_to_goal / T, 0.0, 1.0)
            return torch.where(gc < B, torch.minimum(req, B), B.expand_as(req))
    except ImportError:            # pragma: no cover
        pass
    d = np.asarray(dist_to_goal, dtype=np.float64)
    B = np.asarray(buffer_m, dtype=np.float64)
    gc = np.asarray(goal_clearance_m, dtype=np.float64)
    T = np.maximum(CORRIDOR_TAPER_B * B, CORRIDOR_TAPER_MIN_M)
    g0 = np.maximum(gc, 0.0)
    req = g0 + (B - g0) * np.clip(d / T, 0.0, 1.0)
    return np.where(gc < B, np.minimum(req, B), np.broadcast_to(B, req.shape))


# ------------------------------------------------------------------------------------------- raw-land raster
def land_clearance_raster(static_obstacles, anchor_xy, anchor_heading, *, cell_size_m=25.0, half_extent_m=3000.0,
                          visible_radius_m=None):
    """Signed distance (m, + in water, - in land) to RAW land in the dataset's fixed-anchor ego frame.

    Row index increases with local y, column with local x, origin (-half, -half) at cell centre (0, 0): the same
    convention as maritime_raster / reward_fn._sample_raster_bilinear.  ``visible_radius_m`` keeps only land within
    that distance of the ego (= what the map encoder can see), so the loss never asks the model to avoid land it is
    not shown.  Returns float16 [S, S] (S = 2 * half / cell + 1).

    A land part whose shapely repair or clipping raises is not dropped: the error is counted (``geom_guard``) and the
    part's raw outline is rasterised instead, with the visible radius applied per cell (see ``_raw_outline_land``)."""
    from shapely import affinity
    from shapely.geometry import Point, box

    from . import geom_guard
    from .maritime_raster import RasterFieldSpec, _polygon_parts, signed_distance_field
    spec = RasterFieldSpec(cell_size_m=cell_size_m, half_extent_m=half_extent_m)
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    reach = half_extent_m * math.sqrt(2.0) + cell_size_m
    world_box = box(ax - reach, ay - reach, ax + reach, ay + reach)
    vis = Point(0.0, 0.0).buffer(float(visible_radius_m), 64) if visible_radius_m else None
    shapes, raw = [], []
    for ob in static_obstacles or ():
        shape = getattr(ob, "obstacle_shape", ob)
        geom = getattr(shape, "shapely_object", shape)
        try:
            parts = list(_polygon_parts(geom))           # make_valid on invalid polygons
        except Exception as exc:
            geom_guard.note("buffer_rule.land_clearance_raster.repair", exc)
            raw.append(geom)
            continue
        for part in parts:
            try:
                if not part.intersects(world_box):
                    continue
                local = affinity.rotate(affinity.translate(part.intersection(world_box), -ax, -ay),
                                        -math.degrees(float(anchor_heading)), origin=(0.0, 0.0))
                if vis is not None:
                    local = local.intersection(vis)
                if not local.is_empty:
                    shapes.append((local, 1))
            except Exception as exc:
                geom_guard.note("buffer_rule.land_clearance_raster.clip", exc)
                raw.append(part)
    size = spec.size
    cell, extent = float(spec.cell_size_m), float(spec.half_extent_m)
    land = None
    if shapes:
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        mask = rasterize(shapes, out_shape=(size, size),
                         transform=from_origin(-extent - 0.5 * cell, extent + 0.5 * cell, cell, cell),
                         fill=0, all_touched=True, dtype=np.uint8)
        land = np.flipud(mask).astype(bool)
    if raw:
        extra = _raw_outline_land(raw, ax, ay, float(anchor_heading), size, cell, extent, visible_radius_m)
        land = extra if land is None else (land | extra)
    if land is None or not land.any():
        sdf = np.full((size, size), 1.0e4, dtype=np.float32)
    else:
        sdf = signed_distance_field(land, cell)
    return np.clip(sdf, -6.0e4, 6.0e4).astype(np.float16)


def _raw_outline_land(geoms, ax, ay, heading, size, cell, extent, visible_radius_m):
    """Land mask [S, S] (rows = local y) from the raw rings of ``geoms``: rotated into the ego frame with numpy and
    rasterised by GDAL (even-odd fill), so no GEOS overlay is needed.  With ``visible_radius_m`` only cells whose
    centre lies within radius + half a cell diagonal are kept (the main path clips to the radius before rasterising
    with all_touched, which marks the same boundary cells).  A part whose outline cannot be read at all marks the
    whole visible area as land (fail closed) and is counted."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    from . import geom_guard
    c, s = math.cos(heading), math.sin(heading)
    feats, unreadable = [], False
    for g in geoms:
        try:
            polys = geom_guard.polygon_rings(g)
        except Exception as exc:
            geom_guard.note("buffer_rule.land_clearance_raster.unreadable", exc)
            unreadable = True
            continue
        for rings in polys:
            local = []
            for r in rings:
                dx, dy = r[:, 0] - ax, r[:, 1] - ay
                local.append(np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1).tolist())
            feats.append(({"type": "Polygon", "coordinates": local}, 1))
    land = np.zeros((size, size), dtype=bool)
    if feats:
        mask = rasterize(feats, out_shape=(size, size),
                         transform=from_origin(-extent - 0.5 * cell, extent + 0.5 * cell, cell, cell),
                         fill=0, all_touched=True, dtype=np.uint8)
        land = np.flipud(mask).astype(bool)
    if unreadable:
        land[:] = True
    if visible_radius_m:
        centres = np.arange(size, dtype=np.float64) * cell - extent
        land &= np.hypot(centres[None, :], centres[:, None]) <= float(visible_radius_m) + 0.5 * math.sqrt(2.0) * cell
    return land


def sample_clearance(sdf, points_xy, half_extent_m, cell_size_m):
    """Bilinear d(p) for torch points [B, N, 2] on sdf [B, S, S] (float).  Out-of-raster points get the border value."""
    import torch
    import torch.nn.functional as F
    size = sdf.shape[-1]
    idx = (points_xy + half_extent_m) / cell_size_m                     # continuous cell index
    grid = 2.0 * idx / float(size - 1) - 1.0                             # align_corners=True
    out = F.grid_sample(sdf[:, None].float(), grid[:, :, None, :].float(), mode="bilinear",
                        padding_mode="border", align_corners=True)
    return out[:, 0, :, 0]


__all__ = ["effective_length", "effective_width", "hull_radius", "required_buffer", "tier_from_start_clearance",
           "land_clearance_raster", "sample_clearance", "FLOOR_M", "K_OPEN", "K_PORT", "DEFAULT_L", "K_CONF",
           "CONF_FLOOR_M", "tier_buffer", "corridor_required"]
