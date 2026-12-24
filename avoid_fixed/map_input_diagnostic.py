#!/usr/bin/env python3
"""Does the POLICY's map input show the land the reward penalises?  (CPU only)

The encoder sees ``map_lines`` = the 20 static polygons nearest the ship, each resampled to
20 points around its WHOLE perimeter (``preparedataset.py``).  A 52 km coastline stroke then
becomes 20 points ~2.6 km apart, while the reward judges land at 50 m resolution a few hundred
metres from the ship.  This script rebuilds that tensor exactly, turns it back into polygons
("what the encoder can see") and compares it with the real local land, per window category from
an existing ``anchor_diagnostic_records.jsonl``.  It also scores a LOCAL-CROP alternative
(land clipped to a disk around the ship, each boundary piece resampled to 20 points), i.e. the
same tensor shape with resolution spent where the ship is.

Usage:
    python -m avoid_fixed.map_input_diagnostic --scenario-dir DIR --records RECORDS.jsonl \
        --out OUT.json [--max-open 300]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np

N_LINES = 20
N_POINTS = 20


def _local(points: np.ndarray, ego_xy: np.ndarray, theta: float) -> np.ndarray:
    d = np.asarray(points, dtype=np.float64)[:, :2] - ego_xy[None, :]
    c, s = math.cos(theta), math.sin(theta)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def encoder_rings(scenario: Any, ego_xy: np.ndarray, theta: float) -> list[np.ndarray]:
    """Exactly the dataset's map_lines construction, returned as local-frame point arrays."""
    from .preparedataset import _shape_polygon_parts, resample_closed_polygon

    candidates = []
    for obstacle in getattr(scenario, "static_obstacles", []):
        shape = getattr(obstacle, "obstacle_shape", None)
        for part_idx, closed in enumerate(_shape_polygon_parts(shape)):
            distance = float(np.min(np.linalg.norm(closed - ego_xy[None, :], axis=1)))
            sampled, mask = resample_closed_polygon(closed, n_points=N_POINTS)
            candidates.append((distance, int(getattr(obstacle, "obstacle_id", 0)), part_idx,
                               sampled[~mask]))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [_local(pts, ego_xy, theta) for _, _, _, pts in candidates[:N_LINES]], len(candidates)


def local_crop_rings(local_land: Any, radius_m: float) -> list[np.ndarray]:
    """Alternative with the same tensor budget: land boundary inside a disk of ``radius_m``,
    split into pieces, each resampled to 20 points, nearest 20 pieces kept."""
    from shapely.geometry import Point
    from shapely.ops import linemerge

    disk = Point(0.0, 0.0).buffer(radius_m, 64)
    clipped = local_land.intersection(disk)
    if clipped.is_empty:
        return []
    boundary = clipped.boundary
    try:
        boundary = linemerge(boundary)
    except Exception:
        pass
    parts = list(getattr(boundary, "geoms", [boundary]))
    out = []
    for line in parts:
        if line.is_empty or line.length <= 0:
            continue
        ds = np.linspace(0.0, line.length, N_POINTS)
        pts = np.asarray([line.interpolate(d).coords[0] for d in ds], dtype=np.float64)
        out.append((float(line.distance(Point(0, 0))), pts))
    out.sort(key=lambda item: item[0])
    return [pts for _, pts in out[:N_LINES]]


def rings_to_land(rings: list[np.ndarray], closed: bool) -> Any:
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union

    geoms = []
    for pts in rings:
        if len(pts) >= 3 and closed:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                geoms.append(poly)
        elif len(pts) >= 2:
            geoms.append(LineString(pts))
    return unary_union(geoms) if geoms else None


def _view_metrics(view: Any, local_land: Any, straight: Any, expert: Any, radius: float,
                  prefix: str) -> dict[str, Any]:
    from shapely.geometry import Point

    out: dict[str, Any] = {}
    if view is None or view.is_empty:
        out.update({f"{prefix}_straight_hits": False, f"{prefix}_expert_hits": False,
                    f"{prefix}_iou_local": 0.0, f"{prefix}_nearest_m": float("inf")})
        return out
    out[f"{prefix}_straight_hits"] = bool(view.intersects(straight))
    out[f"{prefix}_expert_hits"] = bool(view.intersects(expert))
    out[f"{prefix}_nearest_m"] = float(view.distance(Point(0, 0)))
    if view.geom_type in ("Polygon", "MultiPolygon", "GeometryCollection") and view.area > 0:
        disk = Point(0.0, 0.0).buffer(radius, 64)
        a = local_land.intersection(disk)
        b = view.intersection(disk)
        union = a.union(b).area
        out[f"{prefix}_iou_local"] = float(a.intersection(b).area / union) if union > 0 else 1.0
    return out


def analyse_window(scenario: Any, rec: dict, *, obs: int, pred: int, radius: float,
                   coast_radius: float = 750.0) -> Optional[dict]:
    from shapely.geometry import LineString, Point
    from .anchor_diagnostic import iter_valid_windows
    from .maritime_raster import geometry_from_static_obstacles, localize_geometry

    ship = scenario.obstacle_by_id(int(rec["ego_id"]))
    if ship is None:
        return None
    window = None
    for s, start, win in iter_valid_windows(scenario, obs_frames=obs, pred_frames=pred):
        if int(s.obstacle_id) == int(rec["ego_id"]) and int(start) == int(rec["start_frame"]):
            window = win
            break
    if window is None:
        return None
    anchor = window[obs - 1]
    ego_xy = np.asarray(anchor.position, dtype=np.float64)[:2]
    theta = float(getattr(anchor, "orientation", 0.0))
    expert = _local(np.asarray([w.position for w in window[obs:obs + pred]], dtype=np.float64),
                    ego_xy, theta)
    expert_line = LineString(np.vstack([[0.0, 0.0], expert]).tolist())
    straight = LineString([(0.0, 0.0), (float(expert[-1, 0]), float(expert[-1, 1]))])

    world_land = geometry_from_static_obstacles(getattr(scenario, "static_obstacles", ()))
    local_land = localize_geometry(world_land, ego_xy, theta)
    if local_land is None or local_land.is_empty:
        return None

    rings, n_parts = encoder_rings(scenario, ego_xy, theta)
    enc_view = rings_to_land(rings, closed=True)
    spacing = []
    for pts in rings:
        if len(pts) >= 2:
            seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
            spacing.append(float(np.median(seg)))
    # The ring nearest the ship: how far apart are its points?
    nearest_spacing = spacing[0] if spacing else float("nan")
    # Encoder points within the local disk (what actually describes the nearby coast).
    pts_all = np.vstack(rings) if rings else np.zeros((0, 2))
    n_pts_local = int((np.linalg.norm(pts_all, axis=1) <= radius).sum()) if len(pts_all) else 0

    # The fixed encoding actually shipped in preparedataset (closed coastal tiles), plus a check that
    # build_map_polylines(mode="ring") reproduces the legacy tensor used above.
    from .preparedataset import build_map_polylines
    statics = getattr(scenario, "static_obstacles", ())
    ring_lines, ring_mask, ring_pmask = build_map_polylines(statics, float(ego_xy[0]), float(ego_xy[1]), theta, mode="ring")
    ring_check = [ring_lines[i][~ring_pmask[i]] for i in range(len(ring_mask)) if not ring_mask[i]]
    ring_max_dev = max((float(np.abs(a - b).max()) for a, b in zip(ring_check, rings)), default=0.0)
    tile_lines, tile_mask, tile_pmask = build_map_polylines(statics, float(ego_xy[0]), float(ego_xy[1]), theta,
                                                            mode="local_tiles")
    tiles = [tile_lines[i][~tile_pmask[i]].astype(np.float64) for i in range(len(tile_mask)) if not tile_mask[i]]
    tile_view = rings_to_land(tiles, closed=True)

    crop = local_crop_rings(local_land, radius)
    crop_pts = np.vstack(crop) if crop else np.zeros((0, 2))

    out = {
        "file": rec["file"], "ego_id": rec["ego_id"], "start_frame": rec["start_frame"],
        "n_static_parts": n_parts, "capped": n_parts > N_LINES,
        "real_straight_hits": bool(local_land.intersects(straight)),
        "real_nearest_m": float(local_land.distance(Point(0, 0))),
        "enc_nearest_ring_spacing_m": nearest_spacing,
        "enc_points_within_radius": n_pts_local,
        "crop_points_within_radius": int(len(crop_pts)),
    }
    out.update(_view_metrics(enc_view, local_land, straight, expert_line, radius, "enc"))
    out.update(_view_metrics(tile_view, local_land, straight, expert_line, radius, "tile"))
    out["ring_builder_max_dev_m"] = ring_max_dev
    out["ring_builder_count_match"] = len(ring_check) == len(rings)
    out["tile_polylines"] = len(tiles)
    # The crop view is open boundary pieces: measure point-to-coast error instead of area IoU.
    out["crop_nearest_m"] = (float(np.min(np.linalg.norm(crop_pts, axis=1))) if len(crop_pts)
                             else float("inf"))
    # Shape error: sample the REAL coastline inside the disk every 25 m and measure how far each
    # sample is from the encoder's polyline approximation (closed rings) / from the crop pieces.
    from shapely.geometry import MultiLineString
    disk = Point(0.0, 0.0).buffer(coast_radius, 64)
    coast = local_land.boundary.intersection(disk)
    samples = []
    for line in getattr(coast, "geoms", [coast]):
        if line.is_empty or not hasattr(line, "interpolate") or line.length <= 0:
            continue
        for d in np.arange(0.0, line.length, 25.0):
            samples.append(line.interpolate(d))
    enc_lines = MultiLineString([np.vstack([r, r[:1]]).tolist() for r in rings if len(r) >= 2]) if rings else None
    crop_lines = MultiLineString([c.tolist() for c in crop if len(c) >= 2]) if crop else None
    tile_lines_geom = MultiLineString([np.vstack([r, r[:1]]).tolist() for r in tiles if len(r) >= 2]) if tiles else None
    for key, geom in (("enc", enc_lines), ("crop", crop_lines), ("tile", tile_lines_geom)):
        if samples and geom is not None and not geom.is_empty:
            errs = np.asarray([geom.distance(pt) for pt in samples])
            out[f"{key}_coast_err_m_p50"] = float(np.median(errs))
            out[f"{key}_coast_err_m_p90"] = float(np.quantile(errs, 0.9))
            out[f"{key}_coast_frac_within_50m"] = float((errs <= 50.0).mean())
        else:
            out[f"{key}_coast_err_m_p50"] = None
            out[f"{key}_coast_err_m_p90"] = None
            out[f"{key}_coast_frac_within_50m"] = None
    return out


def category(rec: dict) -> str:
    start_clear = rec.get("hardened_reason") != "start_not_clear"
    if rec.get("straight_blocked") and start_clear:
        return "went_around" if rec.get("expert_hits_buffered_exact") is False else "detour_expert_violates"
    if not start_clear:
        return "start_inside"
    if rec.get("expert_min_land_distance_m") is not None and rec["expert_min_land_distance_m"] < 2000:
        return "open_land_within_2km"
    return "open_far"


def _q(values, qs=(0.1, 0.5, 0.9)):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return [round(float(np.quantile(v, q)), 1) for q in qs] if v else None


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    summary = {}
    for cat, rs in sorted(by.items()):
        n = len(rs)
        real_hit = [r for r in rs if r["real_straight_hits"]]
        summary[cat] = {
            "n": n,
            "capped_at_20_polygons": round(sum(r["capped"] for r in rs) / n, 3),
            "real_nearest_land_m_p10_50_90": _q([r["real_nearest_m"] for r in rs]),
            "enc_nearest_ring_point_spacing_m_p10_50_90": _q([r["enc_nearest_ring_spacing_m"] for r in rs]),
            "enc_points_within_radius_p10_50_90": _q([r["enc_points_within_radius"] for r in rs]),
            "crop_points_within_radius_p10_50_90": _q([r["crop_points_within_radius"] for r in rs]),
            "enc_local_iou_p10_50_90": _q([r.get("enc_iou_local") for r in rs]),
            "coast_err_m_median_per_window_ENC_p10_50_90": _q([r.get("enc_coast_err_m_p50") for r in rs]),
            "coast_err_m_p90_per_window_ENC_p10_50_90": _q([r.get("enc_coast_err_m_p90") for r in rs]),
            "coast_within_50m_ENC_p10_50_90": _q([r.get("enc_coast_frac_within_50m") for r in rs]),
            "coast_err_m_median_per_window_CROP_p10_50_90": _q([r.get("crop_coast_err_m_p50") for r in rs]),
            "coast_within_50m_CROP_p10_50_90": _q([r.get("crop_coast_frac_within_50m") for r in rs]),
            "coast_err_m_median_per_window_TILE_p10_50_90": _q([r.get("tile_coast_err_m_p50") for r in rs]),
            "coast_err_m_p90_per_window_TILE_p10_50_90": _q([r.get("tile_coast_err_m_p90") for r in rs]),
            "coast_within_50m_TILE_p10_50_90": _q([r.get("tile_coast_frac_within_50m") for r in rs]),
            "tile_local_iou_p10_50_90": _q([r.get("tile_iou_local") for r in rs]),
            "tile_polylines_p10_50_90": _q([r.get("tile_polylines") for r in rs]),
            "of_those_straight_hits_TILE_land": (
                round(sum(r["tile_straight_hits"] for r in real_hit) / len(real_hit), 3) if real_hit else None),
            "ring_builder_max_dev_m_max": max((r.get("ring_builder_max_dev_m", 0.0) for r in rs), default=0.0),
            "ring_builder_count_match": round(sum(bool(r.get("ring_builder_count_match")) for r in rs) / n, 3),
            "straight_hits_REAL_land": round(len(real_hit) / n, 3),
            "of_those_straight_hits_ENCODER_land": (
                round(sum(r["enc_straight_hits"] for r in real_hit) / len(real_hit), 3) if real_hit else None),
            "enc_nearest_minus_real_nearest_m_p10_50_90": _q(
                [r["enc_nearest_m"] - r["real_nearest_m"] for r in rs]),
        }
    return summary


def main(argv=None) -> int:
    from commonocean.common.file_reader import CommonOceanFileReader

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--radius-m", type=float, default=2000.0)
    p.add_argument("--coast-radius-m", type=float, default=750.0,
                   help="coastline-error metrics use coast within this distance of the ship")
    p.add_argument("--max-open", type=int, default=300, help="cap on open-water windows analysed")
    p.add_argument("--obs-frames", type=int, default=15)
    p.add_argument("--pred-frames", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    records = [json.loads(line) for line in open(args.records) if line.strip()]
    for r in records:
        r["category"] = category(r)
    keep = [r for r in records if not r["category"].startswith("open")]
    opens = [r for r in records if r["category"] == "open_land_within_2km"]
    random.Random(args.seed).shuffle(opens)
    keep += opens[: args.max_open]
    keep.sort(key=lambda r: r["file"])

    rows, cache_name, scenario = [], None, None
    for i, rec in enumerate(keep, 1):
        if rec["file"] != cache_name:
            try:
                scenario, _ = CommonOceanFileReader(str(Path(args.scenario_dir) / rec["file"])).open()
                cache_name = rec["file"]
            except Exception as exc:
                print(f"[WARN] {rec['file']}: {exc}", flush=True)
                continue
        try:
            row = analyse_window(scenario, rec, obs=args.obs_frames, pred=args.pred_frames,
                                 radius=args.radius_m, coast_radius=args.coast_radius_m)
        except Exception as exc:
            print(f"[WARN] {rec['file']} ego={rec['ego_id']}: {exc!r}", flush=True)
            continue
        if row is None:
            continue
        row["category"] = rec["category"]
        rows.append(row)
        if i % 50 == 0:
            print(f"[{i}/{len(keep)}]", flush=True)

    summary = summarize(rows)
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "rows": rows, "radius_m": args.radius_m, "coast_radius_m": args.coast_radius_m}, fh, indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
