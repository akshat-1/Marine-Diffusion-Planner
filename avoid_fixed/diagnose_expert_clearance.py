"""How far do real (AIS) ships in detour scenes actually come to land?  RL-reward feasibility check.

For a random sample of labelled detour windows (blocked straight line, start clear) this records the EXACT-polygon
distance from the expert's centreline path (start + 15 future points) to land, and classifies why the window fails
the reward's hull buffer (circle of radius 0.5*max(L, W) + margin):

  centre_on_land    d == 0                    the recorded track itself crosses the land polygon (map/AIS error)
  side_hull         0 < d <= W/2              even a heading-aligned rectangle hull would touch
  circle_only       W/2 < d <= 0.5*max(L,W)   only the conservative max-dimension circle rejects it
  margin_only       0.5*max(L,W) < d <= +margin
  clear             d > 0.5*max(L,W) + margin

    python -m avoid_fixed.diagnose_expert_clearance --scenario-dir DIR --labels LABELS.npz --n 3000 --out OUT.npz
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from torch.utils.data import DataLoader, Subset

from . import preparedataset as pd

_LAST = {}
_orig = pd.expert_path_clear_exact


def _recording_check(static_obstacles, path_world, ego_length_m, ego_width_m, margin_m=25.0, crop_radius_m=3000.0):
    """Same verdict as the original, but remembers the exact centreline distance to land."""
    import shapely
    from shapely.geometry import LineString, Point

    pts = np.asarray(path_world, dtype=np.float64)[:, :2]
    d_min = float("nan")
    if len(pts) >= 1 and np.isfinite(pts).all():
        path = LineString(pts.tolist()) if len(np.unique(np.round(pts, 6), axis=0)) >= 2 else Point(*pts[0])
        pad = 0.5 * max(ego_length_m, ego_width_m) + margin_m + 500.0
        x0, y0 = pts.min(axis=0) - pad
        x1, y1 = pts.max(axis=0) + pad
        d_min = float("inf")
        for obstacle in static_obstacles:
            geometry = pd._obstacle_geometry(obstacle)
            if geometry is None:
                continue
            local = shapely.clip_by_rect(geometry, x0, y0, x1, y1)
            if local is None or local.is_empty:
                continue
            d_min = min(d_min, float(pd._safe_distance(local, path)))
    _LAST.update(d=d_min, L=float(ego_length_m), W=float(ego_width_m), margin=float(margin_m))
    return _orig(static_obstacles, path_world, ego_length_m, ego_width_m, margin_m=margin_m, crop_radius_m=crop_radius_m)


pd.expert_path_clear_exact = _recording_check


class _Probe(pd.AISScenarioDataset):
    def __getitem__(self, i):
        _LAST.clear()
        sample = super().__getitem__(i)
        goal = sample.get("local_goal")
        return (_LAST.get("d", np.nan), _LAST.get("L", np.nan), _LAST.get("W", np.nan),
                float(np.hypot(*np.asarray(goal, dtype=float)[:2])) if goal is not None else np.nan)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--margin-m", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lab = np.load(args.labels, allow_pickle=True)
    cats = list(lab["categories"])
    detour = lab["blocked"].astype(bool) & ~lab["start_unclear"].astype(bool)
    rows = np.flatnonzero(detour)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(rows, size=min(args.n, rows.size), replace=False))
    ds = _Probe(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                expert_clear_check=True, expert_clear_margin_m=args.margin_m)
    loader = DataLoader(Subset(ds, lab["index"][rows].tolist()), batch_size=32, num_workers=args.workers,
                        collate_fn=lambda b: b)
    out, t0 = [], time.time()
    for k, part in enumerate(loader, 1):
        out.extend(part)
        if k % 20 == 0:
            print(f"{len(out)}/{rows.size} {len(out) / (time.time() - t0):.1f}/s", flush=True)
    d, L, W, g = (np.asarray(x, dtype=float) for x in zip(*out))
    cat = np.asarray([cats[c] for c in lab["category"][rows]])
    goal_unclear = lab["goal_unclear"][rows].astype(bool)
    np.savez(args.out, rows=rows, d=d, L=L, W=W, goal_m=g, category=cat, goal_unclear=goal_unclear)
    circ = 0.5 * np.maximum(L, W)
    cls = np.select([~np.isfinite(d), d <= 0, d <= W / 2, d <= circ, d <= circ + args.margin_m],
                    ["unknown", "centre_on_land", "side_hull", "circle_only", "margin_only"], "clear")
    print(f"\n{rows.size} detour windows (margin {args.margin_m} m); ship L median {np.nanmedian(L):.0f} m, "
          f"W {np.nanmedian(W):.0f} m")
    for name in sorted(set(cat)):
        m = cat == name
        print(f"\n== {name}  n={m.sum()}  goal_unclear {goal_unclear[m].mean():.2f}")
        for c in ["centre_on_land", "side_hull", "circle_only", "margin_only", "clear", "unknown"]:
            print(f"   {c:15s} {np.mean(cls[m] == c):.3f}")
        dd = d[m & np.isfinite(d)]
        if dd.size:
            print("   centreline distance to land (m) p10/p25/p50/p75/p90: "
                  + " / ".join(f"{np.percentile(dd, q):.0f}" for q in (10, 25, 50, 75, 90)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
