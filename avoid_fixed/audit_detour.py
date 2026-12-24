"""Do synthetic windows actually teach detours AROUND LAND?  (2026-12-20, user question.)

For every window of the given synthetic pool dirs (and optionally a random sample of real training windows) this
classifies the straight segment anchor -> goal (goal = the label's last point, the trainer's local goal) on exact
polygons (scenario land + the window's inserted land):
  land     the straight line crosses land (a real detour is needed to reach the goal)
  buffer   no land on the line, but it comes closer than the rule buffer B (tier) + hull radius
  open     the line keeps the buffer: a straight run is fine
and measures how the label path bends: max lateral offset from the straight line (m), total course change (deg),
path length / straight length.

    python -m avoid_fixed.audit_detour --dirs D1,D2 --out runs/data_audit/detour_mix8 --procs 16 [--real-sample N --scenario-dir DIR]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import zlib
from multiprocessing import Pool

import numpy as np


def _classify(anchor, goal, path, land_geoms, L, tier):
    import shapely
    from shapely.geometry import LineString, Point
    from .buffer_rule import required_buffer
    seg = LineString([tuple(anchor), tuple(goal)]) if np.linalg.norm(goal - anchor) > 1e-6 else Point(*anchor)
    r_h = 0.5 * L
    B = float(required_buffer(L, tier)) if tier and tier > 0 else 0.0
    x0, y0 = np.minimum(anchor, goal) - B - r_h - 50
    x1, y1 = np.maximum(anchor, goal) + B + r_h + 50
    crosses, dmin = False, float("inf")
    land_len = 0.0
    for g in land_geoms:
        gx0, gy0, gx1, gy1 = g.bounds
        if gx0 > x1 or gx1 < x0 or gy0 > y1 or gy1 < y0:
            continue
        try:
            c = shapely.clip_by_rect(g, x0, y0, x1, y1)
            if c.is_empty:
                continue
            d = float(c.distance(seg))
            dmin = min(dmin, d)
            if d == 0.0:
                crosses = True
                try:
                    land_len += float(seg.intersection(c).length)
                except shapely.errors.GEOSException:
                    pass
        except shapely.errors.GEOSException:
            continue
    cls = "land" if crosses else ("buffer" if dmin - r_h < B else "open")
    # bend of the label path
    v = goal - anchor
    n = np.linalg.norm(v)
    pts = np.vstack([anchor[None], path])
    if n > 1e-6:
        u = v / n
        lat = np.abs((pts - anchor) @ np.array([-u[1], u[0]]))
        max_off = float(lat.max())
    else:
        max_off = 0.0
    stp = np.diff(pts, axis=0)
    mv = np.linalg.norm(stp, axis=1) > 2.0
    crs = np.arctan2(stp[:, 1], stp[:, 0])
    dc = np.abs(np.angle(np.exp(1j * np.diff(crs))))
    turn = float(np.degrees((dc * (mv[1:] & mv[:-1])).sum()))
    plen = float(np.linalg.norm(stp, axis=1).sum())
    return dict(cls=cls, line_clear_m=round(dmin - r_h, 1) if np.isfinite(dmin) else None, land_on_line_m=round(land_len, 1),
                B=round(B, 1), max_offset_m=round(max_off, 1), turn_deg=round(turn, 1),
                path_ratio=round(plen / n, 3) if n > 1e-6 else None, dist_m=round(float(n), 1))


def work(job):
    from commonocean.common.file_reader import CommonOceanFileReader
    from shapely.geometry import Polygon
    from .preparedataset import _obstacle_geometry, _ordered_states
    from .buffer_rule import effective_length, tier_from_start_clearance
    src, items = job
    try:
        sc, _ = CommonOceanFileReader(src).open()
        land = [g for g in (_obstacle_geometry(o) for o in (sc.static_obstacles or ())) if g is not None and not g.is_empty]
    except Exception as exc:
        return [{"key": it[0], "pool": it[-1], "error": f"read: {exc!r}"[:160]} for it in items]
    out = []
    for key, ego, s0, fut, ins, kind, tier, L_eff, pool in items:
        try:
            ob = sc.obstacle_by_id(int(ego))
            st = _ordered_states(ob)
            xy = np.array([s.position[:2] for s in st], float)
            anchor = xy[s0 + 14]
            path = np.asarray(fut, float)[:, :2] if fut is not None else xy[s0 + 15:s0 + 30]
            geoms = list(land) + ([Polygon(np.asarray(r, float)) for r in ins] if ins else [])
            L = float(L_eff) if L_eff else float(effective_length(float(getattr(ob.obstacle_shape, "length", 50.0) or 50.0)))
            if tier is None:                                    # real rows: the eval tier from the start clearance
                d0 = min((g.distance(__import__("shapely").geometry.Point(*anchor)) for g in geoms), default=1e9)
                tier = float(tier_from_start_clearance(d0, L))
            row = {"key": key, "pool": pool, "kind": kind, "inserted": bool(ins), "tier": tier}
            row.update(_classify(anchor, path[-1], path, geoms, L, tier))
            out.append(row)
        except Exception as exc:
            out.append({"key": key, "pool": pool, "error": repr(exc)[:160]})
    return out


def _real_files(dirs, pattern):
    seen, out = set(), []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, pattern))):
            rp = os.path.realpath(f)
            if os.path.isfile(rp) and rp not in seen:
                seen.add(rp)
                out.append(rp)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", default="", help="comma-separated synthetic pool dirs")
    ap.add_argument("--scenario-dir", default=None)
    ap.add_argument("--real-sample", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    by_src = collections.defaultdict(list)
    seen = set()
    for f in _real_files([d for d in args.dirs.split(",") if d], "refs_*.jsonl"):
        pool_dir = os.path.basename(os.path.dirname(f))
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            k = (pool_dir, r["id"])
            if k in seen:
                continue
            seen.add(k)
            by_src[r["src"]].append((r["id"], r["ego"], int(r["start_frame"]), r["fut"], r.get("inserted_land"),
                                     r.get("kind"), r.get("tier"), r.get("L_eff"), pool_dir))
    if args.real_sample:
        from .preparedataset import AISScenarioDataset
        ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                                map_mode="local_tiles")
        hold = lambda p: (zlib.crc32(os.path.basename(str(p)).encode()) % 10000) < 3000
        rows = [e for e in ds.index_map if not hold(e["file_path"])]
        random.Random(0).shuffle(rows)
        for e in rows[:args.real_sample]:
            by_src[e["file_path"]].append((f"real:{os.path.basename(e['file_path'])}:{e['ego_id']}:{e['start_frame']}",
                                           e["ego_id"], int(e["start_frame"]), None, None, "real", None, None, "real"))
    jobs = sorted(by_src.items())
    print(f"[DETOUR] {sum(len(v) for _, v in jobs)} windows in {len(jobs)} scenarios", flush=True)
    res = []
    with Pool(args.procs) as pool, open(os.path.join(args.out, "rows.jsonl"), "w") as fh:
        for i, rows in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            res.extend(rows)
    ok = [r for r in res if "error" not in r]
    print(f"[DETOUR] errors {len(res) - len(ok)}")
    print("[DETOUR] pool | kind | n | straight line crosses LAND | only BUFFER | OPEN | median max-offset m (land rows) | "
          "median turn deg (land rows)")
    summ = {}
    for pool in sorted({r["pool"] for r in ok}):
        for kind in sorted({str(r["kind"]) for r in ok if r["pool"] == pool}) + ["ALL"]:
            rs = [r for r in ok if r["pool"] == pool and (kind == "ALL" or str(r["kind"]) == kind)]
            c = collections.Counter(r["cls"] for r in rs)
            lr = [r for r in rs if r["cls"] == "land"]
            s = {"n": len(rs), "land": c["land"] / len(rs), "buffer": c["buffer"] / len(rs), "open": c["open"] / len(rs),
                 "land_med_offset": float(np.median([r["max_offset_m"] for r in lr])) if lr else None,
                 "land_med_turn": float(np.median([r["turn_deg"] for r in lr])) if lr else None}
            summ[f"{pool}|{kind}"] = s
            print(f"[DETOUR] {pool:24s} | {kind:7s} | {s['n']:6d} | {s['land']:.3f} | {s['buffer']:.3f} | {s['open']:.3f} | "
                  f"{s['land_med_offset']} | {s['land_med_turn']}", flush=True)
    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
