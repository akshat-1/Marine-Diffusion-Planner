"""Does the ego's REAL 15-frame history cross land?  (2026-12-20, after a mix8 window whose AIS history ran 315 m
through harbour pier polygons.)

Synthetic windows replace only the 15 future states with the A* / APF teacher; the history stays the recorded AIS
track.  The synthetic audit checks the teacher path, the start and the seed's real future (seed_map_error), and the
trainer's --drop-map-errors checks real rows' start + recorded FUTURE -- nobody checks the history.  A history
through land tells the model "ships sail through these polygons", i.e. that the map is not to be trusted.

For every window (synthetic pool refs and/or a random sample of real training windows) this measures, on exact
polygons (raw scenario land; inserted land reported separately):
  hist_in_land_m   length of the 15-point history polyline inside land
  hist_pts_in_land number of history points inside land
  hist_min_clear_m min centre-line clearance of the history (negative = inside, depth)
  fut_in_land_m    same for the future used as the label (teacher for synthetic rows, recorded track for real ones)
  start_clear_m    anchor (frame 15) clearance
Writes <out>/rows.jsonl and prints a summary by pool.

    python -m avoid_fixed.audit_history_land --refs SYN_DIR/refs_mix.jsonl --scenario-dir DIR --real-sample 30000 \
        --out runs/data_audit/hist_land_mix8 --procs 16
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import zlib
from multiprocessing import Pool

import numpy as np


def holdout(path, frac=0.3):
    return (zlib.crc32(os.path.basename(str(path)).encode("utf-8")) % 10000) < int(round(frac * 10000))


def _measure(line_pts, land):
    from shapely.geometry import LineString, Point
    from shapely import points as _pts
    pts = np.asarray(line_pts, float)
    if land is None or len(pts) == 0:
        return 0.0, 0, float("inf")
    ln = LineString(pts) if len(pts) > 1 else None
    inside = float(ln.intersection(land).length) if ln is not None and ln.intersects(land) else 0.0
    P = _pts(pts)
    contained = land.contains(P)
    d = land.boundary.distance(P)
    signed = np.where(contained, -d, d)
    return inside, int(contained.sum()), float(signed.min())


def work(job):
    """job = (src, [(key, ego, start_frame, fut or None, inserted or None, pool), ...])"""
    from commonocean.common.file_reader import CommonOceanFileReader
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from .preparedataset import _ordered_states
    src, items = job
    out = []
    try:
        sc, _ = CommonOceanFileReader(src).open()
        geoms = []
        for o in sc.static_obstacles:
            g = getattr(o.obstacle_shape, "shapely_object", None)
            if g is not None:
                geoms.append(g if g.is_valid else g.buffer(0))
        land = unary_union(geoms) if geoms else None
    except Exception as exc:
        return [{"key": k, "pool": pool, "error": f"read: {exc!r}"[:160]} for k, _, _, _, _, pool in items]
    for key, ego, s0, fut, ins, pool in items:
        try:
            st = _ordered_states(sc.obstacle_by_id(int(ego)))
            xy = np.array([s.position[:2] for s in st], float)
            h = xy[s0:s0 + 15]
            f = np.asarray(fut, float)[:, :2] if fut is not None else xy[s0 + 15:s0 + 30]
            fpath = np.vstack([h[-1:], f])
            hl, hp, hc = _measure(h, land)
            fl, fp, fc = _measure(fpath, land)
            _, _, sc0 = _measure(h[-1:], land)
            row = {"key": key, "pool": pool, "src": os.path.basename(src), "ego": int(ego), "start_frame": int(s0),
                   "hist_in_land_m": round(hl, 1), "hist_pts_in_land": hp, "hist_min_clear_m": round(hc, 1),
                   "fut_in_land_m": round(fl, 1), "fut_pts_in_land": fp, "fut_min_clear_m": round(fc, 1),
                   "start_clear_m": round(sc0, 1), "hist_len_m": round(float(np.linalg.norm(np.diff(h, axis=0), axis=1).sum()), 1)}
            if ins:
                il = unary_union([Polygon(np.asarray(r_, float)) for r_ in ins])
                row["hist_in_inserted_m"] = round(_measure(h, il)[0], 1)
            out.append(row)
        except Exception as exc:
            out.append({"key": key, "pool": pool, "error": repr(exc)[:160]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", default=None, help="synthetic pool refs jsonl (e.g. synthetic_mix8/refs_mix.jsonl)")
    ap.add_argument("--scenario-dir", default=None, help="real scenarios (needed for --real-sample)")
    ap.add_argument("--real-sample", type=int, default=0, help="random real TRAINING windows to audit (0 = none)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    by_src = collections.defaultdict(list)
    if args.refs:
        with open(args.refs) as fh:
            for line in fh:
                r = json.loads(line)
                by_src[r["src"]].append((r["id"], r["ego"], int(r["start_frame"]), r["fut"], r.get("inserted_land"),
                                         r["id"].split("_")[0]))
    if args.real_sample:
        from .preparedataset import AISScenarioDataset
        ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                                map_mode="local_tiles")
        rows = [e for e in ds.index_map if not holdout(e["file_path"])]
        random.Random(args.seed).shuffle(rows)
        for e in rows[:args.real_sample]:
            by_src[e["file_path"]].append((f"real:{os.path.basename(e['file_path'])}:{e['ego_id']}:{e['start_frame']}",
                                           e["ego_id"], int(e["start_frame"]), None, None, "real"))
    jobs = sorted(by_src.items())
    print(f"[HIST] {sum(len(v) for _, v in jobs)} windows in {len(jobs)} scenario files", flush=True)
    res = []
    with Pool(args.procs) as pool, open(os.path.join(args.out, "rows.jsonl"), "w") as fh:
        for i, rows in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            res.extend(rows)
            if i % 2000 == 0:
                print(f"[HIST] {i}/{len(jobs)} files", flush=True)
    ok = [r for r in res if "error" not in r]
    summ = {}
    print("\n[HIST] pool | n | history crosses land | history >= 50 m in land | label future crosses land | "
          "start in land | median in-land length (crossing rows) m")
    for pool in sorted({r["pool"] for r in ok}) + ["ALL_SYN"]:
        rs = [r for r in ok if (r["pool"] == pool if pool != "ALL_SYN" else r["pool"] != "real")]
        if not rs:
            continue
        cross = [r for r in rs if r["hist_in_land_m"] > 0 or r["hist_pts_in_land"] > 0]
        s = {"n": len(rs), "hist_cross": len(cross) / len(rs),
             "hist_cross_50m": sum(r["hist_in_land_m"] >= 50 for r in rs) / len(rs),
             "fut_cross": sum(r["fut_in_land_m"] > 0 for r in rs) / len(rs),
             "start_in_land": sum(r["start_clear_m"] < 0 for r in rs) / len(rs),
             "median_in_land_m": float(np.median([r["hist_in_land_m"] for r in cross])) if cross else 0.0}
        summ[pool] = s
        print(f"[HIST] {pool:8s} | {s['n']:6d} | {s['hist_cross']:.3f} | {s['hist_cross_50m']:.3f} | {s['fut_cross']:.3f} | "
              f"{s['start_in_land']:.3f} | {s['median_in_land_m']:.0f}", flush=True)
    errs = len(res) - len(ok)
    summ["errors"] = errs
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(f"[HIST] errors {errs}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
