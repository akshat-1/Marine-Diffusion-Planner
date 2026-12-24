"""Perception audit (2026-12-23): does the model's INPUT contain the coastline, the ships and the inserted islands
that are really around the ship?

For sampled windows of a frozen store (the exact tensors training reads) the scene is rebuilt from the window's XML
(CommonOcean static + dynamic obstacles, world frame) and compared with what the tensors encode:

land   exact land inside the 2 km map crop (all static obstacles, inserted islands included) vs the union of the
       encoded closed polygons (map_lines, unmasked points), both in the anchor frame:
         - truncated: more candidate tile pieces than the 20 polyline slots
         - missed_m: distance from the ship to the nearest exact land NOT covered by the encoding (5 m tolerance),
           and from the label path to it (missed land beside the path the ship actually sails)
         - coast_err: distance from exact coastline points (within 1 km) to the encoded coastline (shape fidelity)
         - near_err: |nearest land distance, exact - encoded|
ships  dynamic obstacles with a state at the anchor time (what the loader can encode) vs agent slots:
         - ships within 1 / 2 km, encoded agents, ships within 1 km that did not get a slot
         - ships NOT present at the anchor but within 500 m of the label path during the label (never visible)
         - encoded positions equal the XML positions (frame check)
island for inserted-island windows: the island polygon is inside the encoded land

Usage:  python -m avoid_fixed.diagnostics.perception_audit --frozen <store>[:<store2>] --n 400 --out <json>
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import numpy as np


def _pct(a, q=(50, 90, 99, 100)):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return {f"p{k}": (round(float(np.percentile(a, k)), 1) if len(a) else None) for k in q} | {"n": int(len(a))}


def audit_window(pool, row, args, C, R):
    import shapely
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union
    from commonocean.common.file_reader import CommonOceanFileReader
    from avoid_fixed.preparedataset import (MAP_CROP_RADIUS_M, MAP_TILE_M, _egocentric_xy, _obstacle_geometry,
                                            _ordered_states, _state_lookup, _state_time_step, _tile_candidates)
    st = pool.stores[row.get("st", 0)]
    m = st.meta[row["rec"]]
    arrs, gw, meta = st.record(row["rec"])
    sc, _ = CommonOceanFileReader(m["src"]).open()
    ego = sc.obstacle_by_id(int(m["ego"]))
    states = _ordered_states(ego)
    s0 = int(m["start_frame"])
    a = s0 + args.obs - 1
    an = states[a]
    ex, ey = (float(v) for v in an.position[:2])
    th = float(getattr(an, "orientation", 0.0))
    # ---- frame check: the saved ego history ends at the origin
    eh = np.asarray(arrs["ego_history"], float)
    C["frame_ok"] += int(np.abs(eh[-1, :2]).max() < 1e-3)
    lab_w = np.array([s.position[:2] for s in states[a + 1:a + 1 + args.pred]], float)
    lab = _egocentric_xy(lab_w, ex, ey, th).astype(float)
    et = np.asarray(arrs["ego_target"], float)[:, :2]
    C["label_ok"] += int(np.abs(et - lab).max() < 0.5)
    # ---- land
    statics = list(getattr(sc, "static_obstacles", []))
    r = MAP_CROP_RADIUS_M
    disk_w = Point(ex, ey).buffer(r, 64)
    geoms = []
    for o in statics:
        g = _obstacle_geometry(o)
        if g is None:
            continue
        try:
            c = shapely.intersection(shapely.make_valid(g), disk_w)
        except Exception:
            continue
        if not c.is_empty and c.area > 0:
            geoms.append(c)
    exact_w = unary_union(geoms) if geoms else None
    ml = np.asarray(arrs["map_lines"], float)
    mm = np.asarray(arrs["map_mask"], bool)
    pm = np.asarray(arrs["map_point_mask"], bool)
    polys = []
    for k in range(len(mm)):
        if mm[k]:
            continue
        pts = ml[k][~pm[k]]
        if len(pts) >= 3:
            p = shapely.make_valid(Polygon(pts))
            if not p.is_empty:
                polys.append(p)
    enc = unary_union(polys) if polys else None
    n_cand = len(_tile_candidates(statics, np.array([ex, ey]), r, MAP_TILE_M))
    R["n_cand"].append(n_cand)
    C["truncated"] += int(n_cand > len(mm))
    C["windows_with_land"] += int(exact_w is not None)
    if exact_w is not None and not exact_w.is_empty:
        cos_t, sin_t = np.cos(-th), np.sin(-th)
        exact = shapely.affinity.affine_transform(exact_w, [cos_t, -sin_t, sin_t, cos_t,
                                                            -(cos_t * ex - sin_t * ey), -(sin_t * ex + cos_t * ey)])
        o = Point(0.0, 0.0)
        d_exact = float(exact.distance(o))
        d_enc = float(enc.distance(o)) if enc is not None else np.inf
        R["near_err"].append(abs(d_exact - d_enc) if np.isfinite(d_enc) else np.inf)
        miss = exact.difference(enc.buffer(5.0)) if enc is not None else exact
        miss = miss if (miss is not None and not miss.is_empty and miss.area > 25.0) else None
        lab_line = LineString(np.vstack([[0.0, 0.0], lab]))
        if miss is not None:
            dm = float(miss.distance(o))
            dl = float(miss.distance(lab_line))
            R["missed_m"].append(dm)
            R["missed_label_m"].append(dl)
            for t in (300, 500, 1000):
                C[f"missed_within_{t}m"] += int(dm < t)
                C[f"missed_within_{t}m_of_label"] += int(dl < t)
            if dm < 1000 and len(R["examples_missed"]) < 15:
                R["examples_missed"].append({"src": os.path.basename(m["src"]), "ego": m["ego"], "start": s0,
                                             "missed_m": round(dm, 1), "near_exact_m": round(d_exact, 1),
                                             "n_cand": n_cand, "kind": m.get("kind")})
        # 2026-12-23 sweep: is the "missed land" coastline, or slivers along encoded coast / tile interiors?
        o_pts = None
        for tol, amin in ((5.0, 25.0), (25.0, 625.0), (50.0, 2500.0)):
            mt = exact.difference(enc.buffer(tol)) if enc is not None else exact
            parts = [] if (mt is None or mt.is_empty) else [g for g in getattr(mt, "geoms", [mt]) if g.area >= amin]
            dmt = min((float(g.distance(o)) for g in parts), default=np.inf)
            for t in (300, 500, 1000):
                C[f"missed_tol{int(tol)}_within_{t}m"] += int(dmt < t)
        eb = enc.boundary if enc is not None else None
        for t in (500, 1000):                      # exact coastline > 25 m from every encoded edge
            cz = exact.boundary.intersection(o.buffer(float(t), 64))
            if cz.is_empty or cz.length <= 0:
                continue
            n = max(2, min(400, int(cz.length / 5.0)))
            o_pts = shapely.line_interpolate_point(cz, np.linspace(0.0, cz.length, n))
            de = shapely.distance(eb, o_pts) if eb is not None else np.full(n, np.inf)
            miss_len = float((np.asarray(de) > 25.0).mean() * cz.length)
            R[f"coast_missing_len_{t}"].append(miss_len)
            C[f"coast_windows_{t}m"] += 1
            C[f"coast_missing50m_within_{t}m"] += int(miss_len >= 50.0)
        # coastline fidelity (exact coast within 1 km -> encoded boundary)
        if enc is not None:
            coast = exact.boundary.intersection(o.buffer(1000.0, 64))
            if not coast.is_empty and coast.length > 0:
                ds = np.linspace(0, coast.length, max(2, min(400, int(coast.length / 10))))
                ptsc = [coast.interpolate(d) for d in ds]
                eb = enc.boundary
                errs = np.array([eb.distance(p) for p in ptsc])
                R["coast_err_p90"].append(float(np.percentile(errs, 90)))
                R["coast_err_max"].append(float(errs.max()))
    # ---- clearance raster (clear_sdf, input of the --land-map branch): land/water sign + distance vs exact land
    if exact_w is not None and not exact_w.is_empty and "clear_sdf" in arrs:
        from avoid_fixed.freeze_windows import raster_dist
        sdf = np.asarray(arrs["clear_sdf"], np.float32)
        rr = np.random.default_rng(s0 + int(m["ego"]))
        q = rr.uniform(-1900, 1900, size=(400, 2))
        q = q[np.hypot(q[:, 0], q[:, 1]) < 1900]
        rd = raster_dist(sdf, q, 3000.0, 25.0)
        ex_d = np.array([(-1.0 if exact.contains(Point(*p)) else 1.0) * exact.boundary.distance(Point(*p))
                         for p in q])
        sign_bad = (np.sign(rd) != np.sign(ex_d)) & (np.abs(ex_d) > 30.0)       # clear of cell-size effects
        C["sdf_points"] += len(q)
        C["sdf_sign_wrong"] += int(sign_bad.sum())
        R["sdf_abs_err"].extend(np.abs(rd - ex_d)[np.abs(ex_d) < 1000].tolist())
    # ---- inserted islands
    meta_txt = open(m["src"], encoding="utf-8").read()
    if '"inserted_land"' in meta_txt or '"dot_island": true' in meta_txt:
        from avoid_fixed.build_rollout_pool import META_RE
        mj = json.loads(META_RE.search(meta_txt).group(1))
        for ring in mj.get("inserted_land") or []:
            ring = np.asarray(ring, float)
            loc = _egocentric_xy(ring, ex, ey, th).astype(float)
            ip = Polygon(loc)
            if ip.distance(Point(0, 0)) > r:
                continue
            C["islands_in_crop"] += 1
            cov = 0.0 if enc is None else float(ip.intersection(enc.buffer(5.0)).area / max(ip.area, 1e-6))
            R["island_cover"].append(cov)
            C["islands_seen"] += int(cov > 0.9)
    # ---- ships
    times = [_state_time_step(s, i) for i, s in enumerate(states)]
    t_anchor = times[a]
    lab_times = set(times[a + 1:a + 1 + args.pred])
    amask = np.asarray(arrs["agent_mask"], bool)
    ah = np.asarray(arrs["agents_history"], float)
    n_enc = int((~amask).sum())
    present, unseen_future = [], 0
    for ob in getattr(sc, "dynamic_obstacles", []):
        if ob.obstacle_id == ego.obstacle_id:
            continue
        sb = _state_lookup(_ordered_states(ob))
        cur = sb.get(t_anchor)
        if cur is not None:
            present.append(float(np.hypot(cur.position[0] - ex, cur.position[1] - ey)))
            continue
        for k, t in enumerate(sorted(lab_times)):
            s = sb.get(t)
            if s is not None and np.min(np.hypot(*(np.asarray(s.position[:2]) - lab_w).T)) < 500.0:
                unseen_future += 1
                break
    present = np.sort(np.asarray(present, float))
    w1 = int((present < 1000).sum())
    w2 = int((present < 2000).sum())
    R["ships_1km"].append(w1)
    R["ships_2km"].append(w2)
    C["ships_1km_no_slot"] += max(0, w1 - len(amask))
    C["windows_ships_1km_no_slot"] += int(w1 > len(amask))
    C["ships_appearing_near_label_unseen"] += unseen_future
    C["windows_ship_appearing_near_label"] += int(unseen_future > 0)
    if n_enc and len(present):
        enc_d = np.sort(np.hypot(ah[~amask][:, -1, 0], ah[~amask][:, -1, 1]))
        C["agent_pos_ok"] += int(np.allclose(enc_d, present[:n_enc], atol=0.5))
        C["agent_windows"] += 1
    C["windows"] += 1


_POOL = None


def _work(job):
    rows, args = job
    global _POOL
    if _POOL is None:
        from avoid_fixed.frozen_pool import FrozenWindowPool
        _POOL = FrozenWindowPool(args.frozen, levels="v3")
    C, R = collections.Counter(), collections.defaultdict(list)
    for e in rows:
        try:
            audit_window(_POOL, e, args, C, R)
        except Exception as ex:                       # report, never hide
            C["error_" + type(ex).__name__] += 1
            if C["error_" + type(ex).__name__] <= 3:
                print("error", e.get("syn_id"), repr(ex)[:200], file=sys.stderr)
    return C, dict(R)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obs", type=int, default=15)
    ap.add_argument("--pred", type=int, default=15)
    ap.add_argument("--kinds", default="", help="only these meta kinds (comma list)")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    from avoid_fixed.frozen_pool import FrozenWindowPool
    pool = FrozenWindowPool(args.frozen, levels="v3")
    rows = [e for e in pool.index_map if not e["wp"]]
    if args.kinds:
        ks = set(args.kinds.split(","))
        rows = [e for e in rows if e.get("kind") in ks]
    rng = random.Random(args.seed)
    rows = rng.sample(rows, min(args.n, len(rows)))
    print(f"[audit] {len(pool.stores)} store(s), {pool.n_windows} windows; auditing {len(rows)} (seed {args.seed}, "
          f"{args.procs} procs)", file=sys.stderr)
    del pool
    chunks = [(rows[i::max(1, args.procs) * 4], args) for i in range(max(1, args.procs) * 4)]
    if args.procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.procs) as P:
            parts = P.map(_work, chunks, chunksize=1)
    else:
        parts = [_work(c) for c in chunks]
    C, R = collections.Counter(), collections.defaultdict(list)
    for c, r in parts:
        C.update(c)
        for k, v in r.items():
            R[k].extend(v)
    R["examples_missed"] = R["examples_missed"][:15]
    out = {"counts": dict(C),
           "n_candidates": _pct(R["n_cand"]), "near_err_m": _pct(R["near_err"]),
           "missed_dist_m": _pct(R["missed_m"], (0, 10, 50)), "missed_to_label_m": _pct(R["missed_label_m"], (0, 10, 50)),
           "coast_err_p90_m": _pct(R["coast_err_p90"]), "coast_err_max_m": _pct(R["coast_err_max"]),
           "coast_missing_len_500_m": _pct(R["coast_missing_len_500"], (50, 90, 99, 100)),
           "coast_missing_len_1000_m": _pct(R["coast_missing_len_1000"], (50, 90, 99, 100)),
           "island_cover": _pct(R["island_cover"], (0, 10, 50)),
           "sdf_abs_err_m": _pct(R["sdf_abs_err"]),
           "ships_1km": _pct(R["ships_1km"]), "ships_2km": _pct(R["ships_2km"]),
           "examples_missed": R["examples_missed"]}
    txt = json.dumps(out, indent=1)
    print(txt)
    if args.out:
        open(args.out, "w").write(txt)


if __name__ == "__main__":
    main()
