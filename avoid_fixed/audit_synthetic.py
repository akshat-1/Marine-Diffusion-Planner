#!/usr/bin/env python3
"""Independent quality audit of synthetic training windows (refs_*.jsonl pools written by synth_apf_astar.py).

Goal: do not trust the generator's own checks.  Everything here is recomputed from the source scenario XML with
its own XML parser and its own re-implementation of the buffer rule from its written definition (user decisions
2026-12-11 / 2026-12-13, see buffer_rule.py docstring); nothing is imported from synth_apf_astar, buffer_rule,
astar_planner or preparedataset in the main audit.  The same metrics are computed on the REAL future of the same
window as a baseline, so every synthetic number can be read against what real ships do.

Per record (one synthetic window):
  integrity   fields, 15x6 finite future, source file exists, ego + 30 contiguous frames exist, held-out file leak
              (crc32 30 % eval split), duplicate keys
  kinematics  per-step speed == the real ship's per-step speed (construction), max speed, course change per step,
              lateral acceleration, heading rate, drift (course - heading), continuity with the real history
  labels      u / sway / yaw rate stored vs recomputed from positions + headings (nautical sign convention:
              velocityY +starboard, yawRate +clockwise); real AIS baseline for the same frames
  land        hull-edge clearance along the path (20 sub-points per 10 s step), contact, tier from the start
              clearance, tier-buffer compliance (with the approach corridor when the endpoint is inside the
              buffer), detour/open label from the straight line to the endpoint, inserted-island sanity
  traffic     distance to the other vessels' real positions at the same timestamps (the synthetic ego never
              reacted to them; reported, not a defect by itself)
  goal        endpoint vs the goal the generator aimed for (real goal x goal_scale, rotated by rot_deg)
Optional --loader-check N: N records per pool through the real training loader (AISScenarioDataset), comparing
ego_target with an independent ego-frame transform of the stored future (catches sign / frame / index bugs between
generation and training).

    python -m avoid_fixed.audit_synthetic --pools "/scratch/$USER/synthetic_*" --out runs/data_audit/synth_audit \
        --procs 16 [--limit-per-pool 200] [--loader-check 100] [--plots 6]
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

OBS, PRED = 15, 15
WIN = OBS + PRED
# ---- buffer rule, re-implemented from its written definition (not imported) ----
L_MIN, L_MAX, L_DEFAULT = 10.0, 450.0, 50.0
FLOOR_M, CONF_FLOOR_M = 100.0, 30.0
HOLDOUT_FRAC = 0.3
CROP_HALF_M = 8000.0
SUB = 20                    # sub-points per 10 s step for clearance checks
MOVING_MPS = 0.5           # steps slower than this are skipped for course-based metrics
TOL_M = 1.0                 # rule tolerance (m) before a point counts as a violation
LABEL_BAND_M = 2.0          # detour/open label disagreements within this band of the threshold are "borderline"

FLAG_HARD = ("schema", "src_missing", "window_missing", "holdout_leak", "land_contact", "rule_violation",
             "tier_mismatch", "label_mismatch", "speed_not_real", "overspeed", "turn_gt25deg", "start_jump",
             "label_sign_flipped", "island_bad", "src_unreadable")
FLAG_INFO = ("seed_map_error", "history_teleport", "length_defaulted", "accel_spike", "zigzag", "slow_ship",
             "goal_in_buffer", "anchor_heading_bad", "labels_differ_from_path", "label_borderline", "traffic_collision", "lat_acc_gt0.5", "drift_gt35deg", "far_from_intended_goal",
             "duplicate_key")


def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def eff_len(L):
    return L if (math.isfinite(L) and L_MIN <= L <= L_MAX) else L_DEFAULT


def buf(L, k):
    return max(k * L, FLOOR_M) if k >= 2 else max(L, CONF_FLOOR_M)


def tier_of(c, L):
    """c = hull-edge clearance of the start."""
    for k in (4.0, 2.0, 1.0):
        if c >= buf(L, k):
            return k
    return 0.0


def corridor_req(dist_end, B, gc):
    if gc >= B:
        return np.full_like(dist_end, B)
    g0 = max(gc, 0.0)
    T = max(2.0 * B, 200.0)
    return np.minimum(g0 + (B - g0) * np.clip(dist_end / T, 0.0, 1.0), B)


def is_holdout(path):
    return (zlib.crc32(os.path.basename(path).encode("utf-8")) % 10000) < int(round(HOLDOUT_FRAC * 10000))


# ---- independent XML reader ----
def _num(el, path, default=float("nan")):
    e = el.find(path)
    if e is None or e.text is None:
        return default
    try:
        return float(e.text)
    except ValueError:
        return default


def _state(el):
    t = el.find("time/exact")
    if t is None:
        t = el.find("time/intervalStart")
    return (int(float(t.text)), _num(el, "position/point/x"), _num(el, "position/point/y"),
            _num(el, "orientation/exact", 0.0), _num(el, "velocity/exact", 0.0), _num(el, "velocityY/exact", 0.0),
            _num(el, "yawRate/exact", 0.0))


def load_scene(path, meta=None):
    root = ET.parse(path).getroot()
    dt = float(root.get("timeStepSize", "nan"))
    if meta is not None:
        meta["bench"] = root.get("benchmarkID", "")
        tg = root.find("scenarioTags")
        meta["tags"] = ",".join(sorted(c.tag for c in tg)) if tg is not None else ""
        lat, lon = _num(root, "location/gpsLatitude"), _num(root, "location/gpsLongitude")
        meta["gps"] = (lat, lon) if (abs(lat) <= 90 and abs(lon) <= 180) else None
        meta["types"] = {}
    land = []
    for so in root.findall("staticObstacle"):
        for poly in so.iter("polygon"):
            pts = [(float(p.find("x").text), float(p.find("y").text)) for p in poly.findall("point")]
            if len(pts) >= 3:
                land.append(pts)
    ships = {}
    for do in root.findall("dynamicObstacle"):
        sid = int(do.get("id"))
        if meta is not None:
            meta["types"][sid] = (do.findtext("type") or "?").strip()
        L = _num(do, "shape/rectangle/length")
        W = _num(do, "shape/rectangle/width")
        by_t = {}
        init = do.find("initialState")
        if init is not None:
            s = _state(init)
            by_t[s[0]] = s                                  # initial state is authoritative on a repeated time
        tr = do.find("trajectory")
        if tr is not None:
            for st in tr.findall("state"):
                s = _state(st)
                by_t.setdefault(s[0], s)
        ships[sid] = (L, W, np.array([by_t[t] for t in sorted(by_t)], float))
    return dt, land, ships


def land_geom(land_pts, center, extra=None):
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import clip_by_rect
    x, y = center
    parts = []
    for pts in land_pts:
        try:
            g = clip_by_rect(Polygon(pts), x - CROP_HALF_M, y - CROP_HALF_M, x + CROP_HALF_M, y + CROP_HALF_M)
        except Exception:
            continue
        if not g.is_empty:
            parts.append(g)
    island = None
    if extra:
        for ring in extra:
            island = Polygon(ring)
            parts.append(island)
    if not parts:
        return None, island
    g = shapely.GeometryCollection(parts)
    shapely.prepare(g)
    return g, island


def dense(points, sub=SUB):
    a, b = points[:-1], points[1:]
    fr = np.linspace(0.0, 1.0, sub + 1)[1:]
    pts = (a[:, None] + fr[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    return np.vstack([points[:1], pts])


# ---- per-track metrics (used for the synthetic future and for the real future as baseline) ----
def track_metrics(anchor, hist_course, th_anchor, fut_xy, theta, u, v_naut, r_naut, dt, land, r_hull, L, tier_k,
                  ships_xy):
    import shapely
    m = {}
    steps = np.diff(np.vstack([anchor[None], fut_xy]), axis=0)
    spd = np.linalg.norm(steps, axis=1) / dt
    course = np.arctan2(steps[:, 1], steps[:, 0])
    turn = wrap(np.diff(np.concatenate([[hist_course], course])))
    moving = spd >= MOVING_MPS                       # course / drift are noise for a (nearly) stopped ship
    turn_ok = moving & np.concatenate([[True], moving[:-1]])
    m["max_speed"] = float(spd.max())
    m["max_turn_deg"] = float(np.degrees(np.abs(turn[turn_ok]).max())) if turn_ok.any() else 0.0
    m["max_lat_acc"] = float((spd * np.abs(turn) / dt)[turn_ok].max()) if turn_ok.any() else 0.0
    m["max_drift_deg"] = float(np.degrees(np.abs(wrap(course - theta))[moving].max())) if moving.any() else 0.0
    dth = wrap(np.diff(np.concatenate([[th_anchor], theta])))
    m["max_hdg_rate_dps"] = float(np.degrees(np.abs(dth).max() / dt))
    # labels recomputed from the path (CCW frame); stored are nautical: v_ccw = -v_naut, r_ccw = -r_naut
    vel = steps / dt
    c, s = np.cos(theta), np.sin(theta)
    u_p = vel[:, 0] * c + vel[:, 1] * s
    v_p = -vel[:, 0] * s + vel[:, 1] * c
    r_p = dth / dt
    m["err_u"] = float(np.abs(u - u_p).max())
    m["err_v"] = float(np.abs(-v_naut - v_p).max())
    m["err_r"] = float(np.abs(-r_naut - r_p).max())
    m["err_v_flipped"] = float(np.abs(v_naut - v_p).max())          # what a sway sign bug would look like
    m["err_r_flipped"] = float(np.abs(r_naut - r_p).max())
    if land is not None:
        path = np.vstack([anchor[None], fut_xy])
        dp = dense(path)
        d = shapely.distance(land, shapely.points(dp)) - r_hull
        m["min_clear"] = float(d.min())
        B = buf(L, tier_k) if tier_k > 0 else 0.0
        gc = float(shapely.distance(land, shapely.points(fut_xy[-1:]))[0]) - r_hull
        req = corridor_req(np.linalg.norm(dp - fut_xy[-1], axis=1), B, gc) if tier_k > 0 else np.zeros(len(dp))
        m["rule_margin"] = float((d - req).min())
        line = anchor[None] + np.linspace(0.0, 1.0, 201)[:, None] * (fut_xy[-1] - anchor)[None]
        m["line_clear_minus_B"] = float((shapely.distance(land, shapely.points(line)) - r_hull).min() - B)
    else:
        m["min_clear"], m["rule_margin"], m["line_clear_minus_B"] = float("inf"), float("inf"), float("inf")
    # traffic: other vessels' real positions at the same timestamps
    dmin = float("inf")
    coll = False
    for k, xy, Lo in ships_xy:
        dd = float(np.linalg.norm(fut_xy[k] - xy))
        if dd < dmin:
            dmin = dd
        if dd < 0.5 * (L + Lo):
            coll = True
    m["traffic_min_m"] = dmin
    m["traffic_collision"] = coll
    path_len = float(np.linalg.norm(steps, axis=1).sum())
    chord_v = fut_xy[-1] - anchor
    chord = float(np.linalg.norm(chord_v))
    m["path_over_chord"] = path_len / max(chord, 1e-6)
    # ---- data-centric descriptors ----
    m["speed_mean"] = float(spd.mean())
    m["speed_cv"] = float(spd.std() / max(spd.mean(), 1e-6))
    m["accel_max"] = float(np.abs(np.diff(spd)).max() / dt)
    m["chord_m"] = chord
    nrm = np.array([-chord_v[1], chord_v[0]]) / max(chord, 1e-6)
    m["lat_dev_max"] = float(np.abs((fut_xy - anchor) @ nrm).max()) if chord > 1.0 else 0.0
    t_ok = np.abs(turn[turn_ok]) if turn_ok.any() else np.zeros(1)
    m["total_turn_deg"] = float(np.degrees(t_ok.sum()))
    sig = np.sign(turn[turn_ok][np.abs(turn[turn_ok]) > math.radians(3.0)]) if turn_ok.any() else np.zeros(0)
    m["zigzag"] = int(np.sum(sig[1:] != sig[:-1])) if len(sig) > 1 else 0
    if land is not None:
        m["goal_clear"] = gc
        m["goal_in_buffer"] = bool(tier_k > 0 and gc < B)
    else:
        m["goal_clear"], m["goal_in_buffer"] = float("inf"), False
    c_, s_ = math.cos(-hist_course), math.sin(-hist_course)
    rel = fut_xy - anchor
    m["shape"] = np.round(np.stack([c_ * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c_ * rel[:, 1]], 1), 1).ravel().tolist()
    return m, spd


def source_group(src, meta):
    """Coverage unit: the AIS day for coastal batches (file name ais-YYYY-MM-DD_...), else a 0.5 deg GPS cell, else the
    generator batch of benchmarkID (ZAM_Batch-743_1_T-1 -> Batch-743)."""
    import re
    b = os.path.basename(src)
    m = re.match(r"ais-(\d{4}-\d{2}-\d{2})", b)
    if m:
        return "day:" + m.group(1)
    if meta.get("gps"):
        lat, lon = meta["gps"]
        return f"gps:{math.floor(lat * 2) / 2:.1f},{math.floor(lon * 2) / 2:.1f}"
    m = re.search(r"(Batch-\d+)", meta.get("bench", "") or "")
    return ("batch:" + m.group(1)) if m else "file:" + b


def window_context(src, meta, ships, ego_id, sf, st, anchor, dt):
    L_raw = float(ships[ego_id][0])
    t_a = int(st[OBS - 1, 0])
    n3 = 0
    for sid, (Lo, _, arr) in ships.items():
        if sid == ego_id or len(arr) == 0:
            continue
        hit = arr[arr[:, 0] == t_a]
        if len(hit) and np.linalg.norm(hit[0, 1:3] - anchor) < 3000.0:
            n3 += 1
    hs = np.linalg.norm(np.diff(st[:OBS, 1:3], axis=0), axis=1) / dt
    return {"src": os.path.basename(src), "ego": ego_id, "start": sf, "group": source_group(src, meta),
            "tags": meta.get("tags", ""), "type": meta.get("types", {}).get(ego_id, "?"),
            "L_raw": L_raw, "L": eff_len(L_raw), "L_default": not (math.isfinite(L_raw) and L_MIN <= L_raw <= L_MAX),
            "traffic_n3km": n3, "hist_speed_max": float(hs.max()), "hist_speed_mean": float(hs.mean())}


def add_noise_flags(F, ms, mr, ctx, P, dt):
    """Label-noise / data-quality flags beyond the hard checks (all informational)."""
    if mr is not None and mr["min_clear"] < 0.0:
        F.append("seed_map_error")            # the REAL track of this window crosses land: map wrong around here
    if ctx["hist_speed_max"] > 25.0:
        F.append("history_teleport")          # AIS position jump in the real history the model conditions on
    if ctx["L_default"]:
        F.append("length_defaulted")          # AIS length implausible -> 50 m default drives the buffer
    if ms["accel_max"] > 0.3:
        F.append("accel_spike")               # per-step speed change > 0.3 m/s^2 (inherited AIS speed noise)
    if ms["zigzag"] >= 4:
        F.append("zigzag")
    if ms["speed_mean"] < 1.0:
        F.append("slow_ship")
    if ms.get("goal_in_buffer"):
        F.append("goal_in_buffer")


def audit_group(args):
    src, recs = args
    out = []
    meta = {}
    try:
        dt, land_pts, ships = load_scene(src, meta)
    except Exception as exc:
        for r in recs:
            out.append({"pool": r["_pool"], "id": r.get("id"), "flags": ["src_missing" if not os.path.isfile(src)
                                                                         else "src_unreadable"],
                        "err": str(exc)[:200]})
        return out
    for r in recs:
        res = {"pool": r["_pool"], "id": r.get("id"), "kind": r.get("kind"), "tier": r.get("tier"),
               "rot": r.get("rot_deg", 0.0), "scale": r.get("goal_scale", 1.0), "flags": []}
        F = res["flags"]
        try:
            fut = np.asarray(r["fut"], float)
            if fut.shape != (PRED, 6) or not np.all(np.isfinite(fut)) or r.get("kind") not in ("open", "detour"):
                F.append("schema")
                out.append(res)
                continue
            ego = ships.get(int(r["ego"]))
            sf = int(r["start_frame"])
            if ego is None or sf < 0 or sf + WIN > len(ego[2]):
                F.append("window_missing")
                out.append(res)
                continue
            st = ego[2][sf:sf + WIN]
            if np.any(np.diff(st[:, 0]) != 1):
                F.append("window_missing")
                out.append(res)
                continue
            if is_holdout(src):
                F.append("holdout_leak")
            L = eff_len(float(ego[0]))
            r_h = 0.5 * L
            P = st[:, 1:3]
            anchor = P[OBS - 1]
            hist_course = math.atan2(*(P[OBS - 1] - P[OBS - 2])[::-1]) if np.linalg.norm(P[OBS - 1] - P[OBS - 2]) > 1.0 \
                else st[OBS - 1, 3]
            land, island = land_geom(land_pts, anchor, r.get("inserted_land"))
            import shapely
            c0 = float(shapely.distance(land, shapely.points(anchor[None]))[0]) - r_h if land is not None else float("inf")
            tier = tier_of(c0, L)
            res["tier_recomputed"] = tier
            res["start_clear"] = c0
            if r.get("tier") is not None and float(r["tier"]) != tier:
                F.append("tier_mismatch")
            if r.get("L_eff") is not None and abs(float(r["L_eff"]) - L) > 0.6:
                F.append("schema")
            t_lo = int(st[0, 0])
            ships_xy = []
            for sid, (Lo, _, arr) in ships.items():
                if sid == int(r["ego"]) or len(arr) == 0:
                    continue
                tt = {int(a[0]): a for a in arr}
                for k in range(PRED):
                    a = tt.get(t_lo + OBS + k)
                    if a is not None:
                        ships_xy.append((k, a[1:3], eff_len(float(Lo))))
            tk = tier if tier > 0 else 0.0
            res["ctx"] = window_context(src, meta, ships, int(r["ego"]), sf, st, anchor, dt)
            ms, spd = track_metrics(anchor, hist_course, st[OBS - 1, 3], fut[:, :2], fut[:, 2], fut[:, 3], fut[:, 4], fut[:, 5], dt,
                                    land, r_h, L, tk, ships_xy)
            mr, spd_r = track_metrics(anchor, hist_course, st[OBS - 1, 3], P[OBS:], st[OBS:, 3], st[OBS:, 4], st[OBS:, 5], st[OBS:, 6],
                                      dt, land if island is None else land_geom(land_pts, anchor)[0], r_h, L, tk,
                                      ships_xy)
            res["syn"], res["real"] = ms, mr
            # ---- hard checks ----
            if np.max(np.abs(spd - spd_r) / np.maximum(spd_r, 0.5)) > 0.02:
                F.append("speed_not_real")
            if ms["max_speed"] > 25.0:
                F.append("overspeed")
            if ms["max_turn_deg"] > 25.0:
                F.append("turn_gt25deg")
            if abs(float(wrap(fut[0, 2] - st[OBS - 1, 3]))) > math.radians(45.0):
                F.append("start_jump")
            # the REAL ship's AIS heading at the anchor vs its own history course (garbage heading -> the synthetic
            # heading cannot connect smoothly; inherited from the source, not made by the generator)
            if np.linalg.norm(P[OBS - 1] - P[OBS - 2]) / dt >= MOVING_MPS and \
                    abs(float(wrap(hist_course - st[OBS - 1, 3]))) > math.radians(30.0):
                F.append("anchor_heading_bad")
            if ms["min_clear"] < 0.0:
                F.append("land_contact")
            if tk > 0 and ms["rule_margin"] < -TOL_M:
                F.append("rule_violation")
            lab = "detour" if ms["line_clear_minus_B"] < 0.0 else "open"
            if lab != r["kind"]:
                F.append("label_borderline" if abs(ms["line_clear_minus_B"]) < LABEL_BAND_M else "label_mismatch")
            if island is not None:
                hist_d = float(island.distance(shapely.LineString(P[:OBS]))) - r_h
                if not island.is_valid or island.contains(shapely.Point(*anchor)) or hist_d < 0.0:
                    F.append("island_bad")
                res["island_hist_clear"] = hist_d
            # labels: the stored u / sway / yaw rate should describe the stored path (clean-teacher pools), or at
            # least not fit it better with the opposite sign (a sign bug)
            if ms["err_u"] > 0.3 or ms["err_v"] > 0.3 or ms["err_r"] > 0.01:
                F.append("labels_differ_from_path")
            if (ms["err_v"] > 0.2 and ms["err_v_flipped"] < 0.5 * ms["err_v"]) or \
                    (ms["err_r"] > 0.005 and ms["err_r_flipped"] < 0.5 * ms["err_r"]):
                F.append("label_sign_flipped")
            # ---- info ----
            add_noise_flags(F, ms, mr, res["ctx"], P, dt)
            if ms["traffic_collision"]:
                F.append("traffic_collision")
            if ms["max_lat_acc"] > 0.5:
                F.append("lat_acc_gt0.5")
            if ms["max_drift_deg"] > 35.0:
                F.append("drift_gt35deg")
            rot = math.radians(float(r.get("rot_deg", 0.0) or 0.0))
            rel = (P[-1] - anchor) * float(r.get("goal_scale", 1.0) or 1.0)
            c, s = math.cos(rot), math.sin(rot)
            goal = anchor + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
            res["goal_err_rel"] = float(np.linalg.norm(fut[-1, :2] - goal) / max(np.linalg.norm(goal - anchor), 1.0))
            if res["goal_err_rel"] > 0.5:
                F.append("far_from_intended_goal")
        except Exception as exc:
            F.append("schema")
            res["err"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        out.append(res)
    return out


# ---- optional: through the real training loader ----
def loader_check(records, n, seed=0):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import tempfile
    from avoid_fixed.preparedataset import AISScenarioDataset
    empty = tempfile.mkdtemp(prefix="audit_empty_")
    ds = AISScenarioDataset(scenario_dir=empty, obs_frames=OBS, pred_frames=PRED, max_agents=10, max_polylines=20,
                            index_cache_file=os.path.join(empty, "c.pkl"))
    rng = random.Random(seed)
    by_pool = defaultdict(list)
    for r in records:
        by_pool[r["_pool"]].append(r)
    out = {}
    for pool, rs in by_pool.items():
        pick = rng.sample(rs, min(n, len(rs)))
        errs = defaultdict(list)
        fails = 0
        for r in pick:
            ds.index_map = [{"file_path": r["src"], "ego_id": int(r["ego"]), "start_frame": int(r["start_frame"]),
                             "start_time": None, "category": "coastal", "syn_id": r["id"], "kind": r.get("kind"),
                             "syn_future": np.asarray(r["fut"], dtype=np.float32),
                             "extra_land": r.get("inserted_land")}]
            try:
                smp = ds[0]
                _, _, ships = load_scene(r["src"])
                st = ships[int(r["ego"])][2][int(r["start_frame"]):int(r["start_frame"]) + WIN]
                ax, ay, ath = st[OBS - 1, 1], st[OBS - 1, 2], st[OBS - 1, 3]
                fut = np.asarray(r["fut"], float)
                c, s = math.cos(-ath), math.sin(-ath)
                dx, dy = fut[:, 0] - ax, fut[:, 1] - ay
                exp_xy = np.stack([c * dx - s * dy, s * dx + c * dy], 1)
                # velocity: stored body (u, v_naut) -> world with sway +port = -v_naut -> anchor frame
                th = fut[:, 2]
                u, vp = fut[:, 3], -fut[:, 4]
                vxw, vyw = u * np.cos(th) - vp * np.sin(th), u * np.sin(th) + vp * np.cos(th)
                exp_v = np.stack([c * vxw - s * vyw, s * vxw + c * vyw], 1)
                tgt = smp["ego_target"].numpy()
                errs["pos_m"].append(float(np.abs(tgt[:, :2] - exp_xy).max()))
                errs["vel_mps"].append(float(np.abs(tgt[:, 2:4] - exp_v).max()))
                errs["rel_heading_rad"].append(float(np.abs(wrap(tgt[:, 4] - wrap(th - ath))).max()))
                errs["yaw_rate"].append(float(np.abs(tgt[:, 5] - (-fut[:, 5])).max()))
                errs["goal_m"].append(float(np.abs(smp["local_goal"].numpy() - exp_xy[-1]).max()))
                if not bool(smp["agent_future_mask"].all()):
                    errs["agent_future_visible"].append(1.0)
            except Exception as exc:
                fails += 1
                errs["exceptions"].append(f"{type(exc).__name__}: {str(exc)[:120]}")
        out[pool] = {"n": len(pick), "loader_exceptions": fails,
                     **{k: (float(np.max(v)) if v and not isinstance(v[0], str) else v[:3]) for k, v in errs.items()}}
    return out


# ---- aggregation ----
def q(vals, ps=(50, 95, 99)):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return {f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps} | {"max": round(float(v.max()), 3)}


def pct(bools):
    return round(100.0 * float(np.mean(bools)), 2) if len(bools) else None


def summarise(results, dup_counts):
    pools = defaultdict(list)
    for r in results:
        pools[r["pool"]].append(r)
    summ = {}
    for pool, rs in sorted(pools.items()):
        n = len(rs)
        fl = Counter(f for r in rs for f in set(r["flags"]))
        hard_bad = sum(1 for r in rs if any(f in FLAG_HARD for f in r["flags"]))
        ok = [r for r in rs if "syn" in r]
        mk = ("max_turn_deg", "max_lat_acc", "max_drift_deg", "max_hdg_rate_dps", "min_clear", "rule_margin",
              "err_u", "err_v", "err_r", "err_v_flipped", "err_r_flipped", "traffic_min_m", "path_over_chord")
        summ[pool] = {
            "records": n, "records_with_hard_failure": hard_bad,
            "hard_failure_pct": round(100.0 * hard_bad / max(n, 1), 3),
            "flags": {f: fl.get(f, 0) for f in FLAG_HARD + FLAG_INFO if fl.get(f, 0)} | (
                {"duplicate_key": dup_counts.get(pool, 0)} if dup_counts.get(pool) else {}),
            "kind": dict(Counter(r.get("kind") for r in rs)),
            "synthetic": {k: q([r["syn"][k] for r in ok]) for k in mk},
            "real_same_windows": {k: q([r["real"][k] for r in ok]) for k in mk},
            "real_baseline_rule_violation_pct": pct([r["real"]["rule_margin"] < -TOL_M for r in ok
                                                     if r.get("tier_recomputed", 0) > 0]),
            "synthetic_labels_differ_from_path_pct": pct(["labels_differ_from_path" in r["flags"] for r in ok]),
            "real_labels_differ_from_path_pct": pct([r["real"]["err_u"] > 0.3 or r["real"]["err_v"] > 0.3
                                                     or r["real"]["err_r"] > 0.01 for r in ok]),
            "real_baseline_land_contact_pct": round(100.0 * np.mean([r["real"]["min_clear"] < 0 for r in ok]), 2)
            if ok else None,
            "real_baseline_traffic_collision_pct": round(100.0 * np.mean([r["real"]["traffic_collision"] for r in ok]), 2)
            if ok else None,
            "start_jump_with_bad_anchor_heading": sum(1 for r in rs if "start_jump" in r["flags"]
                                                      and "anchor_heading_bad" in r["flags"]),
            "goal_err_rel": q([r.get("goal_err_rel") for r in ok]),
            "goal_err_rel_by_kind": {k: q([r.get("goal_err_rel") for r in ok if r.get("kind") == k])
                                     for k in ("open", "detour")},
        }
    return summ


def plot_cases(results, recs_by_id, out_dir, per_pool):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from shapely.geometry import Polygon
    except Exception as exc:
        print(f"[audit] plots skipped: {exc}", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(1)
    pools = defaultdict(list)
    for r in results:
        pools[r["pool"]].append(r)
    for pool, rs in pools.items():
        bad = sorted([r for r in rs if any(f in FLAG_HARD for f in r["flags"]) and "syn" in r],
                     key=lambda r: r["syn"]["rule_margin"])[:per_pool]
        good = rng.sample([r for r in rs if not r["flags"] and "syn" in r], min(per_pool, sum(1 for r in rs if not r["flags"] and "syn" in r)))
        for tag, sel in (("flagged", bad), ("ok", good)):
            for r in sel:
                rec = recs_by_id[(pool, r["id"])]
                try:
                    _, land_pts, ships = load_scene(rec["src"])
                    st = ships[int(rec["ego"])][2][int(rec["start_frame"]):int(rec["start_frame"]) + WIN]
                    P = st[:, 1:3]
                    fut = np.asarray(rec["fut"], float)
                    a = P[OBS - 1]
                    fig, ax = plt.subplots(figsize=(6, 6))
                    for pts in land_pts:
                        pg = np.asarray(pts)
                        if np.min(np.linalg.norm(pg - a, axis=1)) < 6000:
                            ax.fill(pg[:, 0], pg[:, 1], color="0.75")
                    for ring in rec.get("inserted_land") or []:
                        pg = np.asarray(ring)
                        ax.fill(pg[:, 0], pg[:, 1], color="tan")
                    ax.plot(P[:OBS, 0], P[:OBS, 1], "k.-", lw=1, label="history")
                    ax.plot(P[OBS - 1:, 0], P[OBS - 1:, 1], "b--", lw=1, label="real future")
                    ax.plot(np.r_[a[0], fut[:, 0]], np.r_[a[1], fut[:, 1]], "r.-", lw=1.5, label="synthetic")
                    allp = np.vstack([P, fut[:, :2]])
                    c = allp.mean(0)
                    h = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])) * 0.75 + 600
                    ax.set_xlim(c[0] - h, c[0] + h)
                    ax.set_ylim(c[1] - h, c[1] + h)
                    ax.set_aspect("equal")
                    ax.legend(fontsize=7)
                    ax.set_title(f"{pool} {r['id']} {r['kind']} tier {r.get('tier')}\nflags={','.join(r['flags'][:4]) or 'none'} "
                                 f"margin={r['syn']['rule_margin']:.0f} m", fontsize=8)
                    fig.savefig(os.path.join(out_dir, f"{pool}_{tag}_{r['id']}.png"), dpi=90)
                    plt.close(fig)
                except Exception as exc:
                    print(f"[audit] plot {r['id']} failed: {exc}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True, help="glob(s), comma separated, of synthetic pool dirs (refs_*.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--limit-per-pool", type=int, default=0, help="random sample per pool (0 = all)")
    ap.add_argument("--loader-check", type=int, default=0, help="records per pool through the training loader")
    ap.add_argument("--plots", type=int, default=0, help="flagged + ok example plots per pool")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-centric", type=int, default=1, help="1: dataset-level analysis (audit_dataset.py)")
    ap.add_argument("--ref-dirs", type=str, default="",
                    help="scenario dirs (comma or ';' separated, globs ok) for the real train / held-out reference; "
                         "default: the source dirs of the audited pools")
    ap.add_argument("--ref-files", type=int, default=1200, help="reference files per dir and split")
    ap.add_argument("--ref-windows", type=int, default=3, help="reference windows per file")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    records, dup_counts = [], Counter()
    rng = random.Random(args.seed)
    for d in sorted({x for pat in args.pools.replace(";", ",").split(",") if pat.strip() for x in glob.glob(pat.strip())}):
        files = sorted(glob.glob(os.path.join(d, "refs_*.jsonl")))
        if not files:
            continue
        pool = os.path.basename(d.rstrip("/")).replace("synthetic_", "")
        rs, seen, bad_lines = [], set(), 0
        for f in files:
            with open(f) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        bad_lines += 1
                        continue
                    key = (os.path.basename(str(r.get("src"))), r.get("ego"), r.get("start_frame"),
                           round(float(r.get("rot_deg", 0.0) or 0.0), 1), round(float(r.get("goal_scale", 1.0) or 1.0), 2),
                           hashlib.md5(json.dumps(r.get("inserted_land")).encode()).hexdigest()[:8])
                    if key in seen:
                        dup_counts[pool] += 1
                    seen.add(key)
                    r["_pool"] = pool
                    rs.append(r)
        if args.limit_per_pool and len(rs) > args.limit_per_pool:
            rs = rng.sample(rs, args.limit_per_pool)
        print(f"[audit] {pool}: {len(rs)} records ({bad_lines} unparsable lines, {dup_counts[pool]} duplicate keys)",
              flush=True)
        records.extend(rs)
    groups = defaultdict(list)
    for r in records:
        groups[str(r.get("src"))].append(r)
    items = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    print(f"[audit] {len(records)} records from {len(items)} source files, {args.procs} processes", flush=True)
    results = []
    with Pool(args.procs) as pool:
        for i, out in enumerate(pool.imap_unordered(audit_group, items, chunksize=4)):
            results.extend(out)
            if (i + 1) % 500 == 0:
                print(f"[audit] {i + 1}/{len(items)} files, {len(results)} records, {time.time() - t0:.0f}s", flush=True)
    summ = summarise(results, dup_counts)
    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "pools_glob": args.pools,
              "limit_per_pool": args.limit_per_pool, "tolerance_m": TOL_M, "sub_points_per_step": SUB,
              "pools": summ}
    if args.loader_check:
        try:
            report["loader_check"] = loader_check(records, args.loader_check, args.seed)
        except Exception as exc:
            report["loader_check"] = {"error": f"{type(exc).__name__}: {exc}"}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    with open(os.path.join(args.out, "flagged.jsonl"), "w") as fh:
        for r in results:
            if r["flags"]:
                fh.write(json.dumps({k: v for k, v in r.items() if k not in ("real",)}, default=float) + "\n")
    lines = ["| pool | records | hard-fail % | contact | rule viol | tier mism | label mism | speed≠real | turn>25° | "
             "label sign flip | traffic coll (syn / real %) |", "|" + "---|" * 11]
    for p, s in summ.items():
        f = s["flags"]
        tc = 100.0 * f.get("traffic_collision", 0) / max(s["records"], 1)
        lines.append(f"| {p} | {s['records']} | {s['hard_failure_pct']} | {f.get('land_contact', 0)} | "
                     f"{f.get('rule_violation', 0)} | {f.get('tier_mismatch', 0)} | {f.get('label_mismatch', 0)} | "
                     f"{f.get('speed_not_real', 0)} | {f.get('turn_gt25deg', 0)} | {f.get('label_sign_flipped', 0)} | "
                     f"{tc:.2f} / {s['real_baseline_traffic_collision_pct']} |")
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(json.dumps({p: {"flags": s["flags"], "syn_err_v": s["synthetic"]["err_v"],
                          "syn_err_v_flipped": s["synthetic"]["err_v_flipped"]} for p, s in summ.items()},
                     default=float), flush=True)
    if "loader_check" in report:
        print("[audit] loader check:", json.dumps(report["loader_check"], default=float), flush=True)
    if args.plots:
        recs_by_id = {(r["_pool"], r.get("id")): r for r in records}
        plot_cases(results, recs_by_id, os.path.join(args.out, "plots"), args.plots)
    if args.data_centric:
        from avoid_fixed import audit_dataset
        ref_dirs = [x for x in args.ref_dirs.replace(";", ",").split(",") if x.strip()] or \
            sorted({os.path.dirname(str(r.get("src"))) for r in records})
        audit_dataset.run(results, ref_dirs, args.out, procs=args.procs, ref_files=args.ref_files,
                          ref_windows=args.ref_windows, seed=args.seed, plots=bool(args.plots))
    print(f"[audit] done in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
