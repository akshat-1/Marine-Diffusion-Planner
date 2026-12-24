#!/usr/bin/env python3
"""Rollout XMLs (rollouts_to_xml.py) -> a refs-style mid-training pool of windows that TEACH something.

Every rollout XML holds the ego's 15 real history states followed by the base model's accepted closed-loop rollout,
plus a ``<!-- synth_rollout:{...} -->`` comment (route, per-step A* stage targets, goal, tier, rule buffer, ...).
For each 15 + 15 window of that ego only (plan v2, 2026-12-21: keep ONLY windows where land shapes the motion):

  off         rule buffer B + hull radius (m)
  turn        max over the 15 label steps of |heading - anchor heading| and |course - anchor course| (deg)
  land_m      min land distance of the label path (m);  margin = land_m - off
  obstruct_m  min land distance of the constant-velocity continuation of the anchor velocity over --obstruct-steps
              (clipped to --obstruct-max-m, inside the 2 km map) minus off;  < 0 means going straight enters the buffer

Dropped (hard): no land within the 2 km map crop of the anchor; kinematic artefacts (a one-step course change >
--max-jump deg, or course vs stored heading > --max-slip deg, on any moving history/label step: replanned chunks
near the buffer jumped up to 90 deg in one 10 s step); label margin < -tol.
Categories:
  obstruct    obstruct_m < 0, turn >= --turn-min and land_m > the straight-ahead clearance (the label turns AWAY)
  guide       not obstruct, fwd_land_m <= --guide-k * off and turn >= --turn-min (land beside the path shapes the
              curve); fwd_land_m counts only label points whose nearest land is ahead of / abeam the anchor
              (x >= -off / 2 in the anchor heading frame) -- land behind the ship does not shape its path
  coast       straight run (turn < --turn-min) with fwd_land_m <= --guide-k * off: replayed at --coast-frac of the kept
              windows so the model does not learn "turn whenever land is near"; level 0
  (dropped)   everything else: curves with no land near (route-only turns), open-water straights
Level (curriculum): 0 = guide / coast; 1 = obstruct; 2 = obstruct with turn >= 45 deg, obstruct_m < -B, tier <= 1,
or an onset (anchor inside the real history: the start turn).  All windows at stride 1 (kept ones are scarce).

Two rows per kept window (user decision 2026-12-21, both goal labels, tagged):
  tag "syn"       goal = label endpoint (the real-data / eval contract)
  tag "waypoint"  goal = the A* waypoint goal the model was given at that step: the point at the speed-matched
                  distance clip(15 dt v, 100, 450) m along anchor -> stage target -> later route nodes (the goal itself
                  when closer), as synth_rollout.RouteGuide.carrot computes it.  Dropped when its bearing is more than
                  --wp-max-off deg from the label endpoint's (the label did not head for it)
kind = "island_rollout" for rollouts with an inserted island (synth_rollout --insert-island), else "real_rollout".

Output (--out-dir): refs_<shard>.jsonl (one line per row, read by mixed_data.SyntheticPool) and stats_<shard>.json;
``--merge`` writes POOL.json with the totals of every stats_*.json.

    python -m avoid_fixed.build_rollout_pool --xml-dirs DIR [DIR ...] --out-dir POOL --shard 0 --num-shards 16
    python -m avoid_fixed.build_rollout_pool --out-dir POOL --merge
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

META_RE = re.compile(r"<!-- synth_rollout:(\{.*?\}) -->", re.S)
OBS = PRED = 15


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def file_shard(name, n):
    return int(hashlib.md5(os.path.basename(name).encode()).hexdigest(), 16) % n


def carrot(anchor, tgt, route, goal, dist):
    """synth_rollout.RouteGuide.carrot on the stored route: point ``dist`` along anchor -> tgt -> later route nodes."""
    anchor, tgt, goal = np.asarray(anchor, float), np.asarray(tgt, float), np.asarray(goal, float)
    if float(np.linalg.norm(goal - anchor)) <= dist:
        return goal
    chain = [anchor, tgt]
    k = next((j for j, p in enumerate(route) if np.linalg.norm(np.asarray(p, float) - tgt) < 1.0), None)
    if k is not None:
        chain += [np.asarray(p, float) for p in route[k + 1:]]
    left = float(dist)
    for a, b in zip(chain, chain[1:]):
        seg = float(np.linalg.norm(b - a))
        if seg >= left and seg > 1e-9:
            return a + (b - a) * (left / seg)
        left -= seg
    return chain[-1]


def densify(pts, n_sub=4):
    """Polyline -> points every 1/n_sub segment (the rule is checked on sub-points, as in synth_rollout)."""
    pts = np.asarray(pts, float)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        t = np.linspace(0.0, 1.0, n_sub + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out, axis=0)


class Land:
    """Union of the scenario's land near the ego track; vectorised point distances (shapely 2)."""

    def __init__(self, static_obstacles, center, radius_m):
        import shapely
        from shapely.geometry import Point
        from shapely.ops import unary_union
        from .preparedataset import _obstacle_geometry
        area = Point(*center).buffer(radius_m)
        geoms = []
        for o in static_obstacles:
            g = _obstacle_geometry(o)
            if g is not None and not g.is_empty and g.intersects(area):
                geoms.append(g)
        self.geom = unary_union(geoms) if geoms else None
        self._shapely = shapely

    def dist(self, pts):
        pts = np.asarray(pts, float)
        if self.geom is None:
            return np.full(len(pts), np.inf)
        return self._shapely.distance(self.geom, self._shapely.points(pts))

    def forward_dist(self, pts, anchor, heading, behind_m):
        """Min distance of ``pts`` to land, counting only points whose nearest land lies ahead of / abeam the anchor
        (x >= -behind_m in the anchor heading frame): land behind the ship does not shape its path."""
        pts = np.asarray(pts, float)
        if self.geom is None or not len(pts):
            return float("inf")
        sp = self._shapely
        q = sp.points(pts)
        d = sp.distance(self.geom, q)
        near = sp.get_coordinates(sp.shortest_line(self.geom, q)).reshape(len(pts), 2, 2)[:, 0]
        x = (near - np.asarray(anchor, float)) @ np.array([math.cos(heading), math.sin(heading)])
        d = np.where(x >= -behind_m, d, np.inf)
        return float(d.min())

    def chord_land_m(self, a, b):
        """Length (m) of the straight segment a -> b lying on land (plan v3 'goal blocked')."""
        from shapely.geometry import LineString
        if self.geom is None:
            return 0.0
        try:
            return float(self.geom.intersection(LineString([tuple(a), tuple(b)])).length)
        except Exception:                                    # noqa: BLE001
            return 0.0


CHORD_MIN_M = 15.0           # plan v3: >= 15 m of land on the straight line start -> goal (freeze_windows CHECK)
GOAL_SEEN_M = 449.0          # the trainer clamps goals to norm 4.5 x 100 m (clamp_normalized_goal)


def windows_for(path, args):
    """Rows (dict) for one rollout XML, and a per-file stats Counter."""
    from commonocean.common.file_reader import CommonOceanFileReader
    from .preparedataset import _ordered_states
    from .buffer_rule import hull_radius
    C = collections.Counter()
    txt = open(path, encoding="utf-8").read()
    m = META_RE.search(txt)
    if not m:
        C["no_meta"] += 1
        return [], [], C
    meta = json.loads(m.group(1))
    sc, _ = CommonOceanFileReader(path).open()
    ego = sc.obstacle_by_id(int(meta["ego"]))
    if ego is None:
        C["no_ego"] += 1
        return [], [], C
    st = _ordered_states(ego)
    P = np.array([s.position[:2] for s in st], float)
    H = np.array([float(getattr(s, "orientation", 0.0)) for s in st], float)
    stp = np.diff(P, axis=0)
    moving = np.linalg.norm(stp, axis=1) / float(sc.dt) >= 1.0
    cog = np.arctan2(stp[:, 1], stp[:, 0])                      # course of step i -> i+1
    slip = np.degrees(np.abs(wrap(cog - H[:-1]))) * moving      # course vs heading
    jump = np.r_[0.0, np.degrees(np.abs(wrap(np.diff(cog)))) * (moving[1:] & moving[:-1])]
    bad_step = (slip > args.max_slip) | (jump > args.max_jump)
    n_hist = int(meta.get("history_states", OBS))
    n_roll = int(meta.get("rollout_states", len(P) - n_hist))
    if n_hist != OBS or len(P) != n_hist + n_roll or n_roll < PRED:
        C["bad_layout"] += 1
        return [], [], C
    dt = float(sc.dt)
    B = float(meta["rule_B"])
    L_eff = float(meta["L_eff"])
    off = B + hull_radius(L_eff)
    route = [np.asarray(p, float) for p in meta.get("route") or []]
    targets = meta.get("stage_targets") or []
    goal = np.asarray(meta["goal"], float)
    tier = float(meta.get("tier") or 0.0)
    ratio = float(meta.get("path_ratio") or 1.0)
    v_hist = float(np.median(np.linalg.norm(np.diff(P[:OBS], axis=0), axis=1))) / dt
    d_goal = float(np.clip(15.0 * dt * v_hist, 100.0, 450.0))
    lo, hi = P.min(0), P.max(0)
    land = Land(sc.static_obstacles, (lo + hi) / 2.0, 0.5 * float(np.linalg.norm(hi - lo)) + off + 3000.0)
    kind = "island_rollout" if meta.get("inserted_island") else "real_rollout"
    # plan v3 dot islands: the waypoint row's goal is the DIRECT goal (anchor -> far goal behind the island, capped at
    # what the model sees), not the A* carrot that already goes round the island; the label is the detour.
    dot = bool(meta.get("dot_island")) or args.direct_goal == "all" or \
        (args.direct_goal == "islands" and kind == "island_rollout")
    n_cv = int(args.obstruct_steps)
    keep, coast = [], []
    detour = bool(getattr(args, "detour_cover", 0)) and args.levels == "v3"
    cand = []                                             # detour mode: non-blocked windows, chosen after the loop
    for s in range(0, n_roll - PRED + 1):
        onset = s < OBS
        a = s + OBS - 1                                   # anchor (last observed state)
        lab = P[a + 1:a + 1 + PRED]
        if bad_step[s:a + PRED].any():                    # steps of history + label (s .. a+15)
            C["kinematic_slip"] += 1
            continue
        if float(land.dist(P[a:a + 1])[0]) > args.map_radius:
            C["no_map_land"] += 1
            continue
        c_a = cog[a - 1]                                  # course into the anchor
        turn = float(np.degrees(max(np.max(np.abs(wrap(H[a + 1:a + 1 + PRED] - H[a]))),
                                    np.max(np.abs(wrap(cog[a:a + PRED] - c_a)) * moving[a:a + PRED]))))
        v = P[a] - P[a - 1]
        nv = float(np.linalg.norm(v))
        k_cv = np.arange(1, n_cv + 1)[:, None] * v[None, :]
        if nv * n_cv > args.obstruct_max_m and nv > 1e-9:
            k_cv = k_cv[np.linalg.norm(k_cv, axis=1) <= args.obstruct_max_m]
        cv = P[a] + k_cv if len(k_cv) else P[a:a + 1]
        d_cv = float(land.dist(densify(np.vstack([P[a], cv]))).min())
        lab_d = densify(np.vstack([P[a], lab]))
        land_m = float(land.dist(lab_d).min())
        fwd_m = land.forward_dist(lab_d, P[a], H[a], 0.5 * off)
        margin = land_m - off
        if margin < -args.margin_tol:
            C["label_violates"] += 1                      # never expected (rollout steps were checked); drop
            continue
        obstruct_m = d_cv - off
        turning = turn >= args.turn_min
        v3 = args.levels == "v3"
        chord_m = land.chord_land_m(P[a], lab[-1]) if v3 else 0.0
        g_dir = None
        if dot:                                           # direct goal: anchor -> far goal, as the model sees it
            dg = goal - P[a]
            ng = float(np.linalg.norm(dg))
            if ng > 1e-6:
                g_dir = P[a] + dg * (min(ng, GOAL_SEEN_M) / ng)
                if float(land.dist(g_dir[None])[0]) < off:      # a goal the model sees must be in free water
                    g_dir = None
                    C["direct_goal_in_buffer"] += 1
                else:
                    chord_m = max(chord_m, land.chord_land_m(P[a], g_dir))
        if v3 and chord_m >= CHORD_MIN_M:
            cat, level = "blocked", 2
        elif detour:
            cat, level = "detour", 2                      # kept only if it covers a turn of a detour rollout
        elif v3 and (kind == "island_rollout" or args.only_blocked):
            C["drop_island_not_blocked" if kind == "island_rollout" else "drop_not_blocked"] += 1
            continue
        elif v3 and obstruct_m < 0.0 and turning and land_m > d_cv:
            cat, level = "obstruct", 1
        elif obstruct_m < 0.0 and turning and land_m > d_cv:
            cat = "obstruct"
            level = 2 if (turn >= args.hard_turn or obstruct_m < -B or (0 < tier <= 1) or onset) else 1
        elif fwd_m <= args.guide_k * off and turning:
            cat, level = "guide", 0
        elif fwd_m <= args.guide_k * off:
            cat, level = "coast", 0
        else:
            C["drop_curve_no_land" if turning else "drop_open_straight"] += 1
            continue
        row = dict(src=os.path.abspath(path), ego=int(meta["ego"]), start_frame=int(s), rollout=meta["id"],
                   level=level, cat=cat, onset=bool(onset), turn=round(turn, 2), land_m=round(land_m, 1),
                   fwd_land_m=round(fwd_m, 1),
                   obstruct_m=round(obstruct_m, 1), margin=round(margin, 1), off=round(off, 1), rule_B=B,
                   L_eff=L_eff, tier=tier, speed_mean=round(v_hist, 3), kind=kind)
        if v3:
            row.update(chord_land_m=round(chord_m, 1), bow_clear=bool(obstruct_m >= 0.0))
        if cat == "detour":
            row["detour"] = True
        if g_dir is not None:
            row["wp"] = [round(float(g_dir[0]), 2), round(float(g_dir[1]), 2)]
            row["wp_kind"] = "direct"
        elif s < len(targets):
            wp = carrot(P[a], targets[s], route, goal, d_goal)
            e = lab[-1] - P[a]
            w = wp - P[a]
            if np.linalg.norm(w) > 1e-6 and np.linalg.norm(e) > 1e-6 and \
                    abs(math.degrees(wrap(math.atan2(w[1], w[0]) - math.atan2(e[1], e[0])))) > args.wp_max_off:
                C["wp_off_dropped"] += 1
            else:
                row["wp"] = [round(float(wp[0]), 2), round(float(wp[1]), 2)]
        if cat == "detour":
            cand.append(row)
            continue
        (coast if cat == "coast" else keep).append(row)
        C["cat_" + cat] += 1
    if detour:
        keep = detour_select(keep, cand, P, cog, moving, n_roll, args, C)
    C["files"] += 1
    return keep, coast, C


def load_frozen_keys(root, prefixes=("dot_", "realdir_", "detour_")):
    """(src, ego, start_frame) of every window in a frozen store's shards with these name prefixes."""
    keys = set()
    for f in sorted(glob.glob(os.path.join(root, "*.meta.jsonl"))):
        if not os.path.basename(f).startswith(prefixes):
            continue
        for line in open(f):
            m = json.loads(line)
            keys.add((m["src"], int(m["ego"]), int(m["start_frame"])))
    return keys


def turning_steps(cog, moving, rate_deg=0.5):
    """Rollout state indices i (P index) where the course change, smoothed over 3 steps, is >= rate_deg per step."""
    dc = np.r_[0.0, np.degrees(np.abs(wrap(np.diff(cog)))) * (moving[1:] & moving[:-1])]    # change into step i
    sm = np.convolve(dc, np.ones(3) / 3.0, mode="same")
    return np.flatnonzero(sm >= rate_deg)                       # dc[i]: course change at state P[i]


def detour_select(keep, cand, P, cog, moving, n_roll, args, C):
    """Plan v3.1: a rollout with >= 1 goal-blocked window is a detour; keep its blocked windows plus 'detour' windows
    (level 2) so that the labels cover its turning steps: every turning candidate with start % 3 == 0, then greedy
    fill (largest start covering each uncovered turning step).  Non-detour rollouts emit nothing extra.
    --exclude-frozen keys (already frozen windows) count for coverage but are not emitted again."""
    excl = getattr(args, "_exclude_keys", None) or set()
    blocked = [r for r in keep if r["level"] == 2]
    if not blocked:
        C["detour_none"] += 1
        return [r for r in keep if (r["src"], r["ego"], r["start_frame"]) not in excl]
    C["detour_rollouts"] += 1
    lo = OBS                                                    # first rollout state
    turn = set(int(i) for i in turning_steps(cog, moving) if lo <= i < OBS + n_roll)
    lab = lambda r: range(r["start_frame"] + OBS, r["start_frame"] + OBS + PRED)    # P indices of the label
    cov = set()
    for r in blocked:
        cov.update(lab(r))
    pick = {}
    for r in cand:
        if r["turn"] >= args.turn_min and r["start_frame"] % 3 == 0:
            pick[r["start_frame"]] = r
            cov.update(lab(r))
    by_start = sorted(cand, key=lambda r: r["start_frame"])
    for t in sorted(turn - cov):
        if t in cov:
            continue
        best = [r for r in by_start if r["start_frame"] + OBS <= t < r["start_frame"] + OBS + PRED]
        if best:
            r = best[-1]
            pick[r["start_frame"]] = r
            cov.update(lab(r))
    valid = set()                                              # turning steps that some usable window covers
    for r in keep + cand:
        valid.update(lab(r))
    n_t = len(turn & valid)
    C["turning_uncoverable"] += len(turn - valid)            # every window over them failed the kink/slip/map checks
    frac = 1.0 if n_t == 0 else len(turn & cov & valid) / n_t
    C["cov_ge95" if frac >= 0.95 else "cov_lt95"] += 1
    C["cov_bin_%02d" % min(int(frac * 20), 19)] += 1
    C["turning_steps"] += n_t
    C["turning_covered"] += len(turn & cov & valid)
    out = []
    for r in keep + list(pick.values()):
        if (r["src"], r["ego"], r["start_frame"]) in excl:
            C["excluded_frozen"] += 1
            continue
        r["detour"] = True                                     # whole detour = level 2, also if the verifier
        out.append(r)                                          # does not confirm the block on its raster
        if r["cat"] == "detour":
            C["cat_detour"] += 1
    return out


def emit(fh, row):
    base = {k: row[k] for k in ("src", "ego", "start_frame", "level", "cat", "onset", "turn", "land_m", "fwd_land_m",
                                "obstruct_m",
                                "margin", "off", "rule_B", "L_eff", "tier", "speed_mean", "kind")}
    if row.get("detour"):
        base["detour"] = True
    rid = f"{row['rollout']}_w{row['start_frame']:03d}"
    fh.write(json.dumps(dict(base, id=rid + "_syn", tag="syn")) + "\n")
    n = 1
    if "wp" in row:
        fh.write(json.dumps(dict(base, id=rid + "_wp", tag="waypoint", goal_xy=row["wp"])) + "\n")
        n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml-dirs", nargs="*", default=[], help="dirs with rollout XMLs (searched recursively)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--turn-min", type=float, default=10.0, help="label turn (deg) that counts as a land-driven curve")
    ap.add_argument("--hard-turn", type=float, default=45.0, help="obstruct windows turning >= this are level 2")
    ap.add_argument("--obstruct-steps", type=int, default=20, help="constant-velocity look-ahead steps (obstruct)")
    ap.add_argument("--obstruct-max-m", type=float, default=1500.0, help="look-ahead length cap (inside the map)")
    ap.add_argument("--guide-k", type=float, default=2.0, help="guide/coast: label within k * (B + hull radius) of land")
    ap.add_argument("--map-radius", type=float, default=2000.0, help="= map crop radius: no land within -> dropped")
    ap.add_argument("--coast-frac", type=float, default=0.05, help="straight near-coast windows, as a share of the kept")
    ap.add_argument("--wp-max-off", type=float, default=30.0, help="drop waypoint rows this far (deg) off the label")
    ap.add_argument("--margin-tol", type=float, default=0.5, help="label rule margin below -tol (m) -> dropped")
    ap.add_argument("--max-jump", type=float, default=30.0, help="drop windows with a one-step course change > this (deg)")
    ap.add_argument("--max-slip", type=float, default=60.0, help="drop windows with a course-heading gap > this (deg)")
    ap.add_argument("--direct-goal", default="dot", choices=["dot", "islands", "all"],
                    help="which rollouts get the DIRECT waypoint goal (anchor -> rollout goal, capped at what the model "
                         "sees) instead of the A* carrot: dot = XML meta dot_island (default), islands = every island "
                         "rollout, all = also real rollouts (their goals were placed behind land: headland windows)")
    ap.add_argument("--only-blocked", type=int, default=0, help="v3: keep only goal-blocked (level 2) windows")
    ap.add_argument("--detour-cover", type=int, default=0,
                    help="v3.1: in rollouts with a goal-blocked window also keep 'detour' windows (level 2) so the "
                         "labels cover >= 95%% of the turning steps; other rollouts emit only what they would anyway")
    ap.add_argument("--exclude-frozen", default="",
                    help="frozen store: skip windows already frozen in its dot_/realdir_/detour_ shards")
    ap.add_argument("--levels", default="v2", choices=["v2", "v3"],
                    help="v3 (plan v3): the line anchor -> label end crossing land = level 2 'blocked', obstruct = 1; "
                         "inserted-island windows are kept only when blocked")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", action="store_true", help="sum stats_*.json in --out-dir into POOL.json and exit")
    args = ap.parse_args(argv)
    args._exclude_keys = load_frozen_keys(args.exclude_frozen) if args.exclude_frozen else set()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.merge:
        T = collections.Counter()
        for f in sorted(glob.glob(os.path.join(args.out_dir, "stats_*.json"))):
            T.update(json.load(open(f))["counts"])
        rows = sum(1 for f in glob.glob(os.path.join(args.out_dir, "refs_*.jsonl")) for _ in open(f))
        out = dict(counts=dict(T), refs_rows=rows, built=time.strftime("%F %T"))
        json.dump(out, open(os.path.join(args.out_dir, "POOL.json"), "w"), indent=1)
        print(json.dumps(out))
        return
    files = sorted({f for d in args.xml_dirs for f in glob.glob(os.path.join(d, "**", "*.xml"), recursive=True)})
    files = [f for f in files if file_shard(f, args.num_shards) == args.shard]
    if args.max_files:
        files = files[:args.max_files]
    rng = np.random.default_rng(args.seed + args.shard)
    T = collections.Counter()
    tmp = os.path.join(args.out_dir, f".refs_{args.shard}.jsonl.tmp")
    t0 = time.time()
    with open(tmp, "w") as fh:
        for i, f in enumerate(files):
            try:
                keep, coast, C = windows_for(f, args)
            except Exception as exc:                      # one bad file must not stop the shard
                T["error"] += 1
                print(f"error {os.path.basename(f)}: {exc!r}", file=sys.stderr, flush=True)
                continue
            T.update(C)
            n_coast = min(len(coast), int(math.floor(args.coast_frac * len(keep) + rng.random())))
            pick = keep + [coast[j] for j in rng.choice(len(coast), n_coast, replace=False)] if n_coast else keep
            for r in pick:
                T["rows"] += emit(fh, r)
                T["windows"] += 1
                T[f"level{r['level']}"] += 1
                T["onset"] += int(r["onset"])
                T[f"kept_{r['cat']}"] += 1
                T[f"kept_{r['kind']}"] += 1
            T["coast_dropped"] += len(coast) - n_coast
            if (i + 1) % 200 == 0:
                print(f"[shard {args.shard}] {i + 1}/{len(files)} {time.time() - t0:.0f}s {dict(T)}", flush=True)
    os.replace(tmp, os.path.join(args.out_dir, f"refs_{args.shard}.jsonl"))
    json.dump(dict(counts=dict(T), files=len(files), args={k: v for k, v in vars(args).items() if not k.startswith("_")}),
              open(os.path.join(args.out_dir, f"stats_{args.shard}.json"), "w"), indent=1)
    print(f"[shard {args.shard}] done {time.time() - t0:.0f}s {json.dumps(dict(T))}", flush=True)


if __name__ == "__main__":
    main()
