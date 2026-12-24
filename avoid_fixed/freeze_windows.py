#!/usr/bin/env python3
"""Frozen window store (plan v2, 2026-12-21): materialise rollout-pool windows ONCE as verified tensors.

Why: a refs row (file, ego, start, goal) is re-rendered from its XML by the loader at every training step, so a
loader / map change, a different scenario copy or an untested code path would silently change what is trained.
Here every selected window (build_rollout_pool.py refs) is run through the exact training loader once, the
result is verified FROM THE SAVED BYTES with check code independent of the selector, and only verified windows are
written.  Training (train_midtrain_v2.py --frozen-dir, FrozenWindowPool) reads these bytes and nothing else; the
inspection renders are drawn from the same bytes.

Record (one per window; its syn and waypoint rows share it): np.savez_compressed of every tensor the loader
returns (syn row), plus ``local_goal_wp`` (the waypoint row's goal; NaN when the window has no waypoint row),
``sdf_dq`` (clear_sdf quantised to 0.25 m int16, delta-coded along x; decoded to float16 exactly as training
reads it) and ``meta_json``.  Shard files (prefix --name, default "shard"; several pools can share one store): ``<name>_<k>.bin``
(concatenated records), ``<name>_<k>.idx.npy`` (int64 [n, 3]: offset, length, crc32), ``<name>_<k>.meta.jsonl`` (one
line per record: id, src, level, cat, ...).
``--merge`` writes FROZEN.json (sha256 of every shard file, counts, code md5s, loader settings);
``--recheck`` re-verifies every record of every shard from the bytes and the manifest hashes.

Checks on the saved tensors (ego frame, ``check_window``; any failure -> the window is not written):
  map         >= 1 map polyline with >= 2 valid points
  kink        no moving (>= 1 m/s) history/label step with a one-step course change > 30 deg or course-heading > 60
  clearance   label path (anchor + 15 points, 4 sub-points per segment) >= B + hull radius - tol on the raster
  category    obstruct: the constant-velocity continuation (20 steps, <= 1.5 km) enters the buffer, the label
              turns >= 10 deg and stays clearer than going straight; guide: label within 2 (B + r_h) of land that
              lies ahead of / abeam the anchor (nearest land cell x >= -(B + r_h) / 2 - 1 cell) and turning >= 10
              deg; coast: the same but straight (a capped replay share).  None -> rejected
  goals       syn goal = label endpoint (the trainer clamps it at 4.5 sigma); waypoint goal finite and <= 450 m
The saved level and category are the ones recomputed from the tensors (the selector's are kept as sel_level /
sel_cat for the agreement report).

    python -m avoid_fixed.freeze_windows --pool-dir POOL --out-dir FROZEN --shard k --num-shards N
    python -m avoid_fixed.freeze_windows --out-dir FROZEN --merge
    python -m avoid_fixed.freeze_windows --out-dir FROZEN --recheck
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import glob
import hashlib
import io
import json
import math
import os
import sys
import time
import zlib

import numpy as np

OBS = PRED = 15
SDF_Q = 4.0                       # 0.25 m quantisation of clear_sdf
GOAL_CLAMP_M = 450.0
LOADER_KW = dict(obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20, map_mode="local_tiles",
                 map_crop_radius_m=2000.0, map_tile_m=300.0, expert_clear_check=False,
                 clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": 2000.0})
CHECK = dict(chord_min_m=15.0, turn_min=10.0, hard_turn=45.0, obstruct_steps=20, obstruct_max_m=1500.0, guide_k=2.0,
             max_jump=30.0, max_slip=60.0, clear_tol=12.5, goal_tol=1.0)


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def file_shard(name, n):
    return int(hashlib.md5(os.path.basename(name).encode()).hexdigest(), 16) % n


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ encoding
def encode_sdf(sdf16):
    """int16 deltas along x at 0.25 m; int32 deltas when a value exceeds int16 (the loader's 1e4 m 'no visible land'
    fill).  Both decode to the same float16 raster; the caller stores them under different keys."""
    a = np.asarray(sdf16, np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("clear_sdf not finite")
    q = np.round(a * SDF_Q).astype(np.int64)
    d = np.diff(q, axis=1, prepend=0)
    if np.abs(d).max() <= 32767:
        return d.astype(np.int16)
    if np.abs(q).max() > 2**31 - 1:
        raise ValueError("clear_sdf out of int32 range")
    return d.astype(np.int32)


def decode_sdf(dq):
    return (np.cumsum(np.asarray(dq, np.int32), axis=1).astype(np.float32) / SDF_Q).astype(np.float16)


def encode_record(sample_np, goal_wp, meta):
    arrs = {k: v for k, v in sample_np.items() if k != "clear_sdf"}
    dq = encode_sdf(sample_np["clear_sdf"])
    arrs["sdf_dq" if dq.dtype == np.int16 else "sdf_dq32"] = dq
    arrs["local_goal_wp"] = np.full(2, np.nan, np.float32) if goal_wp is None else np.asarray(goal_wp, np.float32)
    arrs["meta_json"] = np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), np.uint8)
    b = io.BytesIO()
    np.savez_compressed(b, **arrs)
    return b.getvalue()


def decode_record(raw):
    """bytes -> (arrays dict incl. decoded clear_sdf, local_goal_wp or None, meta dict)."""
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    arrs = {k: z[k] for k in z.files}
    meta = json.loads(arrs.pop("meta_json").tobytes().decode())
    arrs["clear_sdf"] = decode_sdf(arrs.pop("sdf_dq") if "sdf_dq" in arrs else arrs.pop("sdf_dq32"))
    gw = arrs.pop("local_goal_wp")
    return arrs, (None if not np.all(np.isfinite(gw)) else gw), meta


# ------------------------------------------------------------------------------------------------ checks
def raster_dist(sdf, pts, half_m, cell_m):
    """Bilinear land distance on the raster (rows = y, cols = x, cell 0 at -half; border clamp).  Written
    independently of buffer_rule.sample_clearance (tests compare the two)."""
    sdf = np.asarray(sdf, np.float32)
    n = sdf.shape[0]
    c = np.clip((np.asarray(pts, float) + half_m) / cell_m, 0.0, n - 1.0)
    x0 = np.clip(np.floor(c[:, 0]).astype(int), 0, n - 2)
    y0 = np.clip(np.floor(c[:, 1]).astype(int), 0, n - 2)
    fx, fy = c[:, 0] - x0, c[:, 1] - y0
    v00, v01 = sdf[y0, x0], sdf[y0, x0 + 1]
    v10, v11 = sdf[y0 + 1, x0], sdf[y0 + 1, x0 + 1]
    return (v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) + v10 * (1 - fx) * fy + v11 * fx * fy).astype(float)


def raster_forward_dist(sdf, pts, d, half_m, cell_m, behind_m):
    """Min of d over ``pts`` whose nearest raster land cell (sdf <= 0) lies at x >= -behind_m (anchor frame)."""
    sdf = np.asarray(sdf, np.float32)
    g = np.arange(sdf.shape[0]) * cell_m - half_m
    iy, ix = np.nonzero(sdf <= 0.0)
    if not len(ix):
        return float("inf")
    land = np.stack([g[ix], g[iy]], 1)
    lo, hi = np.asarray(pts).min(0) - 3000.0, np.asarray(pts).max(0) + 3000.0
    land = land[np.all((land >= lo) & (land <= hi), axis=1)]
    if not len(land):
        return float("inf")
    best = np.inf
    for p, dp in zip(np.asarray(pts, float), d):
        if dp >= best:
            continue
        j = int(np.argmin(np.sum((land - p) ** 2, axis=1)))
        if land[j, 0] >= -behind_m - cell_m:                         # one cell of slack (raster resolution)
            best = dp
    return float(best)


def _dense(pts, n_sub=4):
    pts = np.asarray(pts, float)
    t = np.linspace(0.0, 1.0, n_sub + 1)[1:, None]
    return np.concatenate([pts[:1]] + [a + (b - a) * t for a, b in zip(pts[:-1], pts[1:])], axis=0)


def chord_land(sdf, a, b, half_m=3000.0, cell_m=25.0, step_m=5.0):
    """Land on the straight segment a -> b (plan v3 'goal blocked'): (min raster distance, metres with sdf < 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(L / step_m)) + 1)
    d = raster_dist(sdf, a + np.linspace(0.0, 1.0, n)[:, None] * (b - a), half_m, cell_m)
    return float(d.min()), float((d < 0.0).sum() * (L / (n - 1)))


def keep_v3(kind, level):
    """Plan v3: inserted-island windows are kept only when the goal is blocked (level 2)."""
    return not (kind == "island_rollout" and level < 2)


def check_window(arrs, goal_wp, meta, half_m=3000.0, cell_m=25.0, P=CHECK, v3=False):
    """Verify one window from its saved tensors.  Returns (ok, reason_or_cat, info dict).

    v3 (plan v3, 2026-12-22) levels: 2 = goal blocked (the straight segment anchor -> syn goal, or anchor -> waypoint
    goal, crosses land on the raster, cat "blocked"), 1 = obstruct with the goal line clear, 0 = guide / coast.  v2 levels otherwise."""
    from .buffer_rule import hull_radius
    eh = np.asarray(arrs["ego_history"], float)
    et = np.asarray(arrs["ego_target"], float)
    dt = float(arrs["dt"])
    if not (np.all(np.isfinite(eh)) and np.all(np.isfinite(et)) and dt > 0):
        return False, "nonfinite", {}
    # map present
    lines_ok = (~np.asarray(arrs["map_mask"], bool)) & ((~np.asarray(arrs["map_point_mask"], bool)).sum(1) >= 2)
    if not lines_ok.any():
        return False, "no_map", {}
    # kinematics over history + label
    path = np.vstack([eh[:, :2], et[:, :2]])
    hd = np.r_[eh[:, 4], et[:, 4]]
    stp = np.diff(path, axis=0)
    moving = np.linalg.norm(stp, axis=1) / dt >= 1.0
    cog = np.arctan2(stp[:, 1], stp[:, 0])
    slip = np.degrees(np.abs(wrap(cog - hd[:-1]))) * moving
    jump = np.r_[0.0, np.degrees(np.abs(wrap(np.diff(cog)))) * (moving[1:] & moving[:-1])]
    if (slip > P["max_slip"]).any() or (jump > P["max_jump"]).any():
        return False, "kink", {}
    a = OBS - 1                                                      # anchor index in path
    turn = float(np.degrees(max(np.max(np.abs(wrap(hd[a + 1:] - hd[a]))),
                                np.max(np.abs(wrap(cog[a:] - cog[a - 1])) * moving[a:]))))
    sdf = arrs["clear_sdf"]
    B = float(meta["rule_B"])
    off = B + float(hull_radius(float(meta["L_eff"])))
    anchor = path[a]
    lab_pts = _dense(np.vstack([anchor, et[:, :2]]))
    lab_d = raster_dist(sdf, lab_pts, half_m, cell_m)
    land_m = float(lab_d.min())
    if land_m - off < -P["clear_tol"]:
        return False, "label_in_buffer", {"land_m": land_m, "off": off}
    chord_min, chord_m = chord_land(sdf, anchor, et[-1, :2], half_m, cell_m)
    blocked_by = "syn" if chord_m >= P["chord_min_m"] else None      # >= 15 m of land on the line (no grazes)
    if goal_wp is not None and np.all(np.isfinite(goal_wp)):      # the waypoint row's goal (dot islands: direct goal)
        g_in = float(raster_dist(sdf, np.asarray(goal_wp, float)[None], half_m, cell_m)[0]) >= off - P["clear_tol"]
        wmin, wm = chord_land(sdf, anchor, np.asarray(goal_wp, float), half_m, cell_m)
        if wm >= P["chord_min_m"] and g_in:                                    # only a free-water goal counts as 'behind land'
            blocked_by = blocked_by or "wp"
            chord_m = max(chord_m, wm)
    blocked = blocked_by is not None
    v = path[a] - path[a - 1]
    k = np.arange(1, P["obstruct_steps"] + 1)[:, None] * v[None, :]
    k = k[np.linalg.norm(k, axis=1) <= P["obstruct_max_m"]]
    cv = anchor + k if len(k) else anchor[None]
    d_cv = float(raster_dist(sdf, _dense(np.vstack([anchor, cv])), half_m, cell_m).min())
    obstruct_m = d_cv - off
    turning = turn >= P["turn_min"]
    if v3 and blocked:
        cat, level = "blocked", 2
    elif v3 and meta.get("detour"):                      # v3.1: a window covering a turn of a detour rollout
        cat, level = "detour", 2
    elif obstruct_m < 0.0 and turning and land_m > d_cv and v3:
        cat, level = "obstruct", 1
    elif obstruct_m < 0.0 and turning and land_m > d_cv:
        cat = "obstruct"
        tier = float(meta.get("tier") or 0.0)
        level = 2 if (turn >= P["hard_turn"] or obstruct_m < -B or (0 < tier <= 1) or meta.get("onset")) else 1
    elif raster_forward_dist(sdf, lab_pts, lab_d, half_m, cell_m, 0.5 * off) <= P["guide_k"] * off:
        cat, level = ("guide" if turning else "coast"), 0
    else:
        return False, "no_land_interaction", {"land_m": land_m, "obstruct_m": obstruct_m, "turn": turn}
    # goal contract
    lg = np.asarray(arrs["local_goal"], float)          # syn row: the label endpoint (the trainer clamps it later)
    if not np.all(np.isfinite(lg)) or np.linalg.norm(lg - et[-1, :2]) > P["goal_tol"]:
        return False, "syn_goal", {}
    if goal_wp is not None and (not np.all(np.isfinite(goal_wp)) or np.linalg.norm(goal_wp) > GOAL_CLAMP_M + 1.0):
        return False, "wp_goal", {}
    info = {"level": level, "turn": round(turn, 2), "land_m": round(land_m, 1),
            "obstruct_m": round(obstruct_m, 1), "off": round(off, 1)}
    if v3:
        info.update(blocked=bool(blocked), blocked_by=blocked_by, chord_land_m=round(chord_m, 1),
                    bow_clear=bool(obstruct_m >= 0.0))
    return True, cat, info


# ------------------------------------------------------------------------------------------------ build
def _entry(r):
    """SyntheticPool._scan's refs entry for one build_rollout_pool row."""
    return {"file_path": r["src"], "ego_id": int(r["ego"]), "start_frame": int(r["start_frame"]), "start_time": None,
            "category": "coastal", "syn_id": r["id"], "kind": r.get("kind"), "speed_mean": r.get("speed_mean"),
            "rot_deg": None, "syn_future": None, "extra_land": r.get("inserted_land"), "goal_xy": r.get("goal_xy"),
            "syn_tag": r.get("tag"), "level": r.get("level"), "onset": r.get("onset")}


def _np(sample):
    return {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in sample.items()}


def build(args):
    from .preparedataset import AISScenarioDataset
    os.makedirs(args.out_dir, exist_ok=True)
    wins = collections.OrderedDict()
    for f in sorted(glob.glob(os.path.join(args.pool_dir, "refs_*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if file_shard(r["src"], args.num_shards) != args.shard:
                    continue
                wid = r["id"].rsplit("_", 1)[0]
                wins.setdefault(wid, {})[r["tag"]] = r
    if args.num_parts > 1:      # split one shard over several processes (re-running a failed shard)
        wins = collections.OrderedDict(kv for i, kv in enumerate(wins.items()) if i % args.num_parts == args.part)
    if args.max_windows:
        wins = collections.OrderedDict(list(wins.items())[:args.max_windows])
    psuf = f"p{args.part}" if args.num_parts > 1 else ""
    empty = os.path.join(args.out_dir, f".empty_{args.name}_{args.shard}{psuf}")
    os.makedirs(empty, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        ds = AISScenarioDataset(scenario_dir=empty, index_cache_file=os.path.join(empty, "c.pkl"), **LOADER_KW)
    ds.index_map = []
    C = collections.Counter()
    tag = f"{args.name}_{args.shard:03d}{psuf}"
    tmp = {e: os.path.join(args.out_dir, f".{tag}.{e}.tmp") for e in ("bin", "idx", "meta")}
    idx_rows = []
    t0 = time.time()
    with open(tmp["bin"], "wb") as fb, open(tmp["meta"], "w") as fm:
        off = 0
        for n, (wid, rows) in enumerate(wins.items()):
            C["windows_in"] += 1
            syn = rows.get("syn")
            if syn is None:
                C["no_syn_row"] += 1
                continue
            try:
                ds.index_map = [_entry(syn)] + ([_entry(rows["waypoint"])] if "waypoint" in rows else [])
                s_syn = _np(ds[0])
                goal_wp = None
                if len(ds.index_map) > 1:
                    s_wp = _np(ds[1])
                    same = all(np.array_equal(s_syn[k], s_wp[k], equal_nan=True) for k in s_syn
                               if k not in ("local_goal", "goal_override"))
                    if not same:
                        C["wp_row_differs"] += 1
                        continue
                    goal_wp = s_wp["local_goal"].astype(np.float32)
            except Exception as exc:                                   # noqa: BLE001
                C["load_error"] += 1
                print(f"load error {wid}: {exc!r}", file=sys.stderr, flush=True)
                continue
            if bool(s_syn.get("goal_override", False)):
                C["syn_goal_override"] += 1
                continue
            meta = {"id": wid, "src": syn["src"], "ego": int(syn["ego"]), "start_frame": int(syn["start_frame"]),
                    "onset": bool(syn.get("onset")), "tier": syn.get("tier"), "rule_B": syn["rule_B"],
                    "L_eff": syn["L_eff"], "kind": syn.get("kind"), "speed_mean": syn.get("speed_mean"),
                    "sel_level": syn.get("level"), "sel_cat": syn.get("cat"), "has_wp": goal_wp is not None}
            if syn.get("detour"):
                meta["detour"] = True
            # verify what will be read back: encode -> decode -> check
            raw = encode_record(s_syn, goal_wp, meta)
            arrs, gw, _ = decode_record(raw)
            if float(np.abs(arrs["clear_sdf"].astype(np.float32) - s_syn["clear_sdf"].astype(np.float32)).max()) \
                    > 1.0 / SDF_Q:
                C["sdf_roundtrip"] += 1
                continue
            ok, why, info = check_window(arrs, gw, meta, v3=args.levels == "v3")
            if not ok:
                C["reject_" + why] += 1
                continue
            if args.levels == "v3":
                if not keep_v3(meta["kind"], info["level"]):
                    C["drop_island_not_blocked"] += 1
                    continue
                if args.only_blocked and info["level"] < 2:            # direct-goal shards: L2 only, no duplicates
                    C["drop_not_blocked"] += 1
                    continue
                meta["lv"] = 3
                C["bow_clear_L2"] += int(info["level"] == 2 and info["bow_clear"])
            meta.update(cat=why, **info)
            raw = encode_record(s_syn, goal_wp, meta)                # final meta inside the record
            fb.write(raw)
            idx_rows.append((off, len(raw), zlib.crc32(raw)))
            off += len(raw)
            fm.write(json.dumps(meta, separators=(",", ":")) + "\n")
            C["written"] += 1
            C[f"level{info['level']}"] += 1
            C[f"cat_{why}"] += 1
            C[f"kind_{meta['kind']}"] += 1
            C["wp_rows"] += int(goal_wp is not None)
            C["agree_level"] += int(info["level"] == syn.get("level"))
            if (n + 1) % 500 == 0:
                print(f"[{tag}] {n + 1}/{len(wins)} {time.time() - t0:.0f}s {dict(C)}", flush=True)
    np.save(tmp["idx"], np.asarray(idx_rows, np.int64).reshape(-1, 3))
    os.replace(tmp["bin"], os.path.join(args.out_dir, f"{tag}.bin"))
    os.replace(tmp["idx"] + ".npy" if os.path.exists(tmp["idx"] + ".npy") else tmp["idx"],
               os.path.join(args.out_dir, f"{tag}.idx.npy"))
    os.replace(tmp["meta"], os.path.join(args.out_dir, f"{tag}.meta.jsonl"))
    C["bytes"] = off
    C["seconds"] = round(time.time() - t0, 1)
    json.dump({"counts": dict(C), "args": vars(args)}, open(os.path.join(args.out_dir, f"{tag}.stats.json"), "w"),
              indent=1)
    print(f"[{tag}] done {json.dumps(dict(C))}", flush=True)


# ------------------------------------------------------------------------------------------------ merge / recheck
def _code_md5():
    here = os.path.dirname(os.path.abspath(__file__))
    return {f: hashlib.md5(open(os.path.join(here, f), "rb").read()).hexdigest()
            for f in ("preparedataset.py", "build_rollout_pool.py", "freeze_windows.py", "synth_rollout.py",
                      "buffer_rule.py") if os.path.exists(os.path.join(here, f))}


def merge(args):
    shards = sorted(glob.glob(os.path.join(args.out_dir, "*.bin")))      # every named shard set (real_*, isl_*, ...)
    files, T = {}, collections.Counter()
    for b in shards:
        tag = os.path.basename(b)[:-4]
        for ext in (".bin", ".idx.npy", ".meta.jsonl"):
            p = os.path.join(args.out_dir, tag + ext)
            files[tag + ext] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
        st = os.path.join(args.out_dir, tag + ".stats.json")
        if os.path.exists(st):
            T.update(json.load(open(st))["counts"])
        n_idx = len(np.load(os.path.join(args.out_dir, tag + ".idx.npy")))
        n_meta = sum(1 for _ in open(os.path.join(args.out_dir, tag + ".meta.jsonl")))
        if n_idx != n_meta:
            raise SystemExit(f"{tag}: idx {n_idx} != meta {n_meta}")
    man = {"version": 1, "built": time.strftime("%F %T"), "shards": [os.path.basename(b)[:-4] for b in shards],
           "files": files, "counts": dict(T), "loader": LOADER_KW, "check": CHECK, "code_md5": _code_md5()}
    body = json.dumps(man, sort_keys=True, indent=1)
    with open(os.path.join(args.out_dir, "FROZEN.json"), "w") as fh:
        fh.write(body)
    print(json.dumps({"shards": len(shards), "counts": dict(T),
                      "manifest_sha256": hashlib.sha256(body.encode()).hexdigest()}))


def recheck(args):
    from .frozen_pool import FrozenStore
    st = FrozenStore(args.out_dir)                     # verifies every shard file's sha256 against FROZEN.json
    C = collections.Counter()
    for j in range(len(st)):
        arrs, gw, meta = st.record(j)                  # crc32-checked
        ok, why, info = check_window(arrs, gw, meta, v3=meta.get("lv") == 3)
        if not ok:
            C["violation_" + why] += 1
        elif why != meta["cat"] or info["level"] != meta["level"]:
            C["violation_label_mismatch"] += 1
        else:
            C["ok"] += 1
        C[f"level{meta['level']}"] += 1
    C["records"] = len(st)
    print(json.dumps(dict(C)))
    if any(k.startswith("violation") for k in C):
        raise SystemExit(1)


def _relevel_shard(job):
    """One shard: classify every saved record with the v3 levels -> <tag>.levels_v3.npy int8 [n, 4]
    (level, blocked, bow_clear, keep).  The record bytes are not touched."""
    root, tag = job
    idx = np.load(os.path.join(root, tag + ".idx.npy"))
    fd = os.open(os.path.join(root, tag + ".bin"), os.O_RDONLY)
    out = np.zeros((len(idx), 4), np.int8)
    C = collections.Counter()
    try:
        for j, (off, n, crc) in enumerate(idx.tolist()):
            b = os.pread(fd, int(n), int(off))
            if (zlib.crc32(b) & 0xFFFFFFFF) != (int(crc) & 0xFFFFFFFF):
                raise SystemExit(f"{tag} record {j}: crc32 mismatch")
            arrs, gw, meta = decode_record(b)
            ok, why, info = check_window(arrs, gw, meta, v3=True)
            if not ok:                                   # v3 accepts every v2 window; count it and drop it
                C["v3_reject_" + why] += 1
                continue
            keep = keep_v3(meta.get("kind"), info["level"])
            out[j] = (info["level"], int(info["blocked"]), int(info["bow_clear"]), int(keep))
            C[f"level{info['level']}"] += 1
            C[f"kind_{meta.get('kind')}_L{info['level']}"] += 1
            C["keep"] += int(keep)
            C["bow_clear_L2"] += int(info["level"] == 2 and info["bow_clear"])
    finally:
        os.close(fd)
    tmp = os.path.join(root, f".{tag}.levels_v3.tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, os.path.join(root, tag + ".levels_v3.npy"))
    C["records"] = len(idx)
    return tag, dict(C)


def relevel(args):
    """--relevel: v3 levels for every shard in FROZEN.json (parallel over shards), then --merge-v3."""
    import multiprocessing as mp
    from .frozen_pool import FrozenStore
    st = FrozenStore(args.out_dir)                     # sha256 of every shard file first
    todo = [(st.root, t) for t in st.shards
            if args.force or not os.path.exists(os.path.join(st.root, t + ".levels_v3.npy"))]
    T = collections.Counter()
    with mp.get_context("fork").Pool(max(1, args.procs)) as pool:
        for tag, c in pool.imap_unordered(_relevel_shard, todo):
            print(f"[relevel] {tag} {json.dumps(c)}", flush=True)
            T.update(c)
    print(json.dumps({"relevelled": len(todo), "counts": dict(T)}), flush=True)
    if getattr(args, "supersede", False):
        print(json.dumps({"superseded": supersede(st.root, st.shards)}), flush=True)
    merge_v3(args)


DETOUR_PREFIXES = ("dot_", "realdir_", "detour_")
CLUSTER_PREFIXES = ("aq", "sh")                        # plan v4 compacted stores: <cluster>_<kind>_<k>


def shard_kind_tag(tag):
    """Shard name without the plan-v4 cluster prefix (aq_detour_3 -> detour_3)."""
    head, _, rest = tag.partition("_")
    return rest if head in CLUSTER_PREFIXES and rest else tag


def is_detour_shard(tag):
    return shard_kind_tag(tag).startswith(DETOUR_PREFIXES)


def _shard_keys(root, tag):
    """Window identity (XML basename, ego, start frame), as frozen_pool.window_key.  Not the full src path: it
    depends on how a shard was written (B1, 2026-12-23: some shards were written through another spelling of the
    same directory, so the path-keyed supersede missed 4,842 windows)."""
    return [(os.path.basename(m["src"]), int(m["ego"]), int(m["start_frame"]))
            for m in (json.loads(l) for l in open(os.path.join(root, tag + ".meta.jsonl")))]


def supersede(root, shards):
    """v3.1: a window frozen in a dot_/realdir_/detour_ shard (direct goal, level 2) replaces the same window
    (src, ego, start_frame) in any other shard: keep = 0 there, so no training row appears twice."""
    det = set()
    for tag in shards:
        if is_detour_shard(tag):
            det.update(_shard_keys(root, tag))
    n = 0
    for tag in shards:
        if is_detour_shard(tag):
            continue
        hit = [j for j, k in enumerate(_shard_keys(root, tag)) if k in det]
        if not hit:
            continue
        p = os.path.join(root, tag + ".levels_v3.npy")
        lv = np.load(p)
        lv[hit, 3] = 0
        tmp = os.path.join(root, f".{tag}.levels_v3.tmp.npy")
        np.save(tmp, lv)
        os.replace(tmp, p)
        n += len(hit)
    return n


def merge_v3(args):
    """FROZEN_v3.json: the sha256 of FROZEN.json + of every <tag>.levels_v3.npy, and the v3 level histogram."""
    root = args.out_dir
    base = open(os.path.join(root, "FROZEN.json"), "rb").read()
    man = json.loads(base)
    files, T = {}, collections.Counter()
    for tag in man["shards"]:
        p = os.path.join(root, tag + ".levels_v3.npy")
        if not os.path.exists(p):
            raise SystemExit(f"{p} missing (run --relevel)")
        lv = np.load(p)
        n = sum(1 for _ in open(os.path.join(root, tag + ".meta.jsonl")))
        if len(lv) != n:
            raise SystemExit(f"{tag}: levels_v3 {len(lv)} != {n} records")
        files[tag + ".levels_v3.npy"] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
        k = lv[:, 3] == 1
        kind = shard_kind_tag(tag).split("_")[0]
        for L in (0, 1, 2):
            T[f"{kind}_L{L}"] += int(((lv[:, 0] == L) & k).sum())
        T["keep"] += int(k.sum())
        T["dropped"] += int((~k).sum())
        T["L2_bow_clear"] += int(((lv[:, 0] == 2) & (lv[:, 2] == 1) & k).sum())
    det = set()
    for tag in man["shards"]:
        if is_detour_shard(tag):
            det.update(_shard_keys(root, tag))
    if det:
        for tag in man["shards"]:
            if not is_detour_shard(tag):
                lv = np.load(os.path.join(root, tag + ".levels_v3.npy"))
                T["superseded"] += sum(1 for j, k in enumerate(_shard_keys(root, tag)) if k in det and lv[j, 3] == 0)
    v3 = {"version": 3, "built": time.strftime("%F %T"), "base": "FROZEN.json",
          "base_sha256": hashlib.sha256(base).hexdigest(), "files": files, "counts": dict(T),
          "code_md5": _code_md5()}
    body = json.dumps(v3, sort_keys=True, indent=1)
    with open(os.path.join(root, "FROZEN_v3.json"), "w") as fh:
        fh.write(body)
    print(json.dumps({"v3_counts": dict(T), "v3_sha256": hashlib.sha256(body.encode()).hexdigest()}), flush=True)


def compact(args):
    """--compact DST (plan v4): a new store with only the keep=1 records of --out-dir (v3 levels), record bytes
    copied unchanged (same crc32), shards renamed <prefix>_<tag>; FROZEN.json + FROZEN_v3.json + COMPACT.json
    (source manifest hashes, per shard the source record indices); every copied record is re-read and its crc
    compared with the source before the call returns."""
    from .frozen_pool import FrozenStore
    src = FrozenStore(args.out_dir)
    lv = src.load_v3()
    dst = os.path.abspath(os.path.expanduser(args.compact))
    if os.path.exists(os.path.join(dst, "FROZEN.json")) and not args.force:
        raise SystemExit(f"{dst}/FROZEN.json exists (use --force)")
    os.makedirs(dst, exist_ok=True)
    pre = args.prefix.rstrip("_")
    if pre not in CLUSTER_PREFIXES:
        raise SystemExit(f"--prefix must be one of {CLUSTER_PREFIXES}")
    where = collections.defaultdict(list)
    for i, (k, j) in enumerate(src._where):
        where[k].append(i)
    prov, T = {}, collections.Counter()
    mk, mn = (int(v) for v in (args.shards_mod or "0:1").split(":"))
    for k, tag in enumerate(src.shards):
        if k % mn != mk:                                         # --shards-mod k:n (smoke tests: split a store)
            continue
        rows = [i for i in where[k] if lv[i, 3]]
        T["dropped"] += len(where[k]) - len(rows)
        if not rows:
            continue
        new = f"{pre}_{shard_kind_tag(tag)}"
        idx_src = src._idx[k]
        idx = np.zeros((len(rows), idx_src.shape[1]), idx_src.dtype)
        off = 0
        with open(os.path.join(dst, new + ".bin.tmp"), "wb") as fb, \
                open(os.path.join(dst, new + ".meta.jsonl.tmp"), "w") as fm:
            for r, i in enumerate(rows):
                b = src.raw(i)                                   # crc32-checked against the source index
                fb.write(b)
                idx[r] = (off, len(b), idx_src[src._where[i][1]][2])
                off += len(b)
                fm.write(json.dumps(src.meta[i]) + "\n")
        os.replace(os.path.join(dst, new + ".bin.tmp"), os.path.join(dst, new + ".bin"))
        os.replace(os.path.join(dst, new + ".meta.jsonl.tmp"), os.path.join(dst, new + ".meta.jsonl"))
        np.save(os.path.join(dst, new + ".idx.npy"), idx)
        np.save(os.path.join(dst, new + ".levels_v3.npy"), lv[rows])
        with open(os.path.join(dst, new + ".stats.json"), "w") as fh:
            json.dump({"counts": {"compacted": len(rows)}}, fh)
        prov[new] = {"src_shard": tag, "src_records": [int(src._where[i][1]) for i in rows]}
        T["kept"] += len(rows)
    merge(argparse.Namespace(out_dir=dst))
    merge_v3(argparse.Namespace(out_dir=dst))
    with open(os.path.join(dst, "COMPACT.json"), "w") as fh:
        json.dump({"version": 1, "built": time.strftime("%F %T"), "source": src.root,
                   "source_manifest_sha256": src.manifest_sha256, "source_v3_sha256": src.v3_sha256,
                   "prefix": pre, "counts": dict(T), "shards": prov}, fh)
    # verify: the new store opens (sha256 of every file), and every record equals its source record
    out = FrozenStore(dst)
    lv2 = out.load_v3()
    bad = 0
    for k, tag in enumerate(out.shards):                # record by record: same crc32 and same id as the source
        p = prov[tag]
        ks = src.shards.index(p["src_shard"])
        crc_src = src._idx[ks][p["src_records"], 2].astype(np.int64) & 0xFFFFFFFF
        crc_new = out._idx[k][:, 2].astype(np.int64) & 0xFFFFFFFF
        bad += int((crc_src != crc_new).sum())
    base = {}
    for i, (k, j) in enumerate(src._where):
        base[(src.shards[k], j)] = i
    for i, (k, j) in enumerate(out._where):
        p = prov[out.shards[k]]
        si = base[(p["src_shard"], p["src_records"][j])]
        if out.raw(i) != src.raw(si) or out.meta[i]["id"] != src.meta[si]["id"] or not lv2[i, 3] \
                or (lv2[i] != lv[si]).any():
            bad += 1
    T["verify_bad"] = bad
    print(json.dumps({"compact": dst, "counts": dict(T), "records": len(out)}), flush=True)
    if bad:
        raise SystemExit(40)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-dir", default=None, help="build_rollout_pool.py output (refs_*.jsonl)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--part", type=int, default=0, help="with --num-parts: this process's slice of the shard's windows")
    ap.add_argument("--num-parts", type=int, default=1, help="split one shard into parts (files <name>_<shard>p<part>)")
    ap.add_argument("--name", default="shard", help="shard file prefix (several pools can share one store)")
    ap.add_argument("--max-windows", type=int, default=0, help="smoke tests: windows per shard")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--compact", default="",
                    help="plan v4: write the keep=1 records of --out-dir (v3) to this new store (bytes unchanged)")
    ap.add_argument("--shards-mod", default="", help="--compact: only source shards with index %% n == k ('k:n')")
    ap.add_argument("--prefix", default="", help="--compact: cluster prefix of the new shard names (aq / sh)")
    ap.add_argument("--supersede", action="store_true",
                    help="--relevel: keep = 0 for windows that a dot_/realdir_/detour_ shard also holds (v3.1)")
    ap.add_argument("--only-blocked", type=int, default=0,
                    help="v3: write only goal-blocked (level 2) windows (direct-goal real shards, whose other windows "
                         "duplicate the existing real shards)")
    ap.add_argument("--levels", default="v2", choices=["v2", "v3"],
                    help="v3 (plan v3): goal-blocked = level 2, obstruct = 1; island windows kept only at level 2")
    ap.add_argument("--relevel", action="store_true", help="v3 levels for every shard -> levels_v3.npy + FROZEN_v3.json")
    ap.add_argument("--merge-v3", action="store_true", help="rewrite FROZEN_v3.json from existing levels_v3 files")
    ap.add_argument("--force", action="store_true", help="--relevel: redo shards that already have levels_v3")
    ap.add_argument("--procs", type=int, default=8, help="--relevel worker processes")
    args = ap.parse_args(argv)
    if args.compact:
        return compact(args)
    if args.relevel:
        return relevel(args)
    if args.merge_v3:
        return merge_v3(args)
    if args.merge:
        return merge(args)
    if args.recheck:
        return recheck(args)
    if not args.pool_dir:
        ap.error("--pool-dir is required to build a shard")
    build(args)


if __name__ == "__main__":
    main()
