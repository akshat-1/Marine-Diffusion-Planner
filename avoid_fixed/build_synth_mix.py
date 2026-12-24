#!/usr/bin/env python3
"""Build a filtered, de-duplicated, proportion-controlled synthetic pool for mid-training (user decision 2026-12-18,
after an independent audit of the synthetic pools).

Input pools are reference-record dirs written by synth_apf_astar.py (refs_*.jsonl).  The output dir holds one
refs_mix.jsonl (original lines, unchanged), real_speeds.json (speed-matching weights, from --speeds-from) and
MIX.json (every count and parameter); SyntheticPool / train_midtrain_v2 read it like any pool (--synthetic-dir).
Source pools are only read.

Steps:
  1 collect records of the listed pools (copies are left out by listing only one of v5b / v5s / mix5)
  2 drop windows the audit flagged with any --drop-flags (flagged.jsonl of audit_synthetic.py, keyed pool + id)
  3 near-duplicate collapse per real seed window (source file, ego, start frame) across all pools: the real-goal
    window (goal_scale 1, rotation 0) first, then the others in random order; a window is kept only if its mean
    point distance to every kept window of the same seed is >= max(25 m, 5 % of its path length)
  4 cap goal-variant windows (goal_scale != 1 or rotation != 0) at --variant-cap of the non-insertion windows
  5 land insertion (records with inserted_land) = exactly --ins-frac of the final mix (random subset)

    python -m avoid_fixed.build_synth_mix --pools "v5s=/scratch/$USER/synthetic_v5s,..." \
        --flagged runs/data_audit/synth_audit/flagged.jsonl --out /scratch/$USER/synthetic_mix6 --check 200
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict

import numpy as np

DEFAULT_DROP = "start_jump,seed_map_error,rule_violation,land_contact,tier_mismatch,label_mismatch,schema," \
               "src_missing,src_unreadable,window_missing,holdout_leak,speed_not_real,overspeed,label_sign_flipped," \
               "island_bad"


def is_variant(r):
    return abs(float(r.get("goal_scale", 1.0) or 1.0) - 1.0) > 1e-6 or abs(float(r.get("rot_deg", 0.0) or 0.0)) > 1e-6


def path_len(f):
    return float(np.linalg.norm(np.diff(f, axis=0), axis=1).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", required=True, help="comma list name=dir (name = the audit's pool name)")
    ap.add_argument("--flagged", required=True, help="flagged.jsonl of audit_synthetic.py over the same pools (comma-separated list allowed)")
    ap.add_argument("--drop-flags", default=DEFAULT_DROP)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant-cap", type=float, default=0.4)
    ap.add_argument("--ins-frac", type=float, default=0.10)
    ap.add_argument("--near-dup-m", type=float, default=25.0)
    ap.add_argument("--near-dup-frac", type=float, default=0.05)
    ap.add_argument("--speeds-from", default="v5s", help="pool whose real_speeds.json is copied")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", type=int, default=200, help="windows loaded through SyntheticPool (0: skip)")
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(args.seed)
    pools = dict(x.split("=", 1) for x in args.pools.split(",") if x.strip())
    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} exists and is not empty; pick a new directory")
    drop = {f.strip() for f in args.drop_flags.split(",") if f.strip()}
    flagged = {}
    for ff in (x.strip() for x in args.flagged.split(",") if x.strip()):   # several audits (e.g. old pools + a new batch)
        with open(ff) as fh:
            for line in fh:
                r = json.loads(line)
                hit = drop & set(r.get("flags", []))
                if hit:
                    flagged[(r["pool"], r["id"])] = sorted(hit)
    stats = {"input": {}, "dropped_by_flag": Counter(), "dropped_src_missing": 0}
    recs = []
    for name, d in pools.items():
        n = 0
        for f in sorted(glob.glob(os.path.join(d, "refs_*.jsonl"))):
            with open(f) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    n += 1
                    if (name, r.get("id")) in flagged:
                        for fl in flagged[(name, r["id"])]:
                            stats["dropped_by_flag"][fl] += 1
                        stats["dropped_by_flag"]["windows"] += 1
                        continue
                    if not os.path.isfile(r.get("src", "")):
                        stats["dropped_src_missing"] += 1
                        continue
                    recs.append((name, line, r))
        stats["input"][name] = n
        print(f"[MIX] {name}: {n} records", flush=True)
    print(f"[MIX] after flag filter: {len(recs)} (dropped {stats['dropped_by_flag']['windows']})", flush=True)

    # 3 near-duplicate collapse per real seed window
    groups = defaultdict(list)
    for x in recs:
        r = x[2]
        groups[(os.path.basename(r["src"]), int(r["ego"]), int(r["start_frame"]))].append(x)
    kept, n_near = [], 0
    for g in groups.values():
        rng.shuffle(g)
        g.sort(key=lambda x: (is_variant(x[2]), "inserted_land" in x[2]))     # real-goal windows first
        reps = []
        for x in g:
            f = np.asarray(x[2]["fut"], float)[:, :2]
            thr = max(args.near_dup_m, args.near_dup_frac * path_len(f))
            same_land = [y for y in reps if ("inserted_land" in y[2]) == ("inserted_land" in x[2])]
            if any(float(np.linalg.norm(f - np.asarray(y[2]["fut"], float)[:, :2], axis=1).mean()) < thr
                   for y in same_land):
                n_near += 1
                continue
            reps.append(x)
        kept.extend(reps)
    stats["near_duplicates_removed"] = n_near
    print(f"[MIX] after near-duplicate collapse: {len(kept)} (removed {n_near})", flush=True)

    # 4 variant cap, 5 insertion share
    ins = [x for x in kept if "inserted_land" in x[2]]
    base = [x for x in kept if "inserted_land" not in x[2]]
    var = [x for x in base if is_variant(x[2])]
    real_goal = [x for x in base if not is_variant(x[2])]
    max_var = int(args.variant_cap / (1.0 - args.variant_cap) * len(real_goal))
    if len(var) > max_var:
        rng.shuffle(var)
        stats["variants_removed_by_cap"] = len(var) - max_var
        var = var[:max_var]
    base = real_goal + var
    n_ins = int(round(args.ins_frac / (1.0 - args.ins_frac) * len(base)))
    rng.shuffle(ins)
    stats["insertion_available"] = len(ins)
    ins = ins[:n_ins]
    final = base + ins
    rng.shuffle(final)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "refs_mix.jsonl"), "w") as fh:
        for _, line, _ in final:
            fh.write(line + "\n")
    sp = os.path.join(pools.get(args.speeds_from, ""), "real_speeds.json")
    if os.path.isfile(sp):
        shutil.copy2(sp, os.path.join(out, "real_speeds.json"))
    N = len(final)
    comp = {
        "windows": N,
        "by_pool": dict(Counter(x[0] for x in final)),
        "kind_pct": {k: round(100.0 * v / N, 1) for k, v in Counter(x[2]["kind"] for x in final).items()},
        "tier_pct": {str(k): round(100.0 * v / N, 1) for k, v in sorted(Counter(x[2].get("tier") for x in final).items())},
        "goal_variant_pct": round(100.0 * sum(is_variant(x[2]) for x in final) / N, 1),
        "insertion_pct": round(100.0 * len(ins) / N, 1),
        "seed_windows": len({(os.path.basename(x[2]["src"]), x[2]["ego"], x[2]["start_frame"]) for x in final}),
        "source_files": len({x[2]["src"] for x in final}),
    }
    stats["dropped_by_flag"] = dict(stats["dropped_by_flag"])
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "pools": pools, "flagged": [os.path.abspath(x.strip()) for x in args.flagged.split(",") if x.strip()],
                "drop_flags": sorted(drop), "variant_cap": args.variant_cap, "ins_frac": args.ins_frac,
                "near_dup": [args.near_dup_m, args.near_dup_frac], "seed": args.seed, "speeds_from": args.speeds_from,
                "stats": stats, "composition": comp}
    with open(os.path.join(out, "MIX.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("[MIX] " + json.dumps({"stats": stats, "composition": comp}), flush=True)

    if args.check > 0:
        from .mixed_data import SyntheticPool
        from .preparedataset import AISScenarioDataset

        def make(d, cache):
            return AISScenarioDataset(scenario_dir=d, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                                      index_cache_file=cache, map_mode="local_tiles", map_crop_radius_m=2000.0,
                                      map_tile_m=300.0)
        pool = SyntheticPool(make, out)
        pool.sync()
        w = pool.weights("auto")
        print(f"[MIX] SyntheticPool loads {len(pool)} windows (expected {N}); weights "
              f"{'none' if w is None else f'min {w.min():.2f} max {w.max():.2f}'}", flush=True)
        bad = 0
        r2 = np.random.default_rng(args.seed)
        for i in r2.choice(len(pool), size=min(args.check, len(pool)), replace=False):
            try:
                s = pool[int(i)]
                assert tuple(s["ego_target"].shape) == (15, 7)
            except Exception as exc:
                bad += 1
                print(f"[MIX] window {int(i)} failed: {exc!r}"[:200], flush=True)
        print(f"[MIX] loaded {min(args.check, len(pool)) - bad}/{min(args.check, len(pool))} sample windows OK", flush=True)
        if bad or len(pool) != N:
            return 1
    print(f"[MIX] done in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
