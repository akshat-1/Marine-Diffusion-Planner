"""Compare synthetic (synth_apf_astar.py) and real windows, feature by feature (KS statistic + quantiles).

Both are read through the same AISScenarioDataset (contract-6 signs), so the comparison is on what the
model actually trains on.  Real windows are sampled from TRAINING files near the coast (the synthetic
starts are near-coast by construction) and split into open / detour with the same exact-geometry rule,
so each synthetic group is compared with its real counterpart.

    python -m avoid_fixed.diagnose_synth_distribution --real-dir ... --synth-dir ... --n-real 6000 --n-synth 6000
"""
import argparse
import math

import numpy as np

from .preparedataset import AISScenarioDataset, _obstacle_geometry

FEATURES = ("speed_mean", "speed_max", "course_change_max_deg", "course_change_total_deg", "yaw_rate_abs_mean",
            "drift_abs_med_deg", "goal_dist_m", "path_over_chord", "ship_len_m", "hist_speed", "oracle_gap_m",
            "start_land_dist_m")


def window_features(sample):
    t = sample["ego_target"].numpy()
    h = sample["ego_history"].numpy()
    dt = float(sample["dt"])
    xy = np.vstack([[0.0, 0.0], t[:, :2]])
    st = np.diff(xy, axis=0)
    sp = np.linalg.norm(st, axis=1) / dt
    cog = np.arctan2(st[:, 1], st[:, 0])
    dc = np.abs((np.diff(cog) + np.pi) % (2 * np.pi) - np.pi)
    moving = sp > 0.5
    drift = np.abs((cog - t[:, 4] + np.pi) % (2 * np.pi) - np.pi)
    integ = np.cumsum(t[:, 2:4] * dt, axis=0)
    chord = np.linalg.norm(t[-1, :2])
    return {
        "speed_mean": sp.mean(), "speed_max": sp.max(),
        "course_change_max_deg": np.degrees(dc.max()) if dc.size else 0.0,
        "course_change_total_deg": np.degrees(dc.sum()),
        "yaw_rate_abs_mean": float(np.abs(t[:, 5]).mean()),
        "drift_abs_med_deg": np.degrees(np.median(drift[moving])) if moving.any() else 0.0,
        "goal_dist_m": float(np.linalg.norm(sample["local_goal"].numpy())),
        "path_over_chord": float(np.linalg.norm(st, axis=1).sum() / max(chord, 1.0)),
        "ship_len_m": float(sample["ego_length"]),
        "hist_speed": float(np.linalg.norm(h[-1, 2:4])),
        "oracle_gap_m": float(np.linalg.norm(integ - t[:, :2], axis=1).max()),
    }


def ks(a, b, wb=None):
    """Two-sample KS statistic; ``wb`` = optional importance weights for ``b``."""
    grid = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), grid, side="right") / a.size
    if wb is None:
        fb = np.searchsorted(np.sort(b), grid, side="right") / b.size
    else:
        o = np.argsort(b)
        cw = np.concatenate([[0.0], np.cumsum(wb[o])]) / wb.sum()
        fb = cw[np.searchsorted(b[o], grid, side="right")]
    return float(np.max(np.abs(fa - fb)))


from .mixed_data import speed_weights   # same rule as the training sampler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", required=True)
    ap.add_argument("--synth-dir", required=True)
    ap.add_argument("--n-real", type=int, default=6000)
    ap.add_argument("--n-synth", type=int, default=6000)
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--near-coast-m", type=float, default=2000.0)
    ap.add_argument("--margin-m", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump-real-speeds", type=str, default=None,
                    help="write the real near-coast moving windows' mean speeds (JSON list) for synth_weights.py")
    args = ap.parse_args()
    from shapely.geometry import LineString, Point
    from .synth_apf_astar import is_holdout

    rng = np.random.default_rng(args.seed)
    kw = dict(obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20, map_mode="local_tiles")
    real = AISScenarioDataset(scenario_dir=args.real_dir, **kw)
    from .mixed_data import SyntheticPool          # XML windows + reference records, as in training
    syn = SyntheticPool(lambda d, c: AISScenarioDataset(scenario_dir=d, index_cache_file=c, **kw), args.synth_dir)
    syn.sync()
    print(f"real windows {len(real)}, synthetic windows {len(syn)}")

    index_map = None

    def land_info(ds, i, sample):
        """(distance from start to land, straight start->endpoint blocked by buffered land) in world frame."""
        from commonocean.common.file_reader import CommonOceanFileReader
        m = index_map[i]
        sc, _ = CommonOceanFileReader(m["file_path"]).open()
        ego = sc.obstacle_by_id(m["ego_id"])
        from .preparedataset import _ordered_states
        stt = _ordered_states(ego)[m["start_frame"]:m["start_frame"] + 30]
        a, e = np.array(stt[14].position[:2]), np.array(stt[29].position[:2])
        if m.get("syn_future") is not None:                      # reference record: synthetic endpoint
            e = np.asarray(m["syn_future"][-1][:2], float)
        from .synth_apf_astar import cropped_scenario
        from .astar_planner import CoastlineGraphPlanner
        L = float(getattr(ego.obstacle_shape, "length", 50.0) or 50.0)
        W = float(getattr(ego.obstacle_shape, "width", 10.0) or 10.0)
        crop = cropped_scenario(sc, a, max(4000.0, float(np.linalg.norm(e - a)) + 3000.0))
        if not crop.static_obstacles:
            return float("inf"), False
        pl = CoastlineGraphPlanner(min_clearance=args.margin_m, edge_clearance=0.0, ego_length=L, ego_width=W,
                                   use_reward_hull_buffer=True)
        pl.build_graph(crop, start_position=a, goal_position=e)       # same land test as the generator
        d = float(pl.coastline_geometry.distance(Point(*a))) if pl.coastline_geometry is not None else float("inf")
        return d, (not pl.segment_is_clear(a, e))

    def collect(ds, n, want_real):
        nonlocal index_map
        index_map = ds.index_map
        rows, tried = [], 0
        for i in rng.permutation(len(ds)):
            if len(rows) >= n or tried > 40 * n:
                break
            tried += 1
            if want_real and is_holdout(index_map[i]["file_path"], args.holdout_frac):
                continue
            try:
                s = ds[int(i)]
                d, blocked = land_info(ds, int(i), s)
            except Exception:
                continue
            if want_real and d > args.near_coast_m:
                continue
            f = window_features(s)
            f["start_land_dist_m"] = d
            f["kind"] = "detour" if blocked else "open"
            rows.append(f)
        return rows

    R, S = collect(real, args.n_real, True), collect(syn, args.n_synth, False)
    n_all = len(R)
    R = [x for x in R if x["speed_mean"] >= 0.5]        # the generator only uses moving ships (mean >= 0.5 m/s)
    if args.dump_real_speeds:
        import json
        with open(args.dump_real_speeds, "w") as fh:
            json.dump([round(float(x["speed_mean"]), 4) for x in R], fh)
    for name, rows in ((f"REAL near-coast moving ({len(R)}/{n_all})", R), ("SYNTHETIC", S)):
        k = np.array([r["kind"] for r in rows])
        print(f"{name}: n={len(rows)} detour fraction {np.mean(k == 'detour'):.3f}")
    print("note: real 'detour' (own endpoint behind land) is mostly berthing/harbour manoeuvring; synthetic\n"
          "detours are compared with it AND with all real moving windows (kinematics should match the latter).")
    q = lambda v, w=None: "/".join(f"{np.percentile(v, p):.2f}" for p in (10, 50, 90)) if w is None else \
        "/".join(f"{v[np.argsort(v)][np.searchsorted(np.cumsum(w[np.argsort(v)]) / w.sum(), p / 100)]:.2f}" for p in (10, 50, 90))
    for label, rg, sg, weighted in (("open vs real open", "open", "open", False),
                                    ("detour vs real detour", "detour", "detour", False),
                                    ("detour vs real all", "all", "detour", False),
                                    ("all vs real all", "all", "all", False),
                                    ("all vs real all, SPEED-WEIGHTED", "all", "all", True)):
        r = [x for x in R if rg == "all" or x["kind"] == rg]
        s = [x for x in S if sg == "all" or x["kind"] == sg]
        if len(r) < 20 or len(s) < 20:
            print(f"\n=== {label}: too few (real {len(r)}, synthetic {len(s)})")
            continue
        w = speed_weights(np.array([x["speed_mean"] for x in r]), np.array([x["speed_mean"] for x in s])) if weighted else None
        print(f"\n=== {label}: real n={len(r)}  synthetic n={len(s)}     (KS < ~0.1 = close; p10/p50/p90)")
        for f in FEATURES:
            a = np.array([x[f] for x in r], float)
            b = np.array([x[f] for x in s], float)
            ok = np.isfinite(b)
            a, b, wb = a[np.isfinite(a)], b[ok], (w[ok] if w is not None else None)
            print(f"  {f:24s} KS {ks(a, b, wb):.3f}   real {q(a):>26s}   synth {q(b, wb):>26s}")


if __name__ == "__main__":
    main()
