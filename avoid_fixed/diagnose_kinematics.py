"""Read-only: why do the expert's velocity targets not integrate to its own positions?

Takes records.npz from diagnose_loss_spikes (per-window pos_vel_gap_m), re-reads the raw CommonOcean
states of the worst-gap windows and of a low-gap control set, and measures, per step:
  * time-step continuity (missing AIS frames inside the window)
  * motion from positions: SOG_pos = |dp|/dt, COG_pos = atan2(dp)
  * the velocity target the dataset builds: R(heading) @ [velocity, velocity_y]
  * drift seen in the track (COG_pos - heading) vs drift encoded in the velocity (course_vel - heading)
  * whether velocity_y is present / non-zero, heading-rate vs yaw_rate
  * the integration gap under backward-rectangle (what training uses), forward-rectangle, trapezoid
and attributes each bad window to a dominant cause.  Nothing is written except the report.

    python -m avoid_fixed.diagnose_kinematics --records runs/diag_spikes/records.npz --scenario-dir ...
"""
import argparse
import collections
import math
import os
import time

import numpy as np

from .preparedataset import AISScenarioDataset, _ordered_states, _state_time_step
from commonocean.common.file_reader import CommonOceanFileReader


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def deg(a):
    return np.degrees(np.abs(wrap(a)))


def analyse(mapping, obs_frames, pred_frames, dt_s):
    sc, _ = CommonOceanFileReader(str(mapping["file_path"])).open()
    dt = float(sc.dt)
    ego = sc.obstacle_by_id(mapping["ego_id"])
    states = _ordered_states(ego)
    s0 = int(mapping["start_frame"])
    win = states[s0:s0 + obs_frames + pred_frames]
    anchor = win[obs_frames - 1]
    tgt = win[obs_frames:]
    seq = [anchor] + list(tgt)                     # anchor + 15 targets
    ts = np.array([_state_time_step(s, i) for i, s in enumerate(win)])
    p = np.array([list(s.position[:2]) for s in seq], dtype=np.float64)
    th = np.array([float(getattr(s, "orientation", 0.0)) for s in seq])
    u = np.array([float(getattr(s, "velocity", 0.0)) for s in seq])
    has_vy = np.array([hasattr(s, "velocity_y") and getattr(s, "velocity_y") is not None for s in seq])
    v = np.array([float(getattr(s, "velocity_y", 0.0) or 0.0) for s in seq])
    r = np.array([float(getattr(s, "yaw_rate", 0.0) or 0.0) for s in seq])
    tseq = np.array([_state_time_step(s, i) for i, s in enumerate(seq)])
    dframes = np.diff(tseq)
    step_dt = dframes * dt
    vel = np.stack([u * np.cos(th) - v * np.sin(th), u * np.sin(th) + v * np.cos(th)], -1)   # world
    dp = np.diff(p, axis=0)                                                                    # 15 steps
    sog = np.linalg.norm(dp, axis=-1) / np.maximum(step_dt, 1e-6)
    cog = np.arctan2(dp[:, 1], dp[:, 0])
    spd_vel = np.linalg.norm(vel, axis=-1)
    course_vel = np.arctan2(vel[:, 1], vel[:, 0])
    moving = sog > 0.5
    # per step k (1..15): compare the step motion with the velocity at its end (what training integrates)
    dir_err = deg(cog - course_vel[1:])
    drift_track = deg(cog - th[1:])               # crab / drift actually seen in the positions
    drift_vel = deg(course_vel[1:] - th[1:])      # drift encoded in the velocity (via velocity_y)
    ratio = spd_vel[1:] / np.maximum(sog, 1e-3)
    hdg_rate = wrap(np.diff(th)) / np.maximum(step_dt, 1e-6)
    # integration gaps from the anchor, world frame, using the scenario dt (as training does)
    true = p[1:] - p[0]
    back = np.cumsum(vel[1:] * dt, 0)
    fwd = np.cumsum(vel[:-1] * dt, 0)
    trap = np.cumsum(0.5 * (vel[1:] + vel[:-1]) * dt, 0)
    g = lambda x: float(np.linalg.norm(x - true, axis=-1).max())
    # gap if direction were taken from the track but speed from the velocity, and vice versa
    vel_dir_from_track = np.stack([spd_vel[1:] * np.cos(cog), spd_vel[1:] * np.sin(cog)], -1)
    vel_speed_from_track = np.stack([sog * np.cos(course_vel[1:]), sog * np.sin(course_vel[1:])], -1)
    m = lambda x: float(np.median(x[moving])) if moving.any() else float("nan")
    mx = lambda x: float(np.max(x[moving])) if moving.any() else float("nan")
    return {
        "dt": dt, "frame_gaps": int((np.diff(ts) != 1).sum()), "max_frame_jump": int(np.diff(ts).max()),
        "has_vy_frac": float(has_vy.mean()), "vy_abs_med": float(np.median(np.abs(v))), "vy_abs_max": float(np.abs(v).max()),
        "u_med": float(np.median(u)), "u_min": float(u.min()),
        "sog_med": m(sog), "sog_max": float(sog.max()), "spd_vel_med": float(np.median(spd_vel[1:])),
        "ratio_med": m(ratio), "dir_err_med": m(dir_err), "dir_err_max": mx(dir_err),
        "drift_track_med": m(drift_track), "drift_track_max": mx(drift_track), "drift_vel_med": m(drift_vel),
        "reverse_frac": float((drift_track[moving] > 135).mean()) if moving.any() else 0.0,
        "yaw_vs_hdgrate_med": float(np.median(np.abs(r[1:] - hdg_rate))),
        "turn_deg": float(np.degrees(abs(wrap(th[-1] - th[0])))), "course_turn_deg": float(np.degrees(abs(wrap(cog[-1] - cog[0])))),
        "gap_back": g(back), "gap_fwd": g(fwd), "gap_trap": g(trap),
        "gap_dir_from_track": g(np.cumsum(vel_dir_from_track * dt, 0)),
        "gap_speed_from_track": g(np.cumsum(vel_speed_from_track * dt, 0)),
        "gap_vy_flipped": g(np.cumsum(np.stack([u * np.cos(th) + v * np.sin(th), u * np.sin(th) - v * np.cos(th)], -1)[1:] * dt, 0)),
        "gap_vy_zero": g(np.cumsum(np.stack([u * np.cos(th), u * np.sin(th)], -1)[1:] * dt, 0)),
        "yaw_sign_agree": (float(np.mean(np.sign(r[1:][np.abs(hdg_rate) > 2e-4]) == np.sign(hdg_rate[np.abs(hdg_rate) > 2e-4])))
                           if (np.abs(hdg_rate) > 2e-4).any() else float("nan")),
        "path_m": float(np.linalg.norm(dp, axis=-1).sum()), "len_m": float(getattr(ego.obstacle_shape, "length", 0.0)),
        "ego_type": str(getattr(ego, "obstacle_type", "")),
        "_steps": (sog, spd_vel[1:], np.degrees(wrap(cog)), np.degrees(wrap(course_vel[1:])), np.degrees(wrap(th[1:])), v[1:], dframes),
    }


def cause(a, gap):
    if a["frame_gaps"] > 0:
        return "missing_frames"
    if a["sog_max"] > 25 or a["spd_vel_med"] > 25:
        return "position_or_speed_outlier"
    if a["reverse_frac"] > 0.3:
        return "heading_reversed(astern_or_flipped)"
    big_dir = a["dir_err_med"] > 15
    big_spd = not (0.7 <= a["ratio_med"] <= 1.3)
    if big_dir and a["drift_track_med"] > 15 and a["drift_vel_med"] < 5:
        return "drift_in_track_not_in_velocity(vy~0)"
    if big_dir:
        return "velocity_direction_wrong(other)"
    if big_spd:
        return "speed_magnitude_mismatch"
    if a["gap_trap"] < 0.5 * a["gap_back"]:
        return "turn_discretisation(backward_rect)"
    return "distributed_small_errors"


def summarise(name, rows):
    keys = [k for k in rows[0] if not k.startswith("_") and isinstance(rows[0][k], (int, float))]
    print(f"\n=== {name}: n={len(rows)}  medians [p90]")
    for k in keys:
        x = np.array([r[k] for r in rows], dtype=float)
        x = x[np.isfinite(x)]
        if len(x):
            print(f"  {k:22s} {np.median(x):10.3f}  [{np.percentile(x, 90):10.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--control", type=int, default=300)
    ap.add_argument("--detail", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rec = np.load(args.records)
    gap, idx = rec["pos_vel_gap_m"], rec["ds_idx"].astype(int)
    ds = AISScenarioDataset(scenario_dir=args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10,
                            max_polylines=20)
    order = np.argsort(-gap)
    top = order[: args.top]
    rng = np.random.default_rng(args.seed)
    low = np.where(gap <= np.median(gap))[0]
    ctrl = rng.choice(low, size=min(args.control, len(low)), replace=False)
    print(f"records={len(gap)} top{args.top} gap range {gap[top].min():.0f}-{gap[top].max():.0f} m | control gap<= {np.median(gap):.0f} m")
    out = {}
    t0 = time.time()
    for name, sel in (("TOP-GAP", top), ("CONTROL", ctrl)):
        rows, fails = [], collections.Counter()
        for j, i in enumerate(sel):
            mp = ds.index_map[idx[i]]
            try:
                a = analyse(mp, 15, 15, None)
            except Exception as exc:          # report, never hide
                fails[type(exc).__name__] += 1
                continue
            a["gap_records"] = float(gap[i])
            a["file"] = f"{os.path.basename(str(mp['file_path']))}:{mp['start_frame']}:ego{mp['ego_id']}"
            a["category"] = mp.get("category", "")
            rows.append(a)
            if j % 50 == 0:
                print(f"  {name} {j}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
        out[name] = rows
        if fails:
            print(f"  {name} load failures: {dict(fails)}")
    for name, rows in out.items():
        summarise(name, rows)
    for name, rows in out.items():
        c = collections.Counter(cause(r, r["gap_records"]) for r in rows)
        print(f"\n=== dominant cause, {name}")
        for k, v in c.most_common():
            sub = [r for r in rows if cause(r, r["gap_records"]) == k]
            print(f"  {k:40s} {v:4d} ({v / len(rows):.2f})  median gap {np.median([r['gap_records'] for r in sub]):7.0f} m")
    for name, rows in out.items():
        fl = np.array([r["gap_vy_flipped"] for r in rows]); ga = np.array([r["gap_back"] for r in rows])
        print(f"\n=== sway sign test, {name}: gap as-is median {np.median(ga):.1f} p90 {np.percentile(ga, 90):.1f} | "
              f"sway flipped median {np.median(fl):.1f} p90 {np.percentile(fl, 90):.1f} | flipped better in {np.mean(fl < ga):.2f} | "
              f"still >100 m after flip: {np.mean(fl > 100):.3f} | yaw_rate sign agrees with d(orientation): "
              f"{np.nanmean([r['yaw_sign_agree'] for r in rows]):.3f}")
        bad = [r for r in rows if r["gap_vy_flipped"] > 100]
        if bad:
            c = collections.Counter(
                "missing_frames" if r["frame_gaps"] else
                "position/speed outlier (>25 m/s)" if (r["sog_max"] > 25 or r["spd_vel_med"] > 25) else
                "speed magnitude mismatch" if not (0.7 <= r["ratio_med"] <= 1.3) else
                "heading reversed/astern" if r["reverse_frac"] > 0.3 else "other" for r in bad)
            print(f"  residual (>100 m after flip) n={len(bad)}: " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
    top_rows = out["TOP-GAP"]
    print("\n=== which single correction closes the gap (TOP-GAP medians, m)")
    for k in ("gap_back", "gap_fwd", "gap_trap", "gap_dir_from_track", "gap_speed_from_track", "gap_vy_flipped", "gap_vy_zero"):
        print(f"  {k:22s} {np.median([r[k] for r in top_rows]):8.1f}")
    print("\n=== concentration (TOP-GAP)")
    print("  unique files:", len({r['file'].split(':')[0] for r in top_rows}), "/", len(top_rows))
    print("  categories:", collections.Counter(r["category"] for r in top_rows).most_common(5),
          "| control:", collections.Counter(r["category"] for r in out["CONTROL"]).most_common(5))
    print("  ego types:", collections.Counter(r["ego_type"] for r in top_rows).most_common(5),
          "| control:", collections.Counter(r["ego_type"] for r in out["CONTROL"]).most_common(5))
    print("  dt values:", collections.Counter(r["dt"] for r in top_rows).most_common(3),
          "| control:", collections.Counter(r["dt"] for r in out["CONTROL"]).most_common(3))
    print("  ship length median top/control:", np.median([r["len_m"] for r in top_rows]), np.median([r["len_m"] for r in out["CONTROL"]]))
    print(f"\n=== per-step detail, worst {args.detail} (sog_pos | speed_vel | COG_pos | course_vel | heading | vy | dframes)")
    for r in top_rows[: args.detail]:
        print(f"-- {r['file']} gap={r['gap_records']:.0f}m cause={cause(r, r['gap_records'])} vy_present={r['has_vy_frac']:.2f}")
        sog, sv, cg, cv, hd, vy, dfr = r["_steps"]
        for k in range(len(sog)):
            print(f"   {k + 1:2d} {sog[k]:7.2f} {sv[k]:7.2f} {cg[k]:8.1f} {cv[k]:8.1f} {hd[k]:8.1f} {vy[k]:7.3f} {int(dfr[k]):3d}")


if __name__ == "__main__":
    main()
