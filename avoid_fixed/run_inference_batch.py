#!/usr/bin/env python3
"""Batch closed-loop inference + trajectory plots for one checkpoint.

Run from the directory that contains the avoid_fixed package:
    python -m avoid_fixed.run_inference_batch --checkpoint .../checkpoint_epoch_100.pt --per-category 4
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from . import splits as _splits
from .inference_direct import _load_model, run_single_goal

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = {
    "Easy Case (No Coastlines)": "easy",
    "Medium Case (Lesser Coastlines)": "medium",
    "Complex Case (Lots of Coastlines)": "complex",
}


def _polys(shape):
    obj = getattr(shape, "shapely_object", None)
    if obj is None:
        return []
    return list(getattr(obj, "geoms", [obj]))


def expert_track(xml_in, ego_id=None):
    """Return (ego_id, Nx2 recorded ego track) using the same ego choice as inference."""
    from commonocean.common.file_reader import CommonOceanFileReader
    from .inference_direct import _select_ego
    scenario, problems = CommonOceanFileReader(xml_in).open()
    ego = _select_ego(scenario, problems, ego_id=ego_id)
    states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
    return int(ego.obstacle_id), np.array([s.position for s in states], dtype=float)


def is_holdout(fname, frac=0.3):
    return _splits.eval_holdout(fname, frac)


def detour_goal(scenario_stem, anchor, real_goal, seed=0, min_clear_m=150.0):
    """Rotated/scaled real goal that lies in water but behind land (same recipe as synth_apf_astar)."""
    import math
    from shapely.geometry import LineString, Point
    from .compare_land import land_of
    land = land_of(scenario_stem)
    if land is None:
        return None
    rel = np.asarray(real_goal, float) - np.asarray(anchor, float)
    opts = [(sc, math.radians(a)) for sc in (1.0, 1.5) for a in (30, -30, 60, -60, 90, -90)]
    random.Random(f"{scenario_stem}:{seed}").shuffle(opts)
    for sc, a in opts:
        c, s_ = math.cos(a), math.sin(a)
        g = np.asarray(anchor, float) + sc * np.array([c * rel[0] - s_ * rel[1], s_ * rel[0] + c * rel[1]])
        if land.distance(Point(*g)) >= min_clear_m and LineString([anchor, g]).intersects(land):
            return g
    return None


def plot_result(xml_out, result, path, title, expert_xy=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from commonocean.common.file_reader import CommonOceanFileReader

    scenario, _ = CommonOceanFileReader(xml_out).open()
    ego_id = result["ego_id"]
    fig, ax = plt.subplots(figsize=(7, 7))
    for st in scenario.static_obstacles:
        for p in _polys(getattr(st, "obstacle_shape", None)):
            if hasattr(p, "exterior"):
                x, y = p.exterior.xy
                ax.fill(x, y, color="#c8b99a", ec="#8a7a5a", lw=0.5, zorder=1)
    ego_xy = None
    for obs in scenario.dynamic_obstacles:
        states = [obs.initial_state] + (list(obs.prediction.trajectory.state_list)
                                        if getattr(obs, "prediction", None) is not None else [])
        xy = np.array([s.position for s in states], dtype=float)
        if obs.obstacle_id == ego_id:
            ego_xy = xy
        else:
            ax.plot(xy[:, 0], xy[:, 1], color="#9aa5b1", lw=0.8, zorder=2)
            ax.plot(xy[0, 0], xy[0, 1], "o", color="#9aa5b1", ms=3, zorder=2)
    goal = result["goal"]
    if expert_xy is not None:
        ax.plot(expert_xy[:, 0], expert_xy[:, 1], "--", color="#1f77b4", lw=1.5, zorder=3, label="recorded (expert)")
    if ego_xy is not None:
        ax.plot(ego_xy[:15, 0], ego_xy[:15, 1], color="black", lw=2.0, zorder=4, label="history (15)")
        ax.plot(ego_xy[14:, 0], ego_xy[14:, 1], color="#d62728", lw=2.0, zorder=5, label="predicted")
        ax.plot(ego_xy[14, 0], ego_xy[14, 1], "o", color="black", ms=6, zorder=6)
        pts = np.vstack([ego_xy, [goal]] + ([expert_xy] if expert_xy is not None else []))
    else:
        pts = np.array([goal])
    ax.plot(goal[0], goal[1], "*", color="#2ca02c", ms=16, zorder=6, label="goal")
    ax.add_patch(plt.Circle(goal, 200.0, fill=False, ls="--", color="#2ca02c", zorder=6))
    lo, hi = pts.min(0), pts.max(0)
    c, half = (lo + hi) / 2, max((hi - lo).max() / 2 * 1.15, 1500.0)
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect("equal")
    ax.set_facecolor("#eaf2f8")
    ax.legend(loc="upper right", fontsize=8)
    status = "REACHED" if result["reached_goal"] else result["termination_reason"]
    ax.set_title(f"{title}\n{status} | final {result['final_goal_dist']:.0f} m | "
                 f"steps {result['predicted_steps']} | coll s={result['static_collisions']} "
                 f"d={result['dynamic_collisions']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return ego_xy


def land_clearance_stats(stem, xy, ego_id, xml_in):
    """Clearance of the driven path (after the 15 history frames) to raw land, minus the hull radius, and the share
    of steps inside the open-water buffer B = max(4L, 100 m) / confined max(L, 30 m)."""
    from shapely import points as _pts
    from .buffer_rule import effective_length, hull_radius, tier_buffer
    from .compare_land import land_of
    land = land_of(stem)
    if land is None or len(xy) == 0:
        return {"min_clear_m": None}
    from commonocean.common.file_reader import CommonOceanFileReader
    sc, _ = CommonOceanFileReader(xml_in).open()
    ob = next((o for o in sc.dynamic_obstacles if o.obstacle_id == ego_id), None)
    L = float(getattr(getattr(ob, "obstacle_shape", None), "length", 120.0)) if ob is not None else 120.0
    Le = float(effective_length(L))
    d = land.distance(_pts(np.asarray(xy, float))) - float(hull_radius(Le))
    return {"min_clear_m": float(d.min()), "frac_in_buffer4": float((d < float(tier_buffer(Le, 4.0))).mean()),
            "frac_in_confined": float((d < float(tier_buffer(Le, 1.0))).mean()), "frac_on_land": float((d < 0).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scenario-dir", default=os.path.join(ROOT, "downloaded_scenarios"))
    p.add_argument("--classification", default=os.path.join(ROOT, "scenario_case_classification.json"))
    p.add_argument("--per-category", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw", action="store_true", help="use raw weights instead of EMA")
    p.add_argument("--diffusion-steps", type=int, default=6)
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--goal-mode", choices=["auto", "expert", "detour"], default="expert",
                   help="expert: goal = end of the recorded ego track (needs >= --min-goal-m); auto: inference_direct's heading projection")
    p.add_argument("--min-goal-m", type=float, default=2000.0)
    p.add_argument("--holdout-only", action="store_true", help="only held-out files (crc32 split, never used for synthetic data)")
    p.add_argument("--arrival-dist", type=float, default=200.0)
    p.add_argument("--categories", default="easy,medium,complex")
    p.add_argument("--guide", default=None, help="sampling-time land guidance spec, e.g. 0.3x8g0.5 (default off)")
    p.add_argument("--local-goal", choices=["straight", "water"], default="straight",
                   help="per-replan local goal: straight-line point (default) or the point 450 m along the water-only "
                        "shortest path (diagnostic)")
    p.add_argument("--scene-list", default=None,
                   help="json list of scenario files or [file, ego_id, start] keys (e.g. eval_buffer/test_v5_keys.json); "
                        "replaces --classification, all scenes get category 'test'")
    p.add_argument("--require-land-crossing", action="store_true",
                   help="expert goals: keep only scenes whose straight line anchor->goal crosses land")
    p.add_argument("--max-scenes", type=int, default=0, help="stop after this many finished scenes (0 = no cap)")
    p.add_argument("--guide-mode", choices=["eval", "closed_loop"], default="eval",
                   help="eval: the eval rule unchanged; closed_loop: tier floored at 1, no pull to a local goal in the buffer")
    p.add_argument("--steps-per-plan", type=int, default=15,
                   help="plan steps executed before replanning (1-15; synth_rollout.py uses 5)")
    p.add_argument("--state-update", choices=["rollout", "legacy"], default="rollout",
                   help="rollout = state update of synth_rollout.py (2026-12-23 heading fix); legacy = pre-fix")
    args = p.parse_args()
    from . import compare_land
    compare_land.SCEN_DIR = args.scenario_dir          # land_of() reads the scenarios being run

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    picks = []
    if args.scene_list:
        items = json.load(open(args.scene_list))
        files = sorted({(it if isinstance(it, str) else it[0]) for it in items})
        files = [f for f in files if os.path.exists(os.path.join(args.scenario_dir, f))
                 and (not args.holdout_only or is_holdout(f))]
        rng.shuffle(files)
        picks = [("test", f) for f in files]
        CASES["test"] = "test"
    cases = {} if args.scene_list else json.load(open(args.classification))["cases"]
    for case, tag in ([] if args.scene_list else CASES.items()):
        if tag not in args.categories.split(","):
            continue
        avail = sorted(f for f in cases.get(case, []) if os.path.exists(os.path.join(args.scenario_dir, f))
                       and (not args.holdout_only or is_holdout(f)))
        rng.shuffle(avail)
        picks += [(tag, f) for f in avail[: args.per_category * (15 if args.goal_mode == "detour" else 3)]]  # oversample; short tracks get skipped

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = _load_model(args.checkpoint, device, use_ema=not args.raw)
    rows = []
    done = {}
    for tag, fname in picks:
        if done.get(tag, 0) >= args.per_category:
            continue
        if args.max_scenes and sum(done.values()) >= args.max_scenes:
            break
        stem = os.path.splitext(fname)[0]
        xml_out = os.path.join(args.out, f"pred_{tag}_{stem}.xml")
        xml_in = os.path.join(args.scenario_dir, fname)
        t0 = time.time()
        try:
            ego_id, exp_xy = expert_track(xml_in)
            gx = gy = None
            if args.goal_mode == "detour":
                anchor = exp_xy[min(14, len(exp_xy) - 1)]
                if np.linalg.norm(exp_xy[-1] - anchor) < args.min_goal_m:
                    continue
                g = detour_goal(stem, anchor, exp_xy[-1], seed=args.seed)
                if g is None:
                    continue
                gx, gy = map(float, g)
            elif args.goal_mode == "expert":
                anchor = exp_xy[min(14, len(exp_xy) - 1)]
                if np.linalg.norm(exp_xy[-1] - anchor) < args.min_goal_m:
                    rows.append({"category": tag, "scenario": stem, "skipped": "expert track too short"})
                    continue
                gx, gy = map(float, exp_xy[-1])
                if args.require_land_crossing:
                    from shapely.geometry import LineString
                    from .compare_land import land_of
                    land = land_of(stem)
                    if land is None or not LineString([anchor, (gx, gy)]).intersects(land):
                        continue
            res = run_single_goal(xml_in, goal_x=gx, goal_y=gy, ego_id=ego_id, output_path=xml_out,
                                  diffusion_steps=args.diffusion_steps, max_frames=args.max_frames,
                                  arrival_dist=args.arrival_dist,
                                  device=device, seed=args.seed, use_ema=not args.raw,
                                  model_bundle=bundle, checkpoint_path=args.checkpoint, guide=args.guide,
                                  guide_mode=args.guide_mode, goal_source=args.local_goal,
                                  steps_per_plan=args.steps_per_plan, state_update=args.state_update)
        except Exception as exc:  # keep going; record the failure
            rows.append({"category": tag, "scenario": stem, "error": repr(exc)})
            print(f"[batch] {stem}: ERROR {exc!r}", flush=True)
            continue
        res.update(category=tag, scenario=stem, seconds=round(time.time() - t0, 1))
        res["plot"] = os.path.join(args.out, f"{tag}_{stem}.png")
        pred_xy = plot_result(xml_out, res, res["plot"], f"{tag}: {stem} (ego {res['ego_id']})", expert_xy=exp_xy)
        k = min(len(pred_xy), len(exp_xy)) - 15
        if k > 0:  # displacement vs the recorded future over the overlapping horizon
            e = np.linalg.norm(pred_xy[15:15 + k] - exp_xy[15:15 + k], axis=1)
            res["ade_m"], res["fde_m"], res["horizon"] = float(e.mean()), float(e[-1]), int(k)
        res["expert_len_m"] = float(np.linalg.norm(np.diff(exp_xy, axis=0), axis=1).sum())
        res.update(land_clearance_stats(stem, pred_xy[15:], res["ego_id"], xml_in))
        rows.append(res)
        done[tag] = done.get(tag, 0) + 1
        print(f"[batch] {tag:7s} {stem} reached={res['reached_goal']} dist={res['final_goal_dist']:.0f}m "
              f"steps={res['predicted_steps']} coll=({res['static_collisions']},{res['dynamic_collisions']}) "
              f"{res['seconds']}s", flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    ok = [r for r in rows if "error" not in r and "skipped" not in r]
    print("\n| category | n | reached | static-coll runs | dynamic-coll runs | median final dist (m) | median ADE (m) | median FDE (m) |")
    print("|---|---|---|---|---|---|---|---|")
    for tag in list(CASES.values()) + ["all"]:
        rs = [r for r in ok if tag == "all" or r["category"] == tag]
        if not rs:
            continue
        print(f"| {tag} | {len(rs)} | {sum(r['reached_goal'] for r in rs)}/{len(rs)} | "
              f"{sum(r['static_collisions'] > 0 for r in rs)} | {sum(r['dynamic_collisions'] > 0 for r in rs)} | "
              f"{np.median([r['final_goal_dist'] for r in rs]):.0f} | "
              f"{np.median([r['ade_m'] for r in rs if 'ade_m' in r]):.0f} | "
              f"{np.median([r['fde_m'] for r in rs if 'fde_m' in r]):.0f} |")
    mc = [r for r in ok if r.get("min_clear_m") is not None]
    if mc:
        print(f"\nland: n={len(mc)} | hull on land (min clear < 0): {sum(r['min_clear_m'] < 0 for r in mc)} | "
              f"static-collision runs: {sum(r['static_collisions'] > 0 for r in mc)} | median min clear "
              f"{np.median([r['min_clear_m'] for r in mc]):.0f} m | mean share of steps inside 4L buffer "
              f"{np.mean([r['frac_in_buffer4'] for r in mc]):.3f} | reached & never on land "
              f"{sum(r['reached_goal'] and r['min_clear_m'] >= 0 for r in mc)}/{len(mc)}")
    ge = [int(r.get("geometry_errors", 0)) for r in ok]
    print(f"\ngeometry errors in land checks (raw-outline fallback used): {sum(ge)} in "
          f"{sum(g > 0 for g in ge)}/{len(ok)} runs")
    wl = [w for r in ok for w in r.get("water_log", [])]
    if wl:
        fb = sum("fallback" in w for w in wl)
        turns = [abs(w["turn_deg"]) for w in wl if "turn_deg" in w]
        print(f"water goal: {len(wl)} replans, {fb} ({fb / len(wl):.1%}) without a water route (straight goal kept); "
              f"median |turn vs straight| {np.median(turns) if turns else float('nan'):.1f} deg, "
              f"share > 20 deg {np.mean([t > 20 for t in turns]) if turns else float('nan'):.2f}")
    errs = [r for r in rows if "error" in r]
    if errs:
        print(f"\n{len(errs)} errors: " + "; ".join(f"{r['scenario']}: {r['error'][:80]}" for r in errs))


if __name__ == "__main__":
    main()
