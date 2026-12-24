#!/usr/bin/env python3
"""
Analyze multi-goal benchmark outputs.

Verifies each predicted scenario's goal placement (distance + bearing relative
to the Ego's INITIAL heading) and quantifies how much the vessel had to turn.

Usage:
  python3 analyze_multi_goal.py multi_goal_results
"""

import os
import sys
import glob
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation_contract import (
    build_evaluation_metadata,
    evaluation_source_files,
    save_results_with_metadata,
)


def analyze_scenario(path):
    from commonocean.common.file_reader import CommonOceanFileReader
    sc, ps = CommonOceanFileReader(path).open()

    prob = None
    if ps is not None and len(ps.planning_problem_dict) > 0:
        prob = list(ps.planning_problem_dict.values())[0]

    ego = None
    if prob is not None:
        ego = next((o for o in sc.dynamic_obstacles if o.obstacle_id == prob.planning_problem_id), None)
    if ego is None:
        ego = next((o for o in sc.dynamic_obstacles if getattr(o, "prediction", None) is not None), None)
    if ego is None:
        return None

    states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
    pos = np.array([[float(s.position[0]), float(s.position[1])] for s in states])
    th = np.array([float(getattr(s, "orientation", 0.0)) for s in states])

    goal = None
    if prob is not None:
        g_obj = getattr(prob, "goal", getattr(prob, "goal_region", None))
        if g_obj is not None and len(g_obj.state_list) > 0:
            c = g_obj.state_list[-1].position.center
            goal = np.array([float(c[0]), float(c[1])])
    if goal is None:
        return None

    p0 = pos[0]
    straight = float(np.hypot(goal[0] - p0[0], goal[1] - p0[1]))
    seg = np.hypot(np.diff(pos[:, 0]), np.diff(pos[:, 1]))
    path_len = float(seg.sum())
    final_gap = float(np.hypot(goal[0] - pos[-1][0], goal[1] - pos[-1][1]))

    dh = np.unwrap(th)
    net_turn = float(np.degrees((dh[-1] - dh[0] + np.pi) % (2 * np.pi) - np.pi))
    total_turn = float(np.degrees(np.sum(np.abs(np.diff(dh)))))

    bearing_goal = float(np.degrees(np.arctan2(goal[1] - p0[1], goal[0] - p0[0])))
    heading0_deg = float(np.degrees(th[0]))
    rel_bearing = (bearing_goal - heading0_deg + 180.0) % 360.0 - 180.0

    return dict(
        file=os.path.basename(path),
        ego_id=int(ego.obstacle_id),
        n_frames=len(states),
        init_pos=[round(float(p0[0]), 1), round(float(p0[1]), 1)],
        init_heading_deg=round(heading0_deg % 360.0, 1),
        goal_pos=[round(float(goal[0]), 1), round(float(goal[1]), 1)],
        goal_dist_m=round(straight, 1),
        goal_bearing_rel_deg=round(rel_bearing, 1),
        final_pos=[round(float(pos[-1][0]), 1), round(float(pos[-1][1]), 1)],
        final_goal_dist_m=round(final_gap, 1),
        path_len_m=round(path_len, 1),
        detour_ratio=round(path_len / max(straight, 1e-6), 3),
        net_turn_deg=round(net_turn, 1),
        total_turn_deg=round(total_turn, 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=str, nargs="?", default="multi_goal_results")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.results_dir, "predicted_*.xml")))
    if not files:
        print(f"No predicted_*.xml files found in {args.results_dir}")
        sys.exit(1)

    rows = []
    for f in files:
        try:
            r = analyze_scenario(f)
            if r:
                rows.append(r)
        except Exception as e:
            print(f"  ! {os.path.basename(f)}: {e}")

    hdr = (f"{'scenario':30s} {'mode':9s} {'goalDist':>9s} {'goalBear':>9s} "
           f"{'netTurn':>8s} {'absTurn':>8s} {'detour':>7s} {'finalD':>8s} {'frames':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        base = os.path.basename(r["file"]).replace("predicted_", "").replace(".xml", "")
        scen, mode = base.rsplit("_", 1)
        print(f"{scen:30s} {mode:9s} {r['goal_dist_m']:9.0f} {r['goal_bearing_rel_deg']:+9.1f} "
              f"{r['net_turn_deg']:+8.1f} {r['total_turn_deg']:8.1f} {r['detour_ratio']:7.2f} "
              f"{r['final_goal_dist_m']:8.0f} {r['n_frames']:6d}")

    out_json = os.path.join(args.results_dir, "turn_analysis.json")
    metadata = build_evaluation_metadata(
        checkpoint_path=None,
        scenario_paths=files,
        config={"tool": "analyze_multi_goal", "results_dir": os.path.abspath(args.results_dir)},
        seed=0,
        use_ema=False,
        source_files=evaluation_source_files(__file__),
        repo_root=os.path.dirname(os.path.abspath(__file__)),
    )
    save_results_with_metadata(out_json, out_json + ".meta.json", rows, metadata)
    print(f"\nSaved {len(rows)} analyses to {out_json}")


if __name__ == "__main__":
    main()
