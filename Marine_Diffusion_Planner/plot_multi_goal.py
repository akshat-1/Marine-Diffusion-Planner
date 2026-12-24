#!/usr/bin/env python3
"""
Render a multi-goal benchmark figure: for one scenario, overlay the original
input scenario plus the three goal-conditioned trajectories (forward / perp /
opposite) in one plot. Goal markers, initial heading arrow and land polygons
are drawn for orientation.

Usage:
  python3 plot_multi_goal.py multi_goal_results predicted_scenario_004872.xml
  python3 plot_multi_goal.py multi_goal_results            # first scenario found
"""

import os
import sys
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commonocean.common.file_reader import CommonOceanFileReader
from commonocean.visualization.draw_dispatch_cr import draw_object


def load_pred(path):
    sc, ps = CommonOceanFileReader(path).open()
    prob = list(ps.planning_problem_dict.values())[0] if (ps and len(ps.planning_problem_dict) > 0) else None
    ego = None
    if prob is not None:
        ego = next((o for o in sc.dynamic_obstacles if o.obstacle_id == prob.planning_problem_id), None)
    if ego is None:
        ego = next((o for o in sc.dynamic_obstacles if getattr(o, "prediction", None) is not None), None)
    states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
    pos = np.array([[float(s.position[0]), float(s.position[1])] for s in states])
    th0 = float(getattr(states[0], "orientation", 0.0))
    g_obj = getattr(prob, "goal", getattr(prob, "goal_region", None))
    goal = None
    if g_obj is not None and len(g_obj.state_list) > 0:
        c = g_obj.state_list[-1].position.center
        goal = np.array([float(c[0]), float(c[1])])
    return pos, goal, th0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=str, default="multi_goal_results", nargs="?")
    ap.add_argument("input_xml", type=str, nargs="?", default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    # Group predicted files by scenario
    preds = sorted(glob.glob(os.path.join(args.results_dir, "predicted_*.xml")))
    groups = {}
    for p in preds:
        base = os.path.splitext(os.path.basename(p))[0].replace("predicted_", "")
        scen, mode = base.rsplit("_", 1)
        groups.setdefault(scen, {})[mode] = p

    if not groups:
        print(f"No predicted_*.xml in {args.results_dir}")
        sys.exit(1)

    scen = None
    if args.input_xml:
        scen = os.path.splitext(os.path.basename(args.input_xml))[0]
        if scen not in groups:
            print(f"No predictions for {scen}")
            sys.exit(1)
        input_xml = args.input_xml
    else:
        scen = sorted(groups.keys())[0]
        input_xml = os.path.join("downloaded_scenarios", f"{scen}.xml")

    modes = groups[scen]
    fig, ax = plt.subplots(figsize=(14, 12))

    # Land polygons (from input scenario; predicted copies share them)
    try:
        sc_in, _ = CommonOceanFileReader(input_xml).open()
        for st in sc_in.static_obstacles:
            draw_object(st.obstacle_shape, ax=ax, draw_params={"shape": {"facecolor": "#b9a779", "edgecolor": "#8a7d55", "fill": True}})
    except Exception as e:
        print(f"  (land drawing skipped: {e})")

    colors = {"forward": "tab:green", "perp": "tab:orange", "opposite": "tab:red"}
    labels = {"forward": "Goal 1: forward (along heading, far)",
              "perp": "Goal 2: perpendicular (90 deg, far)",
              "opposite": "Goal 3: opposite (against heading, medium)"}

    p0 = None
    th0 = None
    for mode in ["forward", "perp", "opposite"]:
        if mode not in modes:
            continue
        pos, goal, th0 = load_pred(modes[mode])
        p0 = pos[0]
        ax.plot(pos[:, 0], pos[:, 1], color=colors[mode], lw=1.8, alpha=0.9,
                label=f"{labels[mode]}", zorder=4)
        if goal is not None:
            ax.plot(goal[0], goal[1], marker="*", ms=22, color=colors[mode],
                    mec="k", mew=0.7, ls="none", zorder=6)

    # Initial heading arrow
    if p0 is not None and th0 is not None:
        ax.annotate("", xy=(p0[0] + 2500 * np.cos(th0), p0[1] + 2500 * np.sin(th0)),
                    xytext=(p0[0], p0[1]),
                    arrowprops=dict(arrowstyle="-|>", color="navy", lw=2.2), zorder=7)
        ax.plot(p0[0], p0[1], marker="o", ms=10, color="navy", mec="w", mew=1.0, zorder=8)

    ax.set_aspect("equal")
    ax.set_title(f"Multi-Goal Benchmark: {scen}  (navy arrow = initial heading)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.25)
    out_path = args.out or os.path.join(args.results_dir, f"multi_goal_{scen}.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
