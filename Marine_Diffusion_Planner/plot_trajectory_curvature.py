#!/usr/bin/env python3
"""
Trajectory Shape & Local Curvature Plotter.

Plots the 2D spatial trajectory shape and local curvature profile \kappa(s) for scenario predictions:
  1. 2D Path Map with Color-Coded Curvature Heatmap Line (\kappa in 1/km).
  2. Curvature Profile \kappa(s) vs Cumulative Arc Length (meters).
  3. Cumulative Heading Turn Angle \Delta \psi(s) vs Arc Length (degrees).
  4. Multi-Goal Overlay Comparison (forward vs perp vs opposite turning magnitude).

Usage:
  python3 plot_trajectory_curvature.py multi_goal_results/predicted_scenario_004872_perp.xml
  python3 plot_trajectory_curvature.py --dir multi_goal_results
"""

import os
import sys
import glob
import math
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commonocean.common.file_reader import CommonOceanFileReader
from commonocean.visualization.draw_dispatch_cr import draw_object


def compute_trajectory_curvature(scenario_path):
    sc, ps = CommonOceanFileReader(scenario_path).open()
    prob = list(ps.planning_problem_dict.values())[0] if (ps and len(ps.planning_problem_dict) > 0) else None
    ego = None
    if prob is not None:
        ego = next((o for o in sc.dynamic_obstacles if o.obstacle_id == prob.planning_problem_id), None)
    if ego is None:
        ego = next((o for o in sc.dynamic_obstacles if getattr(o, "prediction", None) is not None), None)
    if ego is None:
        raise ValueError(f"No dynamic Ego vessel found in '{scenario_path}'")

    states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
    dt = float(getattr(sc, "dt", 10.0))

    pos = np.array([[float(s.position[0]), float(s.position[1])] for s in states])
    dx = np.gradient(pos[:, 0], dt)
    dy = np.gradient(pos[:, 1], dt)
    ddx = np.gradient(dx, dt)
    ddy = np.gradient(dy, dt)

    speed_sq = dx**2 + dy**2
    speed_sq_clamped = np.maximum(speed_sq, 1e-4)

    # Local path curvature \kappa = |\dot{x}\ddot{y} - \dot{y}\ddot{x}| / (\dot{x}^2 + \dot{y}^2)^{3/2} (in 1/m)
    num = np.abs(dx * ddy - dy * ddx)
    den = speed_sq_clamped ** 1.5
    kappa_1m = num / den
    kappa_1km = kappa_1m * 1000.0  # Curvature in 1/km (units of 1 / km radius)

    # Arc length s
    seg_lens = np.hypot(np.diff(pos[:, 0]), np.diff(pos[:, 1]))
    arc_length = np.insert(np.cumsum(seg_lens), 0, 0.0)

    # Cumulative heading turn angle
    headings = np.arctan2(dy, dx)
    dh = np.diff(np.unwrap(headings))
    cum_turn_deg = np.insert(np.degrees(np.cumsum(dh)), 0, 0.0)

    # Goal location if available
    goal = None
    if prob is not None:
        g_obj = getattr(prob, "goal", getattr(prob, "goal_region", None))
        if g_obj is not None and len(g_obj.state_list) > 0:
            c = g_obj.state_list[-1].position.center
            goal = np.array([float(c[0]), float(c[1])])

    return {
        "scenario_path": scenario_path,
        "scenario_obj": sc,
        "pos": pos,
        "arc_length": arc_length,
        "kappa_1m": kappa_1m,
        "kappa_1km": kappa_1km,
        "cum_turn_deg": cum_turn_deg,
        "goal": goal,
        "dt": dt,
    }


def plot_single_scenario_curvature(curv, out_path=None):
    pos = curv["pos"]
    kappa_1km = curv["kappa_1km"]
    arc_len = curv["arc_length"]
    cum_turn = curv["cum_turn_deg"]
    base_name = os.path.basename(curv["scenario_path"])

    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2)
    fig.suptitle(f"Trajectory Shape & Curvature Analysis: {base_name}", fontsize=13, fontweight="bold")

    # Panel 1: 2D Spatial Path with Color-Coded Curvature Heatmap
    ax1 = fig.add_subplot(gs[0, :])
    try:
        for st in getattr(curv["scenario_obj"], "static_obstacles", []):
            draw_object(st.obstacle_shape, ax=ax1, draw_params={"shape": {"facecolor": "#C8E6C9", "edgecolor": "#2E7D32", "fill": True}})
    except Exception:
        pass

    # Underlay base line for Matplotlib autoscale registration & high visibility
    ax1.plot(pos[:, 0], pos[:, 1], color="black", lw=4.5, alpha=0.3, zorder=5)
    ax1.plot(pos[:, 0], pos[:, 1], color="deepskyblue", lw=1.5, ls="--", alpha=0.8, zorder=6, label="Trajectory Path")

    # Create line segments color-coded by curvature
    points = pos.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(0.0, max(np.percentile(kappa_1km, 95), 0.1))
    lc = LineCollection(segments, cmap="plasma", norm=norm, linewidth=4.0, alpha=0.95, zorder=8)
    lc.set_array(kappa_1km[:-1])
    line = ax1.add_collection(lc)
    fig.colorbar(line, ax=ax1, label="Curvature \\kappa (1/km)")

    # Directional arrows along path
    n_pts = len(pos)
    step_arrow = max(1, n_pts // 8)
    for i in range(step_arrow, n_pts - 1, step_arrow):
        dx_arr = pos[i+1, 0] - pos[i, 0]
        dy_arr = pos[i+1, 1] - pos[i, 1]
        norm_arr = np.hypot(dx_arr, dy_arr)
        if norm_arr > 1e-3:
            ax1.annotate("", xy=(pos[i, 0] + dx_arr * 0.8, pos[i, 1] + dy_arr * 0.8),
                         xytext=(pos[i, 0], pos[i, 1]),
                         arrowprops=dict(arrowstyle="-|>", color="white", lw=2.0), zorder=9)

    # Start & Goal markers
    ax1.plot(pos[0, 0], pos[0, 1], marker="o", ms=12, color="navy", mec="w", mew=1.5, label="Start (T=0)", zorder=10)
    if curv["goal"] is not None:
        ax1.plot(curv["goal"][0], curv["goal"][1], marker="*", ms=22, color="red", mec="k", mew=1.0, label="Target Goal", zorder=11)

    # Focus viewport around complete trajectory path, start (T=0) & target goal
    all_x = list(pos[:, 0]) + ([curv["goal"][0]] if curv["goal"] is not None else [])
    all_y = list(pos[:, 1]) + ([curv["goal"][1]] if curv["goal"] is not None else [])
    span_x = max(all_x) - min(all_x)
    span_y = max(all_y) - min(all_y)
    margin = max(span_x, span_y) * 0.12 + 600.0
    center_x = (max(all_x) + min(all_x)) / 2.0
    center_y = (max(all_y) + min(all_y)) / 2.0

    ax1.set_xlim(center_x - margin, center_x + margin)
    ax1.set_ylim(center_y - margin, center_y + margin)
    ax1.set_aspect("equal")
    ax1.set_title("1. 2D Spatial Trajectory Path Color-Coded by Local Curvature \\kappa", fontsize=11, fontweight="bold")
    ax1.set_xlabel("World X (m)")
    ax1.set_ylabel("World Y (m)")
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Curvature \kappa Profile vs Distance
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(arc_len, kappa_1km, color="darkmagenta", lw=2.0)
    ax2.fill_between(arc_len, 0, kappa_1km, color="plum", alpha=0.4)
    ax2.set_title("2. Local Path Curvature \\kappa(s) Profile", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Arc Length Distance Traveled s (m)")
    ax2.set_ylabel("Curvature \\kappa (1/km)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Cumulative Heading Turn Angle \Delta \psi(s) vs Distance
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(arc_len, cum_turn, color="teal", lw=2.0)
    ax3.set_title("3. Cumulative Heading Turn Angle \\Delta \\psi(s)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Arc Length Distance Traveled s (m)")
    ax3.set_ylabel("Cumulative Turn Angle (deg)")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if out_path is None:
        out_path = os.path.splitext(curv["scenario_path"])[0] + "_curvature.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"🎉 Saved Trajectory Shape & Curvature Plot: '{out_path}'")


def main():
    ap = argparse.ArgumentParser(description="Plot Trajectory Shape & Local Curvature Profile")
    ap.add_argument("xml", type=str, nargs="?", default=None, help="Path to predicted scenario XML file")
    ap.add_argument("--dir", type=str, default=None, help="Directory containing predicted XML files to analyze")
    ap.add_argument("--out", type=str, default=None, help="Output PNG file path")
    args = ap.parse_args()

    files = []
    if args.xml and os.path.exists(args.xml):
        files = [args.xml]
    elif args.dir and os.path.exists(args.dir):
        files = sorted(glob.glob(os.path.join(args.dir, "predicted_*.xml")))

    if not files:
        # Fallback search
        files = sorted(glob.glob("multi_goal_results/predicted_*.xml"))[:1]

    if not files:
        print("❌ No predicted scenario XML files found.")
        sys.exit(1)

    for f in files:
        try:
            c = compute_trajectory_curvature(f)
            plot_single_scenario_curvature(c, out_path=args.out if len(files) == 1 else None)
        except Exception as exc:
            print(f"  ! Error processing '{f}': {exc}")


if __name__ == "__main__":
    main()
