#!/usr/bin/env python3
"""Plot scenario-derived kinematics and shared heuristic stability proxies.

The CommonOcean state contains position, speed, and heading, but no measured
roll or pitch channels.  Accordingly, the heel and acceleration-angle traces
below are clearly labelled proxies.  The heel proxy uses the same ``K_heel``
selection as ``reward_fn.py``; its threshold indicator is a diagnostic and is
not an IMO compliance claim.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from reward_fn import estimate_k_heel_from_ais
except Exception:  # pragma: no cover - allows plotting in a reduced environment
    def estimate_k_heel_from_ais(vessel_type=None, draught=None, beam=None):
        draught = draught if draught and draught > 0 else 5.0
        beam = beam if beam and beam > 0 else 22.0
        gm_t = 0.08 * beam if beam else 1.8
        return (6.0 - draught / 2.0) / max(0.1, gm_t)


def _dynamic_ego(sc, ps):
    prob = list(ps.planning_problem_dict.values())[0] if ps and ps.planning_problem_dict else None
    ego = None
    if prob is not None:
        ego = next((o for o in sc.dynamic_obstacles
                    if o.obstacle_id == prob.planning_problem_id), None)
    if ego is None:
        ego = next((o for o in sc.dynamic_obstacles
                    if getattr(o, "prediction", None) is not None), None)
    if ego is None:
        raise ValueError("No dynamic Ego vessel found")
    return ego


def compute_ship_kinematics(
    scenario_path,
    heel_lever_ratio=None,
    vessel_type=None,
    draught=None,
    beam=None,
):
    from commonocean.common.file_reader import CommonOceanFileReader
    sc, ps = CommonOceanFileReader(scenario_path).open()
    ego = _dynamic_ego(sc, ps)
    states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
    dt = float(getattr(sc, "dt", 10.0))
    time_s = np.arange(len(states), dtype=float) * dt
    pos = np.array([[float(s.position[0]), float(s.position[1])] for s in states])
    orient = np.array([float(getattr(s, "orientation", 0.0)) for s in states])
    speeds_ms = np.array([float(getattr(s, "velocity", 0.0)) for s in states])

    yaw_deg = np.degrees(np.unwrap(orient))
    yaw_rate_degs = np.gradient(yaw_deg, dt)
    yaw_accel_degs2 = np.gradient(yaw_rate_degs, dt)
    accel_ms2 = np.gradient(speeds_ms, dt)
    jerk_ms3 = np.gradient(accel_ms2, dt)
    jerk_mms3 = jerk_ms3 * 1000.0

    # Shared reward-model heuristic: this is not a measured roll channel.
    g = 9.81
    rot_rads = np.radians(yaw_rate_degs)
    lateral_accel = speeds_ms * np.abs(rot_rads)
    if beam is None:
        beam = float(getattr(getattr(ego, "obstacle_shape", None), "width", 22.0))
    k_heel = float(heel_lever_ratio) if heel_lever_ratio is not None else float(
        estimate_k_heel_from_ais(vessel_type=vessel_type, draught=draught, beam=beam)
    )
    heel_proxy_deg = np.degrees(np.arctan((lateral_accel / g) * k_heel))
    heel_rate_degs = np.gradient(heel_proxy_deg, dt)
    heel_accel_degs2 = np.gradient(heel_rate_degs, dt)

    # No pitch sensor exists in this XML.  This is an acceleration-angle proxy,
    # retained under pitch_deg as a compatibility alias for older callers.
    accel_angle_proxy_deg = np.degrees(np.arctan2(accel_ms2, g))
    accel_angle_rate_degs = np.gradient(accel_angle_proxy_deg, dt)
    accel_angle_accel_degs2 = np.gradient(accel_angle_rate_degs, dt)
    heuristic_within_threshold = (
        (np.abs(heel_proxy_deg) <= 10.0)
        & (np.abs(accel_angle_proxy_deg) <= 5.0)
    )

    return {
        "scenario_path": scenario_path,
        "dt": dt,
        "time_s": time_s,
        "pos": pos,
        "yaw_deg": yaw_deg,
        "yaw_rate_degs": yaw_rate_degs,
        "yaw_accel_degs2": yaw_accel_degs2,
        "speeds_ms": speeds_ms,
        "accel_ms2": accel_ms2,
        "jerk_ms3": jerk_ms3,
        "jerk_mms3": jerk_mms3,
        "roll_deg": heel_proxy_deg,
        "roll_proxy_deg": heel_proxy_deg,
        "roll_rate_degs": heel_rate_degs,
        "roll_accel_degs2": heel_accel_degs2,
        "heel_lever_ratio": k_heel,
        "pitch_deg": accel_angle_proxy_deg,
        "pitch_proxy_deg": accel_angle_proxy_deg,
        "pitch_rate_degs": accel_angle_rate_degs,
        "pitch_accel_degs2": accel_angle_accel_degs2,
        "upright_bool": heuristic_within_threshold,
        "stability_proxy_within_threshold": heuristic_within_threshold,
    }


def plot_kinematics(kin, out_path=None):
    time_s = kin["time_s"]
    base_name = os.path.basename(kin["scenario_path"])
    fig = plt.figure(figsize=(16, 16))
    gs = fig.add_gridspec(5, 3)
    fig.suptitle(
        f"Ship Kinematics & Heuristic Stability Proxies\nScenario: {base_name}",
        fontsize=13, fontweight="bold",
    )

    axes = [[fig.add_subplot(gs[row, col]) for col in range(3)] for row in range(4)]
    ax_up = fig.add_subplot(gs[4, :])

    plots = [
        (axes[0][0], "yaw_deg", "Yaw angle derived from heading (deg)", "Yaw (deg)", "navy"),
        (axes[0][1], "yaw_rate_degs", "Yaw rate derived from heading (deg/s)", "ROT (deg/s)", "royalblue"),
        (axes[0][2], "yaw_accel_degs2", "Yaw acceleration (deg/s²)", "d²yaw/dt²", "cornflowerblue"),
        (axes[1][0], "roll_proxy_deg", "Steady-turn heel proxy (deg)", "Heel proxy (deg)", "teal"),
        (axes[1][1], "roll_rate_degs", "Heel-proxy rate (deg/s)", "d proxy/dt", "darkcyan"),
        (axes[1][2], "roll_accel_degs2", "Heel-proxy acceleration (deg/s²)", "d² proxy/dt²", "lightseagreen"),
        (axes[2][0], "pitch_proxy_deg", "Longitudinal acceleration-angle proxy (deg)", "Angle proxy (deg)", "darkgreen"),
        (axes[2][1], "pitch_rate_degs", "Acceleration-angle proxy rate (deg/s)", "d proxy/dt", "forestgreen"),
        (axes[2][2], "pitch_accel_degs2", "Acceleration-angle proxy acceleration", "d² proxy/dt²", "mediumseagreen"),
        (axes[3][0], "speeds_ms", "Forward speed v(t)", "Speed (m/s)", "purple"),
        (axes[3][1], "accel_ms2", "Longitudinal acceleration a(t)", "Accel (m/s²)", "indigo"),
        (axes[3][2], "jerk_mms3", "Longitudinal jerk j(t)", "Jerk (mm/s³)", "darkmagenta"),
    ]
    for ax, key, title, ylabel, color in plots:
        ax.plot(time_s, kin[key], color=color, lw=1.8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    axes[1][0].axhline(10.0, color="red", ls="--", lw=1.2, label="Heuristic reference (10°)")
    axes[1][0].legend(fontsize=8)
    axes[2][0].axhline(5.0, color="orange", ls="--", lw=1.2, label="Heuristic reference (5°)")
    axes[2][0].legend(fontsize=8)

    indicator = kin["stability_proxy_within_threshold"].astype(int)
    ax_up.step(time_s, indicator, where="post", color="green", lw=2.2,
               label="Both proxies within thresholds")
    ax_up.set_ylim(-0.2, 1.2)
    ax_up.set_yticks([0, 1])
    ax_up.set_yticklabels(["OUTSIDE HEURISTIC", "WITHIN HEURISTIC"])
    ax_up.set_title(
        "Stability-proxy threshold diagnostic (not measured roll/pitch or IMO compliance)",
        fontsize=11, fontweight="bold",
    )
    ax_up.set_xlabel("Time (seconds)")
    ax_up.legend(loc="lower right")
    ax_up.grid(True, alpha=0.3)

    plt.tight_layout()
    if out_path is None:
        out_path = os.path.splitext(kin["scenario_path"])[0] + "_kinematics.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ship kinematics and stability-proxy plot: '{out_path}'")


def main():
    ap = argparse.ArgumentParser(description="Plot ship kinematics and stability proxies")
    ap.add_argument("xml", type=str, help="Path to predicted scenario XML file")
    ap.add_argument("--out", type=str, default=None, help="Output PNG path")
    ap.add_argument("--heel-lever-ratio", type=float, default=None,
                    help="Override shared K_heel ratio used by the heuristic")
    ap.add_argument("--vessel-type", type=int, default=None)
    ap.add_argument("--draught", type=float, default=None)
    ap.add_argument("--beam", type=float, default=None)
    args = ap.parse_args()
    kin = compute_ship_kinematics(
        args.xml,
        heel_lever_ratio=args.heel_lever_ratio,
        vessel_type=args.vessel_type,
        draught=args.draught,
        beam=args.beam,
    )
    plot_kinematics(kin, out_path=args.out)


if __name__ == "__main__":
    main()
