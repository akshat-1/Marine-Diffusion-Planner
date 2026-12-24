"""Per-window sampling weights for REAL training rows, from the training-split screens (eval_buffer --screen-out
features, classified with compare_screens.window_masks under rule v5).  Consumed by train_midtrain_v2 --real-weights.

User decision 2026-12-14 (window-level selection instead of more raw-AIS filtering): upweight the real windows that
teach land avoidance, skip the ones that cannot (map errors, starts already inside the buffer).

2026-12-15 fix (midv5 showed no transfer): real ships do not detour -- the REAL path itself breaks the buffer in 92% of
winnable and ~100% of corridor windows (37% of winnable even cross land), so upweighting them taught violation.
--drop-expert-viol (default on) gives weight 0 to every real window whose own future path is closer to land than the
rule allows: expert_clear < min(B_tier, max(goal clearance, 0)) (the corridor floor; a lower bound on violations).

    python -m avoid_fixed.make_real_weights --scenario-dir ... --screens 'runs/data_audit/screen_train_s*.npz' \
        --out runs/data_audit/real_weights_v5.npz
"""
import argparse
import glob
import os

import numpy as np

from .compare_screens import load, window_masks

DEFAULT_W = {"winnable": 4.0, "corridor": 4.0, "near_open": 2.0, "open": 1.0, "goal_on_land": 0.5,
             "phantom": 0.0, "tier0": 0.0}
# v5 category of every window (saved as 'cat' + 'cats'; train_rl --scene-pools samples RL scenes by it)
CATS = ("open", "near_open", "goal_on_land", "corridor", "winnable", "tier0", "phantom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--screens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-expert-viol", type=int, default=1)
    for k, v in DEFAULT_W.items():
        ap.add_argument(f"--w-{k.replace('_', '-')}", type=float, default=v)
    args = ap.parse_args()
    wts = {k: getattr(args, f"w_{k}") for k in DEFAULT_W}

    from .preparedataset import AISScenarioDataset
    F = load(args.screens)
    m = window_masks(F, "v5")
    # precedence: map error and tier 0 first (never sampled), then detours, then near-coast before plain open
    w = np.full(len(F["id"]), wts["open"])
    cat = np.zeros(len(F["id"]), np.int8)                          # CATS index, same precedence as the weights
    for k in ("open", "near_open", "goal_on_land", "corridor", "winnable", "tier0", "phantom"):
        w[m[k]] = wts[k]
        cat[m[k]] = CATS.index(k)
    files = sorted(glob.glob(args.screens))
    ex = np.concatenate([np.load(f)["feat_expert_clear"] for f in files]).astype(float)
    L = F["L"].astype(float)
    c0, gclr = F["start_margin"] + F["B"], F["goal_margin"] + F["B"]
    b4, b2, b1 = np.maximum(4 * L, 100.0), np.maximum(2 * L, 100.0), np.maximum(L, 30.0)
    Bt = np.where(c0 >= b4, b4, np.where(c0 >= b2, b2, b1))          # tier-0 rows already weight 0
    viol = ex < np.minimum(Bt, np.maximum(gclr, 0.0))
    for k in ("winnable", "corridor", "near_open", "open", "goal_on_land"):
        print(f"[REALW] {k:12s} n={int(m[k].sum()):7d} real path breaks rule {viol[m[k]].mean() if m[k].any() else 0:6.1%}")
    if args.drop_expert_viol:
        w[viol] = 0.0
    # same constructor as eval_buffer.py -> same window ids
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    base, ego, start = [], [], []
    for i in F["id"].astype(np.int64):
        e = ds.index_map[int(i)]
        base.append(os.path.basename(e["file_path"]))
        ego.append(int(e["ego_id"]))
        start.append(int(e["start_frame"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, base=np.array(base), ego=np.array(ego, np.int64), start=np.array(start, np.int64),
             w=w.astype(np.float32), cat=cat, cats=np.array(CATS), expert_viol=viol)
    useful = (m["winnable"] | m["corridor"])
    print(f"[REALW] {len(w)} windows from {len(glob.glob(args.screens))} screens -> {args.out} | weights {wts}")
    print(f"[REALW] zero-weight {int((w == 0).sum())} | sampled share: detours (winnable + corridor) "
          f"{(w * useful).sum() / w.sum():.1%} (unweighted {useful.mean():.1%}), near-coast open "
          f"{(w * m['near_open']).sum() / w.sum():.1%}, open water {(w * (m['open'] & ~m['near_open'])).sum() / w.sum():.1%}")


if __name__ == "__main__":
    main()
