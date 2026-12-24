"""Seed list for synth_apf_astar --seed-keys from the training-split screening (eval_buffer --screen-out with
--screen-split train): real detours (goal outside or inside the buffer; map-error and infeasible starts excluded)
plus a subsample of NEAR-COAST open windows (straight line within NEAR_B x B of the buffer), so the teacher pool
is built on real coastlines with real goals.

    python -m avoid_fixed.make_seed_keys --scenario-dir ... --screens 'runs/data_audit/screen_train_s*.npz' \
        --open-ratio 0.5 --near-b 1.0 --out runs/data_audit/seed_keys.json
"""
import argparse
import glob
import json
import os

import numpy as np

from .preparedataset import AISScenarioDataset

CODES = {"open": 0, "detour_goal_ok": 1, "detour_goal_in_buffer": 2, "phantom": 3, "infeasible": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--screens", required=True)
    ap.add_argument("--open-ratio", type=float, default=0.5, help="near-coast open seeds per detour seed")
    ap.add_argument("--near-b", type=float, default=1.0,
                    help="open seed if the straight line's clearance is < (1 + near_b) x B (passes close to land)")
    ap.add_argument("--conf", type=int, default=1,
                    help="1: add confined-water seeds (tier 1 = max(L, 30 m)): moving ships that start inside 2L but "
                         "at least B_1 from land; all that need avoidance + --conf-straight-ratio of the straight ones")
    ap.add_argument("--conf-straight-ratio", type=float, default=0.5)
    ap.add_argument("--insert-open", type=int, default=0,
                    help=">0: write ONLY this many open-water seeds for --insert-land (moving >= 2 m/s, start at tier 4, "
                         "straight line clear, chord long enough for an island: goal_dist >= 1.8 B4 + L)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(glob.glob(args.screens))
    f = {k: np.concatenate([np.load(p)[f"feat_{k}"] for p in files]) for k in
         ("id", "code", "straight_clear", "B", "L", "speed", "start_margin", "goal_margin")}
    ids, code = f["id"].astype(np.int64), f["code"].astype(int)
    goal_clr = f["goal_margin"] + f["B"]                       # hull-edge clearance of the goal (m)
    det = ids[((code == CODES["detour_goal_ok"]) | (code == CODES["detour_goal_in_buffer"])) & (goal_clr >= 0)]
    near_open = ids[(code == CODES["open"]) & (f["straight_clear"] < (1.0 + args.near_b) * f["B"])]
    rng = np.random.default_rng(args.seed)
    n_open = min(near_open.size, int(round(args.open_ratio * det.size)))
    conf_need = conf_str = np.zeros(0, np.int64)
    if args.conf:
        b1 = np.maximum(f["L"], 30.0)
        conf = (code == CODES["infeasible"]) & (f["speed"] >= 0.5) & (f["start_margin"] + f["B"] >= b1) & (goal_clr >= 0)
        conf_need = ids[conf & (f["straight_clear"] < b1)]
        straight = ids[conf & (f["straight_clear"] >= b1)]
        conf_str = rng.choice(straight, size=min(straight.size, int(round(args.conf_straight_ratio * conf_need.size))),
                              replace=False)
    pick = np.concatenate([det, rng.choice(near_open, size=n_open, replace=False), conf_need, conf_str])
    if args.insert_open > 0:                 # land-insertion seeds only (open water, long enough chord)
        f2 = {k: np.concatenate([np.load(p)[f"feat_{k}"] for p in files]) for k in ("goal_dist", "tier")}
        b4 = np.maximum(4 * f["L"], 100.0)
        ok = ((code == CODES["open"]) & (f2["tier"] >= 4) & (f["speed"] >= 2.0)
              & (f2["goal_dist"] >= 1.8 * b4 + f["L"]))
        Lb = np.digitize(f["L"][ok], [30.0, 80.0, 150.0])           # length bands, sampled ~equally
        w = 1.0 / np.bincount(Lb, minlength=4)[Lb]
        pick = rng.choice(ids[ok], size=min(int(ok.sum()), args.insert_open), replace=False, p=w / w.sum())
        print(f"[SEEDS] insert-open: {int(ok.sum())} eligible open-water windows -> {pick.size} sampled", flush=True)
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    # screen ids are index_map positions: a different index (other files / order) would silently pick wrong windows
    if ids.size > len(ds.index_map) or int(ids.max()) >= len(ds.index_map):
        raise SystemExit(f"[SEEDS] screens cover {ids.size} windows (max id {int(ids.max())}) but {args.scenario_dir} "
                         f"indexes {len(ds.index_map)}: re-screen this directory before making seed keys")
    print(f"[SEEDS] {args.scenario_dir}: {len(ds.index_map)} indexed windows, screens {ids.size} "
          f"(max id {int(ids.max())})", flush=True)
    keys = []
    for i in pick:
        e = ds.index_map[int(i)]
        keys.append([os.path.basename(e["file_path"]), int(e["ego_id"]), int(e["start_frame"])])
    with open(args.out, "w") as fh:
        json.dump(keys, fh)
    print(f"[SEEDS] {len(files)} screens, {ids.size} windows: detour seeds {det.size} "
          f"(goal ok {int((code == 1).sum())}, goal in buffer {int((code == 2).sum())}), near-coast open "
          f"{near_open.size} -> {n_open} sampled; confined seeds {conf_need.size} needing avoidance + {conf_str.size} "
          f"straight; wrote {len(keys)} keys to {args.out}", flush=True)


if __name__ == "__main__":
    main()
