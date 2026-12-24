"""Split the screened winnable detours (eval_buffer --screen-out shards) into a SELECTION part (model selection /
early stopping inside train_midtrain_v2 --select-keys) and a TEST part (reported numbers only), by source file
(crc32 of the basename), so no scenario file contributes to both.

    python -m avoid_fixed.make_winnable_split --scenario-dir ... --lists 'runs/eval_buffer/winnable_all_s*.npz' \
        --select-frac 0.3 --out-prefix runs/eval_buffer/winnable
  -> winnable_select_keys.json, winnable_select.npz, winnable_test.npz (key detour_goal_ok, eval_buffer indices)

Rule v5 (2026-12-13) adds a second benchmark: --key detour_goal_in_buffer --drop-goal-on-land 1 -> detours whose goal
lies inside the buffer but in water (approach corridor); goals on land are not valid targets.
"""
import argparse
import glob
import json
import os
import zlib

import numpy as np

from .preparedataset import AISScenarioDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--lists", required=True)
    ap.add_argument("--key", default="detour_goal_ok")
    ap.add_argument("--select-frac", type=float, default=0.3)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--drop-goal-on-land", type=int, default=0,
                    help="1: drop scenes whose goal's hull-edge clearance is < 0 (needs the screens' feat_* arrays)")
    args = ap.parse_args()
    # same constructor as eval_buffer.py -> same index order as the screened indices
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    files = sorted(glob.glob(args.lists))
    idx = np.unique(np.concatenate([np.load(f)[args.key] for f in files]).astype(np.int64))
    if args.drop_goal_on_land:
        fid = np.concatenate([np.load(f)["feat_id"] for f in files]).astype(np.int64)
        gclr = np.concatenate([np.load(f)["feat_goal_margin"] + np.load(f)["feat_B"] for f in files])
        n0 = idx.size
        idx = idx[~np.isin(idx, fid[gclr < 0])]
        print(f"[SPLIT] dropped {n0 - idx.size} scenes whose goal is on land", flush=True)
    keys, sel = [], []
    for i in idx:
        e = ds.index_map[int(i)]
        base = os.path.basename(e["file_path"])
        keys.append([base, int(e["ego_id"]), int(e["start_frame"])])
        sel.append((zlib.crc32((base + "|select").encode("utf-8")) % 10000) < int(round(args.select_frac * 10000)))
    sel = np.array(sel, bool)
    with open(args.out_prefix + "_select_keys.json", "w") as fh:
        json.dump([k for k, s in zip(keys, sel) if s], fh)
    np.savez(args.out_prefix + "_select.npz", **{args.key: idx[sel]})
    np.savez(args.out_prefix + "_test.npz", **{args.key: idx[~sel]})
    print(f"[SPLIT] {idx.size} scenes from {len(files)} lists -> select {int(sel.sum())} "
          f"({len({k[0] for k, s in zip(keys, sel) if s})} files), test {int((~sel).sum())}", flush=True)


if __name__ == "__main__":
    main()
