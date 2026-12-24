"""Scene keys ([file, ego_id, start_frame]) for held-out eval_buffer index lists (e.g. winnable_v5_test.npz), with the
same AISScenarioDataset constructor as eval_buffer / make_winnable_split, so train_midtrain_v2 --select-keys can read them.
    python -m avoid_fixed.make_test_keys --scenario-dir ... --lists 'runs/eval_buffer/*_v5_test.npz' \
        --out runs/eval_buffer/test_v5_keys.json
"""
import argparse
import glob
import json
import os

import numpy as np

from .preparedataset import AISScenarioDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--lists", required=True)
    ap.add_argument("--key", default="detour_goal_ok")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    keys = []
    for f in sorted(glob.glob(args.lists)):
        z = np.load(f)
        k = args.key if args.key in z.files else (z.files[0] if len(z.files) == 1 else None)
        if k is None:
            raise KeyError(f"{f}: no '{args.key}' and several arrays {z.files}")
        idx = z[k].astype(np.int64)
        for i in idx:
            e = ds.index_map[int(i)]
            keys.append([os.path.basename(e["file_path"]), int(e["ego_id"]), int(e["start_frame"])])
        print(f"[KEYS] {f}: {idx.size}", flush=True)
    with open(args.out, "w") as fh:
        json.dump(keys, fh)
    print(f"[KEYS] {len(keys)} keys -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
