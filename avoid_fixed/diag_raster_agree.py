"""Do the RL reward raster (reward_land_sdf, origin/cell layout) and the eval clearance raster (clear_sdf, centred)
agree?  For N RL scenes sample points around the ego and compare: clear_sdf centre clearance vs reward land_sdf.
Expected: land_sdf ~= clear_sdf - (hull radius + reward land margin)."""
import argparse

import numpy as np
import torch

from .reward_dataset import AISRasterRewardDataset
from .reward_fn import _sample_raster_bilinear
from .buffer_rule import sample_clearance, hull_radius, effective_length


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    ds = AISRasterRewardDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                                reward_raster_cell_size_m=50.0, reward_raster_half_extent_m=10000.0,
                                reward_land_margin_m=25.0, map_mode="local_tiles", map_crop_radius_m=2000.0,
                                map_tile_m=300.0,
                                clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    rng = np.random.default_rng(0)
    rows = []
    for i in rng.choice(len(ds), size=args.n, replace=False):
        s = ds[int(i)]
        pts = torch.from_numpy(rng.uniform(-2500, 2500, size=(1, 400, 2)).astype(np.float32))
        c_eval = sample_clearance(s["clear_sdf"][None].float(), pts, 3000.0, 25.0)[0]
        c_rw, ok = _sample_raster_bilinear(s["reward_land_sdf"][None].float(), pts,
                                           s["reward_raster_origin"][None].float(),
                                           s["reward_raster_cell_size"].reshape(1).float())
        c_rw, ok = c_rw[0], ok[0]
        L = effective_length(s["ego_length"].float().reshape(1))
        near = ok & (c_eval.abs() < 1500)
        if near.sum() < 20:
            continue
        diff = (c_eval - c_rw)[near]
        sign_agree = ((c_eval[near] > 0) == (c_rw[near] > -float(hull_radius(L)) - 25.0)).float().mean()
        corr = np.corrcoef(c_eval[near].numpy(), c_rw[near].numpy())[0, 1]
        rows.append((float(diff.median()), float(diff.std()), float(corr), float(sign_agree), float(hull_radius(L))))
        print(f"[RAST] scene {i}: eval - reward median {diff.median():7.1f} m  std {diff.std():6.1f}  corr {corr:.3f} "
              f" water/land agree {sign_agree:.3f}  hull_r {float(hull_radius(L)):.1f}", flush=True)
    a = np.array(rows)
    print(f"[RAST] {len(a)} scenes: median(eval - reward) {np.median(a[:, 0]):.1f} m, median std {np.median(a[:, 1]):.1f}, "
          f"median corr {np.median(a[:, 2]):.3f}, min corr {a[:, 2].min():.3f}", flush=True)


if __name__ == "__main__":
    main()
