#!/usr/bin/env python3
"""Quantify the known limits listed in FIXES.md from the label file (CPU only).

1. Goal cap: how many goals lie beyond the 450 m encoder clamp, and how many goals sit inside
   hull-buffered land on the 50 m reward raster (unreachable "safely" by construction).
2. Reward grid: on random labelled windows per category, compare the 50 m raster expert check
   (what the reward/labels use) with the exact-polygon check (preparedataset.expert_path_clear_exact).

    python -m avoid_fixed.check_known_limits --labels LABELS.npz --scenario-dir DIR [--per-category 300]
"""
import argparse
import time

import numpy as np

from .preparedataset import AISScenarioDataset


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", required=True)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--per-category", type=int, default=300)
    p.add_argument("--goal-clamp-m", type=float, default=450.0)
    args = p.parse_args(argv)

    lab = np.load(args.labels)
    cats = [str(c) for c in lab["categories"]]
    cat, gd = lab["category"], lab["goal_dist_m"]
    print(f"=== 1. goal distance vs the {args.goal_clamp_m:.0f} m clamp, goal inside buffered land (50 m raster)")
    for i, c in enumerate(cats):
        m = cat == i
        print(f"{c:24s} n={int(m.sum()):6d} goal>{args.goal_clamp_m:.0f}m={np.mean(gd[m] > args.goal_clamp_m):.3f} "
              f"goal_p50={np.median(gd[m]):.0f}m goal_p90={np.quantile(gd[m], .9):.0f}m "
              f"goal_in_buffered_land={lab['goal_unclear'][m].mean():.3f} expert_clear_raster={lab['expert_clear'][m].mean():.3f}",
              flush=True)

    print(f"=== 2. expert path clear: exact polygons vs 50 m raster ({args.per_category} random windows per category)")
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            expert_clear_check=True)
    rng = np.random.default_rng(0)
    for i, c in enumerate(cats):
        idx = lab["index"][cat == i]
        ras = lab["expert_clear"][cat == i]
        pick = rng.choice(len(idx), size=min(args.per_category, len(idx)), replace=False)
        t = time.time()
        ex = np.array([bool(ds[int(idx[k])]["expert_clear"]) for k in pick])
        ra = ras[pick].astype(bool)
        print(f"{c:24s} n={len(ex)} raster_clear={ra.mean():.3f} exact_clear={ex.mean():.3f} "
              f"exact_clear_but_raster_blocked={np.mean(ex & ~ra):.3f} "
              f"raster_clear_but_exact_blocked={np.mean(~ex & ra):.3f} ({time.time() - t:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
