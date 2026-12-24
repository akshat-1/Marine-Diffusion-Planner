#!/usr/bin/env python3
"""Time the dataset's geometry (local_tiles map + exact expert check) on real windows (CPU).

One training job hung for 30+ min inside one sample's shapely call.  This samples windows from a label
file (all categories, weighted to coastal ones), times ``AISScenarioDataset.__getitem__`` per window,
prints the slowest ones and exits 1 if any exceeds ``--max-seconds``.

    python -m avoid_fixed.stress_geometry --scenario-dir DIR --labels LABELS.npz
"""
import argparse
import time

import numpy as np

from .preparedataset import GEOMETRY_NAN_EVENTS, AISScenarioDataset


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--per-category", default="open:1000,start_inside:1500,detour_expert_violates:1500,clean_detour:500")
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    lab = np.load(args.labels)
    cats = [str(c) for c in lab["categories"]]
    rng = np.random.default_rng(args.seed)
    picks = []
    for item in args.per_category.split(","):
        name, k = item.split(":")
        idx = lab["index"][lab["category"] == cats.index(name)]
        picks += [(name, int(i)) for i in rng.choice(idx, size=min(int(k), len(idx)), replace=False)]
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", expert_clear_check=True)
    times, t_all = [], time.time()
    for n, (name, i) in enumerate(picks, 1):
        t = time.time()
        ds[i]
        dt = time.time() - t
        times.append((dt, name, i, ds.index_map[i]["file_path"].split("/")[-1]))
        if dt > args.max_seconds:
            print(f"[STRESS] SLOW {dt:.1f}s {name} index={i} {times[-1][3]}", flush=True)
        if n % 500 == 0:
            print(f"[STRESS] {n}/{len(picks)} done, {time.time() - t_all:.0f}s", flush=True)
    arr = np.array([t[0] for t in times])
    print(f"[STRESS] n={len(arr)} p50={np.median(arr):.3f}s p99={np.quantile(arr, .99):.3f}s max={arr.max():.2f}s")
    for dt, name, i, f in sorted(times, reverse=True)[:8]:
        print(f"[STRESS]   {dt:7.2f}s {name:24s} index={i} {f}")
    print(f"[STRESS] geometry NaN events over {len(arr)} windows: {GEOMETRY_NAN_EVENTS} "
          f"(distance_nan rate {GEOMETRY_NAN_EVENTS['distance_nan'] / max(len(arr), 1):.4f} per window)")
    bad = int((arr > args.max_seconds).sum())
    print(f"[STRESS] {'FAIL' if bad else 'OK'}: {bad} window(s) over {args.max_seconds:.0f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
