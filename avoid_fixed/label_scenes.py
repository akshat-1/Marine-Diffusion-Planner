#!/usr/bin/env python3
"""Label dataset windows by scene geometry (CPU only), for hard-scene mining and fixed eval sets.

Uses exactly the trainer's dataset class, raster settings and flag definitions
(``scene_flags``), so a label here is what ``train_rl2`` would compute in-loop.

Output ``.npz``: ``index`` (dataset index), ``category`` (int8 into ``SCENE_CATEGORIES``),
``blocked``, ``start_unclear``, ``goal_unclear``, ``expert_clear``, ``goal_dist_m`` and the
dataset length / settings used, so the trainer can refuse a stale file.

    python -m avoid_fixed.label_scenes --scenario-dir DIR --out labels.npz --num-windows 200000

Refine an existing file with the EXACT-polygon expert check (``preparedataset.expert_path_clear_exact``)
for its detour windows (blocked, start clear) - the 50 m raster wrongly rejects ~25% of those experts:

    python -m avoid_fixed.label_scenes --scenario-dir DIR --refine-from labels.npz --out labels_exact.npz

The refined file adds ``expert_clear_exact`` and re-splits detours into clean_detour /
detour_expert_violates by it.  ``start_inside`` stays raster-judged (the reward is raster-based: every
sample of such a scene counts as crossing).  For non-detour windows ``expert_clear_exact`` copies the
raster flag (open windows agreed 300/300 in check_known_limits).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .reward_dataset import AISRasterRewardDataset, raster_reward_collate
from .scene_flags import (
    SCENE_CATEGORIES,
    categorize,
    expert_clear_flags_np,
    scene_geometry_flags_np,
)


def build_dataset(args):
    return AISRasterRewardDataset(
        scenario_dir=args.scenario_dir, obs_frames=15, pred_frames=15,
        max_agents=10, max_polylines=20,
        reward_raster_cell_size_m=args.cell_size_m,
        reward_raster_half_extent_m=args.half_extent_m,
        reward_land_margin_m=args.land_margin_m,
    )


def _expert_flags(batch):
    return [bool(sample["expert_clear"]) for sample in batch]


def refine(args) -> int:
    from .preparedataset import AISScenarioDataset

    old = np.load(args.refine_from)
    if not bool(old["complete"]):
        raise SystemExit(f"{args.refine_from} is incomplete")
    arrays = {k: old[k] for k in old.files}
    blocked, start_unclear = arrays["blocked"].astype(bool), arrays["start_unclear"].astype(bool)
    detour = blocked & ~start_unclear
    exact = arrays["expert_clear"].astype(bool).copy()
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            expert_clear_check=True, expert_clear_margin_m=args.land_margin_m)
    if len(ds) != int(arrays["dataset_len"]):
        raise SystemExit(f"dataset has {len(ds)} windows, labels were made for {int(arrays['dataset_len'])}")
    rows = np.flatnonzero(detour)
    print(f"[REFINE] exact expert check on {rows.size} detour windows", flush=True)
    loader = DataLoader(Subset(ds, arrays["index"][rows].tolist()), batch_size=64, shuffle=False,
                        num_workers=args.workers, collate_fn=_expert_flags)
    flags, t0 = [], time.time()
    for step, part in enumerate(loader, 1):
        flags.extend(part)
        if step % 20 == 0:
            print(f"[REFINE] {len(flags)}/{rows.size} | {len(flags) / max(time.time() - t0, 1e-6):.1f}/s", flush=True)
    exact[rows] = np.asarray(flags, dtype=bool)
    arrays["expert_clear_exact"] = exact
    arrays["category"] = categorize(blocked, start_unclear, exact)
    arrays["expert_check"] = np.asarray("exact_for_detours")
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, args.out)
    before = np.bincount(old["category"], minlength=len(SCENE_CATEGORIES))
    after = np.bincount(arrays["category"], minlength=len(SCENE_CATEGORIES))
    for i, name in enumerate(SCENE_CATEGORIES):
        print(f"[REFINE] {name:24s} raster={int(before[i]):7d} -> exact={int(after[i]):7d}", flush=True)
    print(f"[REFINE] wrote {args.out}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-windows", type=int, default=200000, help="random windows to label (<=0: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("LABEL_WORKERS", "16")))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cell-size-m", type=float, default=50.0)
    p.add_argument("--half-extent-m", type=float, default=10000.0)
    p.add_argument("--land-margin-m", type=float, default=25.0)
    p.add_argument("--save-every", type=int, default=200, help="batches between partial saves")
    p.add_argument("--refine-from", default=None,
                   help="existing complete label file: re-check its detour windows with exact polygons")
    args = p.parse_args(argv)
    if args.refine_from:
        return refine(args)

    torch.set_num_threads(1)
    dataset = build_dataset(args)
    n_total = len(dataset)
    rng = np.random.default_rng(args.seed)
    if args.num_windows <= 0 or args.num_windows >= n_total:
        indices = np.arange(n_total)
    else:
        indices = np.sort(rng.choice(n_total, size=args.num_windows, replace=False))
    print(f"[LABEL] dataset windows={n_total} | labelling {len(indices)} | workers={args.workers}", flush=True)

    loader = DataLoader(
        Subset(dataset, indices.tolist()), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=raster_reward_collate,
        persistent_workers=False, prefetch_factor=4 if args.workers > 0 else None,
    )
    cols = {k: [] for k in ("blocked", "start_unclear", "goal_unclear", "expert_clear", "goal_dist_m")}
    t0 = time.time()
    done = 0

    def save(final: bool):
        n = sum(len(x) for x in cols["blocked"])
        arrays = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
        cat = categorize(arrays["blocked"], arrays["start_unclear"], arrays["expert_clear"])
        tmp = args.out + ".tmp.npz"
        np.savez_compressed(
            tmp, index=indices[:n].astype(np.int64), category=cat, **arrays,
            categories=np.asarray(SCENE_CATEGORIES), dataset_len=np.int64(n_total),
            cell_size_m=args.cell_size_m, half_extent_m=args.half_extent_m,
            land_margin_m=args.land_margin_m, complete=np.bool_(final),
        )
        os.replace(tmp, args.out)
        counts = {name: int((cat == i).sum()) for i, name in enumerate(SCENE_CATEGORIES)}
        print(f"[LABEL] saved {n} rows ({'final' if final else 'partial'}) -> {args.out} | {counts}", flush=True)

    for step, batch in enumerate(loader, 1):
        sdf = batch["reward_land_sdf"].float().numpy()
        org = batch["reward_raster_origin"].float().numpy()
        cel = batch["reward_raster_cell_size"].float().numpy()
        goal = batch["local_goal"].float().numpy()
        expert = batch["ego_target"][:, :, :2].float().numpy()
        blocked, start_unclear, goal_unclear = scene_geometry_flags_np(sdf, org, cel, goal)
        cols["blocked"].append(blocked)
        cols["start_unclear"].append(start_unclear)
        cols["goal_unclear"].append(goal_unclear)
        cols["expert_clear"].append(expert_clear_flags_np(sdf, org, cel, expert))
        cols["goal_dist_m"].append(np.linalg.norm(goal, axis=1).astype(np.float32))
        done += len(goal)
        if step % 50 == 0:
            rate = done / max(time.time() - t0, 1e-6)
            print(f"[LABEL] {done}/{len(indices)} windows | {rate:.1f}/s | "
                  f"eta {(len(indices) - done) / max(rate, 1e-6) / 60:.1f} min", flush=True)
        if step % args.save_every == 0:
            save(final=False)
    save(final=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
