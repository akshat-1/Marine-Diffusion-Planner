#!/usr/bin/env python3
"""Do the synthetic training windows look like what the evaluation rewards?

The paired evaluation showed the synthetic mix INCREASES land crossing on held-out real
detour scenes (midtrain_syn vs midtrain_real: clean cross 0.41 vs 0.32).  This applies the evaluation's
own geometry (train_rl reward raster: 50 m cells, 10 km half extent, 25 m land margin, hull buffer;
scene_flags definitions) to the TRAINING TARGETS of synthetic windows and of real training-split windows:

  * scene category: open / start_inside / detour_expert_violates / clean_detour (raster, and exact
    polygons for the expert check) -- i.e. would the eval call the synthetic target path a crossing?
  * min SDF clearance along the target path (dense 10 m sampling), straight-line clearance to the goal,
    goal distance, path/chord, total course change.

Real windows come from the eval label file (training split only, crc32 holdout excluded); synthetic
windows from the SyntheticPool exactly as train_goal loads them (XML + ref records).  Index caches are
private copies, so nothing shared with running jobs is written.

    python -m avoid_fixed.diagnose_synth_flags --scenario-dir ... --synth-dir ... --labels ... --work DIR
"""
import argparse
import json
import os
import shutil
import time
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .anchor_planner import sample_grid, segment_min_clearance
from .mixed_data import SyntheticPool
from .preparedataset import AISScenarioDataset
from .scene_flags import SCENE_CATEGORIES, categorize, expert_clear_flags_np, scene_geometry_flags_np

KW = dict(obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20, build_reward_rasters=True,
          reward_raster_cell_size_m=50.0, reward_raster_half_extent_m=10000.0, reward_land_margin_m=25.0,
          expert_clear_check=True, expert_clear_margin_m=25.0)


def is_holdout(path, frac=0.3):
    return (zlib.crc32(os.path.basename(str(path)).encode("utf-8")) % 10000) < int(round(frac * 10000))


def densify(path, step):
    out = [path[:1]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)


def features(s):
    sdf = s["reward_land_sdf"].numpy().astype(np.float64)
    org = s["reward_raster_origin"].numpy().astype(np.float64)
    cel = float(s["reward_raster_cell_size"])
    tgt = s["ego_target"].numpy().astype(np.float64)
    goal = s["local_goal"].numpy().astype(np.float64).reshape(2)
    blocked, su, gu = scene_geometry_flags_np(sdf[None], org[None], np.array([cel]), goal[None])
    raster_clear = bool(expert_clear_flags_np(sdf[None], org[None], np.array([cel]), tgt[None, :, :2])[0])
    path = np.vstack([[0.0, 0.0], tgt[:, :2]])
    clr = sample_grid(sdf, org, cel, densify(path, 10.0))
    steps = np.diff(path, axis=0)
    seg_len = np.linalg.norm(steps, axis=1)
    cog = np.arctan2(steps[:, 1], steps[:, 0])[seg_len > 1.0]
    turn = float(np.degrees(np.abs((np.diff(cog) + np.pi) % (2 * np.pi) - np.pi).sum())) if cog.size > 1 else 0.0
    chord = float(np.linalg.norm(path[-1]))
    return dict(
        ok=True, blocked=bool(blocked[0]), start_unclear=bool(su[0]), goal_unclear=bool(gu[0]),
        expert_raster=raster_clear,
        expert_exact=bool(s["expert_clear"]) if "expert_clear" in s else raster_clear,
        min_clear=float(np.nanmin(clr)) if np.isfinite(clr).any() else float("nan"),
        seg_clear=float(segment_min_clearance(sdf, org, cel, goal)),
        start_clear=float(sample_grid(sdf, org, cel, [[0.0, 0.0]])[0]),
        goal_dist=chord, path_over_chord=float(seg_len.sum() / max(chord, 1.0)), turn_deg=turn,
        speed=float(seg_len.mean() / max(float(s.get("dt", 10.0)), 1e-6)) if "dt" in s else float(seg_len.mean() / 10.0),
        ship_len=float(s["ego_length"]),
    )


class FeatureSet(Dataset):
    def __init__(self, items):
        self.items = items              # (tag, dataset, index)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        tag, ds, idx = self.items[i]
        try:
            row = features(ds[idx])
        except Exception as exc:        # keep going; count failures per tag
            row = dict(ok=False, err=repr(exc)[:160])
        row["tag"] = tag
        return row


def q(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray([x for x in a if np.isfinite(x)], float)
    return "n/a" if a.size == 0 else " ".join(f"{np.percentile(a, p):.0f}" for p in ps)


def report(rows):
    tags = sorted({r["tag"] for r in rows})
    print("\n## Scene category of the TRAINING TARGET under the eval's raster (exact polygons for the expert check)")
    print("| tag | n | failed | open | start_inside | detour_expert_violates | clean_detour | target crosses raster (any) "
          "| detour: raster-clear | detour: exact-clear |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in tags:
        rs = [r for r in rows if r["tag"] == t and r["ok"]]
        nf = sum(1 for r in rows if r["tag"] == t and not r["ok"])
        if not rs:
            print(f"| {t} | 0 | {nf} |")
            continue
        b = np.array([r["blocked"] for r in rs])
        su = np.array([r["start_unclear"] for r in rs])
        ex = np.array([r["expert_exact"] for r in rs])
        er = np.array([r["expert_raster"] for r in rs])
        cat = categorize(b, su, ex)
        cnt = np.bincount(cat, minlength=len(SCENE_CATEGORIES)) / len(rs)
        det = b & ~su
        print(f"| {t} | {len(rs)} | {nf} | " + " | ".join(f"{c:.3f}" for c in cnt)
              + f" | {np.mean(~er):.3f} | {np.mean(er[det]) if det.any() else float('nan'):.3f} "
                f"| {np.mean(ex[det]) if det.any() else float('nan'):.3f} |")
    print("\n## Geometry quantiles p5 p25 p50 p75 p95 (detour = blocked & start clear; m / deg)")
    print("| tag | subset | n | min clearance along target | straight-line clearance | goal dist | path/chord x100 | total turn deg |")
    print("|---|---|---|---|---|---|---|---|")
    for t in tags:
        rs = [r for r in rows if r["tag"] == t and r["ok"]]
        for name, sel in (("all", lambda r: True), ("detour", lambda r: r["blocked"] and not r["start_unclear"]),
                          ("open", lambda r: not r["blocked"])):
            ss = [r for r in rs if sel(r)]
            if not ss:
                continue
            print(f"| {t} | {name} | {len(ss)} | {q([r['min_clear'] for r in ss])} | {q([r['seg_clear'] for r in ss])} "
                  f"| {q([r['goal_dist'] for r in ss])} | {q([100 * r['path_over_chord'] for r in ss])} "
                  f"| {q([r['turn_deg'] for r in ss])} |")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--synth-dir", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--work", required=True, help="private dir for index-cache copies and the output rows")
    p.add_argument("--n-syn", type=int, default=3000, help="per synthetic (source, kind) group")
    p.add_argument("--n-real", type=int, default=1500, help="per real label category")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.work, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(1)

    # ---- synthetic pool, loaded like train_goal (private cache copies; nothing shared is written)
    def make(d, cache):
        priv = os.path.join(args.work, "syncache_" + os.path.basename(os.path.dirname(cache)) + "_" + os.path.basename(cache))
        if not os.path.exists(priv) and os.path.isfile(cache):
            shutil.copy2(cache, priv)
        return AISScenarioDataset(scenario_dir=d, index_cache_file=priv, **KW)

    t0 = time.time()
    pool = SyntheticPool(make, args.synth_dir)
    pool.sync()
    n_xml = len(pool.xml.index_map)
    print(f"[DIAG] synthetic pool: {len(pool)} windows ({n_xml} xml, {len(pool.refs.index_map)} refs) "
          f"in {time.time() - t0:.0f}s", flush=True)
    items = []
    groups = {}
    for i, e in enumerate(pool.index_map):
        src = "syn_xml" if i < n_xml else "syn_ref"
        groups.setdefault(f"{src}:{e.get('kind')}", []).append(i)
    for g, idx in sorted(groups.items()):
        print(f"[DIAG]   {g}: {len(idx)}", flush=True)
        pick = rng.choice(idx, size=min(args.n_syn, len(idx)), replace=False)
        items += [(g, pool, int(i)) for i in pick]

    # ---- real training-split windows by eval label category
    lab = np.load(args.labels)
    real = AISScenarioDataset(scenario_dir=args.scenario_dir, **KW)
    if len(real) != int(lab["dataset_len"]):
        raise SystemExit(f"real dataset has {len(real)} windows, labels were made for {int(lab['dataset_len'])}")
    cats = list(lab["categories"]) if "categories" in lab.files else list(SCENE_CATEGORIES)
    train_rows = np.array([not is_holdout(real.index_map[int(i)]["file_path"]) for i in lab["index"]])
    for ci, name in enumerate(cats):
        if name == "start_inside":
            continue
        rows = np.flatnonzero((lab["category"] == ci) & train_rows)
        pick = rng.choice(rows, size=min(args.n_real, rows.size), replace=False)
        items += [(f"real:{name}", real, int(lab["index"][r])) for r in pick]
        print(f"[DIAG] real:{name}: {rows.size} training-split labelled windows, sampling {pick.size}", flush=True)

    loader = DataLoader(FeatureSet(items), batch_size=8, shuffle=False, num_workers=args.workers,
                        collate_fn=lambda b: b, prefetch_factor=4 if args.workers > 0 else None)
    rows, t0 = [], time.time()
    for step, part in enumerate(loader, 1):
        rows += part
        if step % 100 == 0:
            rate = len(rows) / max(time.time() - t0, 1e-6)
            print(f"[DIAG] {len(rows)}/{len(items)} | {rate:.1f}/s | eta {(len(items) - len(rows)) / max(rate, 1e-6) / 60:.1f} min",
                  flush=True)
    with open(os.path.join(args.work, "rows.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    report(rows)


if __name__ == "__main__":
    main()
