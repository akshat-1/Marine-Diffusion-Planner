#!/usr/bin/env python3
"""Build a filtered synthetic pool directory (a SyntheticPool-compatible subset of synth_apf_astar output).

Selects windows by kind and |goal rotation| from the source pool's meta_*.jsonl / refs_*.jsonl records:
  * XML windows -> symlinks (no copies) to the source XMLs,
  * reference windows -> their original refs lines in refs_subset.jsonl,
  * meta_subset.jsonl with the matching meta records (speed / kind / rotation for the sampler weights),
  * real_speeds.json copied (speed importance weights), and the XML index cache pre-built, so a training
    job's rank 0 does not index thousands of XMLs while the other DDP ranks wait.

Motivation (diagnose_synth_flags, 2026-12-09): only ~13% of synthetic detours keep the REAL goal (rotation 0);
the rest aim at goals rotated 20-150 deg, a geometry the eval never asks for.  ``--kinds detour --rots 0``
gives the eval-matched subset.

    python -m avoid_fixed.make_synth_subset --src ~/scratch/synthetic_apf_astar --dst ~/scratch/synthetic_rot0 \
        --kinds detour --rots 0 --check 64
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time


def read_jsonl(path):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield line, json.loads(line)
            except ValueError:
                continue                     # a writer may have been mid-line


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--kinds", default="detour", help="comma list of kinds to keep (detour, open)")
    p.add_argument("--rots", default="0", help="comma list of |rotation| degrees to keep (rounded to int)")
    p.add_argument("--check", type=int, default=64, help="load this many windows through SyntheticPool (0: skip)")
    args = p.parse_args()
    src, dst = os.path.abspath(os.path.expanduser(args.src)), os.path.abspath(os.path.expanduser(args.dst))
    if src == dst:
        raise SystemExit("--dst must differ from --src")
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    rots = {int(round(float(r))) for r in args.rots.split(",") if r.strip()}
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"{dst} exists and is not empty; pick a new directory")
    os.makedirs(dst, exist_ok=True)

    def keep(kind, rot):
        return kind in kinds and rot is not None and int(round(abs(float(rot)))) in rots

    meta = {}
    for path in sorted(glob.glob(os.path.join(src, "meta_*.jsonl"))):
        for line, r in read_jsonl(path):
            if "file" in r:
                meta[r["file"]] = (line, r)
    n_xml = n_ref = 0
    keep_meta = []
    for name, (line, r) in meta.items():
        if name.endswith(".xml") and keep(r.get("kind"), r.get("rot_deg")):
            target = os.path.join(src, name)
            if os.path.isfile(target):
                os.symlink(target, os.path.join(dst, name))
                keep_meta.append(line)
                n_xml += 1
    with open(os.path.join(dst, "refs_subset.jsonl"), "w") as out:
        for path in sorted(glob.glob(os.path.join(src, "refs_*.jsonl"))):
            for line, r in read_jsonl(path):
                rot = r.get("rot_deg", (meta.get(r.get("id"), (None, {}))[1]).get("rot_deg"))
                if keep(r.get("kind"), rot) and os.path.isfile(r.get("src", "")):
                    out.write(line + "\n")
                    n_ref += 1
                    if r.get("id") in meta:
                        keep_meta.append(meta[r["id"]][0])
    with open(os.path.join(dst, "meta_subset.jsonl"), "w") as out:
        out.writelines(m + "\n" for m in keep_meta)
    if os.path.isfile(os.path.join(src, "real_speeds.json")):
        shutil.copy2(os.path.join(src, "real_speeds.json"), os.path.join(dst, "real_speeds.json"))
    with open(os.path.join(dst, "SUBSET.json"), "w") as out:
        json.dump({"src": src, "kinds": sorted(kinds), "rots": sorted(rots), "xml": n_xml, "refs": n_ref,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}, out, indent=1)
    print(f"[SUBSET] {dst}: {n_xml} xml symlinks + {n_ref} refs (kinds={sorted(kinds)} |rot|={sorted(rots)})", flush=True)

    if args.check > 0:
        # Index the XMLs once (cache written into dst) and load a sample exactly like train_goal does.
        import numpy as np
        from .mixed_data import SyntheticPool
        from .preparedataset import AISScenarioDataset

        def make(d, cache):
            return AISScenarioDataset(scenario_dir=d, obs_frames=15, pred_frames=15, max_agents=10,
                                      max_polylines=20, index_cache_file=cache, map_mode="local_tiles",
                                      map_crop_radius_m=2000.0, map_tile_m=300.0, expert_clear_check=True,
                                      expert_clear_margin_m=25.0)
        t0 = time.time()
        pool = SyntheticPool(make, dst)
        pool.sync()
        w = pool.weights("auto")
        print(f"[SUBSET] pool loads: {len(pool)} windows ({len(pool.xml.index_map)} xml, {len(pool.refs.index_map)} refs) "
              f"in {time.time() - t0:.0f}s; weights {'none' if w is None else f'min {w.min():.2f} max {w.max():.2f}'}",
              flush=True)
        if len(pool) != n_xml + n_ref:
            print(f"[SUBSET] WARNING: pool has {len(pool)} windows, expected {n_xml + n_ref}", flush=True)
        rng = np.random.default_rng(0)
        bad = 0
        for i in rng.choice(len(pool), size=min(args.check, len(pool)), replace=False):
            try:
                s = pool[int(i)]
                assert s["ego_target"].shape[0] == 15
            except Exception as exc:
                bad += 1
                print(f"[SUBSET] window {int(i)} failed: {exc!r}"[:200], flush=True)
        print(f"[SUBSET] loaded {min(args.check, len(pool)) - bad}/{min(args.check, len(pool))} sample windows OK", flush=True)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
