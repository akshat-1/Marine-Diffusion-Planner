#!/usr/bin/env python
"""Free scratch space in a generated (coastal) scenario directory by deleting XML files that hold no useful window.

Measured on coastal_cal (2026-12-16): 1.31 GB XML per raw day, but only 19% of the bytes are in files with a
winnable/corridor ("detour") window and 6.5% in files a synthetic pool references.  Keep set:
    files with >= 1 detour window (v5 rule, ANY split: train -> synthetic seeds / RL pools, holdout -> coastal eval)
  U files referenced by any synthetic refs_*.jsonl given with --refs (their "src" must stay loadable)
  U (--keep-seeds) files referenced by seed-key json files (only needed until the synthetic pass has run)
Everything else is deletable: it can be regenerated from the raw day (gen_day.py is deterministic per day).

Dry run by default; --apply deletes and writes runs/data_audit/pruned_<dir>_<date>.txt (one basename per line).
After --apply the dataset index rebuilds itself (removed files -> full rebuild); id-keyed screens must be redone,
while seed keys / refs / RL pools are keyed by (basename, ego, start) and stay valid.
    python avoid_fixed/prune_scenarios.py --scenario-dir $SCRATCH_ROOT/coastal_b1 \
        --screens 'runs/data_audit/coastal_b1_s*.npz' --refs '$SCRATCH_ROOT/synthetic_cb1/refs_*.jsonl' [--apply]
"""
import argparse
import datetime
import glob
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from avoid_fixed.compare_screens import load, window_masks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--screens", required=True, help="glob of eval_buffer --screen-out npz files covering the dir")
    ap.add_argument("--refs", action="append", default=[], help="glob of synthetic refs_*.jsonl (repeatable)")
    ap.add_argument("--seed-keys", action="append", default=[], help="seed-key json files (with --keep-seeds)")
    ap.add_argument("--keep-seeds", action="store_true")
    ap.add_argument("--keep", default="winnable,corridor", help="window categories whose files are kept")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    d = os.path.abspath(a.scenario_dir)
    xml = sorted(f for f in os.listdir(d) if f.endswith(".xml"))
    size = {f: os.path.getsize(os.path.join(d, f)) for f in xml}
    idx = pickle.load(open(os.path.join(d, ".index_cache.pkl"), "rb"))["index_map"]
    fp = np.array([os.path.basename(str(e["file_path"])) for e in idx])
    if not set(fp) <= set(xml):
        raise SystemExit("index cache lists files that are not in the directory: re-index and re-screen first")
    unindexed = set(xml) - set(fp)          # files with no valid window at all: nothing to keep them for

    F = load(a.screens)
    ids = F["id"].astype(int)
    if ids.size != len(idx) or int(ids.max()) >= len(idx):
        raise SystemExit(f"screens cover {ids.size} windows, index has {len(idx)}: screen the whole dir (SPLIT=all)")
    m = window_masks(F, "v5")
    want = np.zeros(ids.size, bool)
    for k in a.keep.split(","):
        want |= m[k.strip()]
    keep = set(fp[ids[want]])
    n_detour = len(keep)

    n_ref = 0
    for g in a.refs:
        for p in glob.glob(g):
            for line in open(p):
                src = json.loads(line)["src"]
                if os.path.dirname(os.path.abspath(src)) == d or os.path.basename(src) in size:
                    keep.add(os.path.basename(src)); n_ref += 1
    if a.keep_seeds:
        for p in a.seed_keys:
            keep |= {e[0] for e in json.load(open(p)) if e[0] in size}

    drop = [f for f in xml if f not in keep]
    tot = sum(size.values()); kb = sum(size[f] for f in keep if f in size); db = tot - kb
    print(f"[PRUNE] {d}: {len(xml)} xml {tot/1e9:.2f} GB | keep {len(keep)} files {kb/1e9:.2f} GB "
          f"({n_detour} with {a.keep} windows, {n_ref} synthetic refs) | delete {len(drop)} files {db/1e9:.2f} GB "
          f"(incl. {len(unindexed)} with no window)")
    if not a.apply:
        print("[PRUNE] dry run: nothing deleted (add --apply)")
        return
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "data_audit",
                       f"pruned_{os.path.basename(d)}_{datetime.date.today():%Y%m%d}.txt")
    with open(out, "a") as fh:
        fh.write("\n".join(drop) + "\n")
    for f in drop:
        os.remove(os.path.join(d, f))
    print(f"[PRUNE] deleted {len(drop)} files; list in {out}; the index rebuilds on next load, re-screen before "
          f"making new seed keys")


if __name__ == "__main__":
    main()
