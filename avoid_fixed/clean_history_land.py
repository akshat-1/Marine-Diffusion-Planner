"""Permanently delete synthetic windows whose REAL 15-frame ego history crosses land (user request 2026-12-20).

Every synthetic window keeps the recorded AIS history; in 7.3% of synthetic_mix8 that history runs through land
polygons (audit_history_land.py).  This rewrites, in place, every refs_*.jsonl of the given pool
dirs without those windows, and drops the matching meta_*.jsonl records (keyed by window id).  The criterion is the
generator's own check (preparedataset.history_crosses_land, used by --history-land-check 1 for new pools), applied
to the scenario's raw land plus the window's inserted land (if any).

Only window ids are logged (<log>/removed_ids.jsonl: dir, file, id); the removed records are not kept.

    python -m avoid_fixed.clean_history_land --dirs /scratch/$USER/synthetic_v5s,/scratch/$USER/synthetic_mix8 \
        --log runs/data_audit/hist_land_clean --procs 16 [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
from multiprocessing import Pool

import numpy as np


MARGIN_BEAM = 0.5      # set from --history-margin-beam in main (inherited by fork workers)


def _check(job):
    """job = (src, [(key, ego, start_frame, inserted_land or None), ...]) -> [(key, crosses or None, error)]"""
    from commonocean.common.file_reader import CommonOceanFileReader
    from shapely.geometry import Polygon
    from .preparedataset import _obstacle_geometry, _ordered_states, history_crosses_land, history_margin_m
    src, items = job
    try:
        sc, _ = CommonOceanFileReader(src).open()
        land = [g for g in (_obstacle_geometry(o) for o in (sc.static_obstacles or ())) if g is not None and not g.is_empty]
    except Exception as exc:
        return [(k, None, f"read: {exc!r}"[:160]) for k, *_ in items]
    out = []
    for key, ego, s0, ins in items:
        try:
            ob = sc.obstacle_by_id(int(ego))
            st = _ordered_states(ob)
            h = np.array([s.position[:2] for s in st[s0:s0 + 15]], float)
            if len(h) != 15:
                raise ValueError("short history")
            geoms = list(land) + ([Polygon(np.asarray(r, float)) for r in ins] if ins else [])
            out.append((key, bool(history_crosses_land(h, geoms, margin_m=history_margin_m(getattr(ob.obstacle_shape, "width", 0.0), MARGIN_BEAM))), None))
        except Exception as exc:
            out.append((key, None, repr(exc)[:160]))
    return out


def _real_files(dirs, pattern, seen=None):
    """[(dir, real path)] of pattern files: symlinks resolved to their target (rewritten once, in place, so links
    stay links), broken links skipped, each real file listed once across all dirs."""
    seen = set() if seen is None else seen
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, pattern))):
            rp = os.path.realpath(f)
            if not os.path.isfile(rp):
                print(f"[CLEAN] skip broken link {f} -> {rp}", flush=True)
                continue
            if rp in seen:
                continue
            seen.add(rp)
            out.append((d, rp))
    return out


def _key(r):
    return (os.path.basename(r["src"]), int(r["ego"]), int(r["start_frame"]),
            json.dumps(r.get("inserted_land"), sort_keys=True) if r.get("inserted_land") else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", required=True, help="comma-separated synthetic pool dirs (refs_*.jsonl)")
    ap.add_argument("--log", required=True, help="dir for removed_ids.jsonl + summary.json")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="measure only, rewrite nothing")
    ap.add_argument("--history-margin-beam", type=float, default=0.5,
                    help="hull margin as a fraction of the ship's beam (0.5 = half beam, the generator default; "
                         "0 = centre line, the 2026-12-20 first clean)")
    args = ap.parse_args()
    global MARGIN_BEAM
    MARGIN_BEAM = float(args.history_margin_beam)
    print(f"[CLEAN] history margin {MARGIN_BEAM} x beam", flush=True)
    dirs = [d for d in args.dirs.split(",") if d.strip()]
    os.makedirs(args.log, exist_ok=True)

    # 1. distinct (src, ego, start, inserted land) windows over all files of all dirs
    by_src, src_path = collections.defaultdict(dict), {}
    ref_files = _real_files(dirs, "refs_*.jsonl")
    meta_files = _real_files(dirs, "meta_*.jsonl")
    files = [f for _, f in ref_files]
    for f in files:
        if True:
            with open(f) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    k = _key(r)
                    src_path.setdefault(k[0], r["src"])
                    by_src[k[0]][k] = (k, r["ego"], int(r["start_frame"]), r.get("inserted_land"))
    jobs = sorted((src_path[b], list(v.values())) for b, v in by_src.items())
    n_win = sum(len(v) for _, v in jobs)
    print(f"[CLEAN] {len(files)} refs files in {len(dirs)} dirs: {n_win} distinct windows, {len(jobs)} scenarios",
          flush=True)

    # 2. the generator's history check
    verdict, errors = {}, 0
    with Pool(args.procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(_check, jobs, chunksize=4)):
            for k, bad, err in rows:
                verdict[k] = bad
                errors += err is not None
            if i % 5000 == 0:
                print(f"[CLEAN] checked {i}/{len(jobs)} scenarios", flush=True)
    n_bad = sum(v is True for v in verdict.values())
    print(f"[CLEAN] history crosses land: {n_bad}/{n_win} windows ({n_bad / max(n_win, 1):.2%}); "
          f"check errors {errors} (kept)", flush=True)

    # 3. rewrite refs, then meta, in place (tmp + rename of the REAL file, so symlinks stay links)
    def rewrite(path, lines):
        if not args.dry_run:
            tmp = path + ".tmp_clean"
            with open(tmp, "w") as fh:
                fh.writelines(lines)
            os.replace(tmp, path)

    summ = {"dirs": {}, "windows": n_win, "crossing": n_bad, "errors": errors, "dry_run": args.dry_run}
    per = {d: {"kept": 0, "removed": 0, "meta_removed": 0} for d in dirs}
    bad_ids = set()
    with open(os.path.join(args.log, "removed_ids.jsonl"), "w") as logf:
        for d, f in ref_files:
            out_lines, n_rm = [], 0
            with open(f) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        out_lines.append(line)                # keep anything unparsable untouched
                        continue
                    if verdict.get(_key(r)) is True:
                        n_rm += 1
                        bad_ids.add(r["id"])
                        logf.write(json.dumps({"dir": d, "file": f, "id": r["id"]}) + "\n")
                    else:
                        out_lines.append(line)
            per[d]["removed"] += n_rm
            per[d]["kept"] += len(out_lines)
            if n_rm:
                rewrite(f, out_lines)
    for d, f in meta_files:
        out_lines, n_rm = [], 0
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    out_lines.append(line)
                    continue
                if r.get("file") in bad_ids:
                    n_rm += 1
                else:
                    out_lines.append(line)
        per[d]["meta_removed"] += n_rm
        if n_rm:
            rewrite(f, out_lines)
    for d in dirs:
        summ["dirs"][d] = per[d]
        print(f"[CLEAN] {d}: removed {per[d]['removed']}, kept {per[d]['kept']} (meta records removed "
              f"{per[d]['meta_removed']}){' [dry run]' if args.dry_run else ''}  (linked files counted under the "
              f"first dir that lists them)", flush=True)
    with open(os.path.join(args.log, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)


if __name__ == "__main__":
    main()
