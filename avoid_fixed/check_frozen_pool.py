"""B1 release check (2026-12-23): open the frozen pool exactly as train_midtrain_v2 does (--frozen-dir), compare
every dropped duplicate copy with the kept copy of its window (FrozenWindowPool.verify_duplicates), and print the
training size the trainer will derive from it (windows, rows, training rows, epochs), so both clusters can be
compared before a midv4 release.

    python -m avoid_fixed.check_frozen_pool --frozen-dir A:B [--expect-windows N --expect-rows M] [--out r.json]

Defaults follow configs/midtrain_v3.sh (levels v3, island cap 0.4, L2 bow-clear 0.4, epoch size 60000, syn frac
0.5, 3 synthetic passes, 5 % syn-val).  Exit codes: 0 ok, 44 the pool refused or a duplicate copy differs,
45 an --expect-* value is not met.  Copies that differ only by the freezing machine's floating-point rounding
(frozen_pool.copy_difference, |diff| <= 1e-6 + 1e-6 |x| in float32/64 arrays) are accepted and reported as
'copy_fpnoise' / dup_fp_noise.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frozen-dir", required=True, help="store root(s), ':'-separated as for the trainer")
    ap.add_argument("--levels", default="v3")
    ap.add_argument("--island-cap", type=float, default=0.4)
    ap.add_argument("--l2-bow-clear-min", type=float, default=0.4)
    ap.add_argument("--syn-val-frac", type=float, default=0.05)
    ap.add_argument("--epoch-size", type=int, default=60000)
    ap.add_argument("--syn-frac", type=float, default=0.5)
    ap.add_argument("--syn-passes", type=float, default=3.0)
    ap.add_argument("--no-verify", action="store_true", help="skip the sha256 of every store file")
    ap.add_argument("--skip-dups", action="store_true", help="skip decoding the duplicate copies")
    ap.add_argument("--expect-windows", type=int, default=0)
    ap.add_argument("--expect-rows", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    from .frozen_pool import FrozenIntegrityError, FrozenWindowPool
    from .train_midtrain_v2 import syn_val_split           # the trainer's own split rule

    t0 = time.time()
    try:
        pool = FrozenWindowPool(args.frozen_dir, island_cap=args.island_cap, verify=not args.no_verify,
                                levels=args.levels, l2_bow_clear_min=args.l2_bow_clear_min)
    except FrozenIntegrityError as e:
        print(f"[check] POOL REFUSED: {e}", flush=True)
        return 44
    t_open = time.time() - t0
    rows = pool.index_map
    win = [e for e in rows if not e["wp"]]
    val = [syn_val_split(e["file_path"], args.syn_val_frac) for e in rows]
    n_train = sum(1 for v in val if not v)
    epochs = max(1, int(math.ceil(args.syn_passes * n_train / max(1.0, args.epoch_size * args.syn_frac))))
    w = pool.weights("auto")
    lv = collections.Counter(int(e["level"]) for e in win)
    draw = collections.Counter()
    for e, x, v in zip(rows, w, val):
        if not v:
            draw[f"L{int(e['level'])}"] += float(x)
    tot = sum(draw.values()) or 1.0
    l2 = [e for e in win if int(e["level"]) == 2]
    rep = {
        "frozen_dir": args.frozen_dir, "stores": [st.root for st in pool.stores], "manifest": pool.manifest_sha256,
        "records": sum(len(st) for st in pool.stores), "windows": pool.n_windows, "rows": len(rows),
        "waypoint_rows": sum(1 for e in rows if e["wp"]), "train_rows": n_train, "val_rows": len(rows) - n_train,
        "epochs": epochs, "dup_dropped": pool.dup_dropped, "dup_stats": pool.dup_stats,
        "levels_windows": {f"L{k}": v for k, v in sorted(lv.items())},
        "l2_bow_clear": sum(1 for e in l2 if e.get("bow_clear")),
        "island_row_share": round(sum(1 for e in rows if e.get("kind") == "island_rollout") / max(1, len(rows)), 4),
        "draw_share_by_level": {k: round(v / tot, 4) for k, v in sorted(draw.items())},
        "kept_per_store": dict(collections.Counter(pool.stores[e["st"]].root for e in win)),
        "open_s": round(t_open, 1)}
    print(f"[check] {len(pool.stores)} store(s) opened in {t_open:.0f}s: {rep['windows']} windows / {rep['rows']} rows "
          f"(train {n_train}) -> {epochs} epochs; dup_dropped {pool.dup_dropped} {pool.dup_stats}; "
          f"levels {rep['levels_windows']}; manifest {pool.manifest_sha256}", flush=True)
    code = 0
    if not args.skip_dups and pool.dup_dropped:
        t1 = time.time()
        try:
            counts, diff = pool.verify_duplicates(log_every=10000, log=lambda s: print(s, flush=True))
            rep["dup_verify"], rep["superseded_differing_arrays"] = counts, diff
            rep["dup_fp_noise"] = pool.fp_noise
            print(f"[check] duplicates verified in {time.time() - t1:.0f}s: {counts}; superseded pairs differ in "
                  f"{diff or 'nothing'}", flush=True)
            if pool.fp_noise["pairs"]:
                print(f"[check] {pool.fp_noise['pairs']} pair(s) differ only by floating-point rounding (accepted): "
                      f"arrays {pool.fp_noise['keys']}, max |diff| {pool.fp_noise['max_abs']:.3g}, e.g. "
                      f"{pool.fp_noise['examples'][:2]}", flush=True)
        except FrozenIntegrityError as e:
            rep["dup_verify_error"] = str(e)
            rep["dup_fp_noise"] = getattr(pool, "fp_noise", None)
            print(f"[check] DUPLICATE MISMATCH: {e}", flush=True)
            code = 44
    for k, want in (("windows", args.expect_windows), ("rows", args.expect_rows)):
        if want and rep[k] != want:
            print(f"[check] EXPECTATION FAILED: {k} {rep[k]} != {want}", flush=True)
            code = code or 45
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rep, fh, indent=1)
    print(f"[check] {'OK' if code == 0 else f'FAILED ({code})'}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
