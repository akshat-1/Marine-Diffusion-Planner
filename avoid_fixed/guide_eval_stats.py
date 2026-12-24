"""Confidence intervals and paired tests from train_midtrain_v2 --guide-eval-dump files (2026-12-23, review a6 / a7).

Each dump holds, for one evaluation job, the scene keys, goal_in_buffer / tier_active per scene and [G, N] arrays per
'model|cfg' and 'base|cfg' (safe, reached, margins, goal error).  This tool:

* reports per (job, net, cfg): safe_reach (= safe & reached), violation, reached, strict safe_reach and goal error,
  overall and by goal_clear / goal_in_buffer, with 95 % scene-level bootstrap intervals for safe_reach;
* compares nets on the SAME scenes (paired): model vs base inside each job, and every model against every other
  model across jobs (scenes matched by key).  With G = 1 it gives the exact two-sided McNemar test on the discordant
  scenes; for any G a paired bootstrap interval of the difference in safe_reach;
* checks that the 'base' rows of different jobs on the same scene set are bit-identical (determinism of the eval).

    python -m avoid_fixed.guide_eval_stats --dumps "midv5c=runs/testdump_midv5c_cur_kl3/guide_eval_rows.npz;..." \\
        --out stats.json [--boot 10000 --seed 0]
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b = scenes only A solved, c = scenes only B solved.

    Exact integer arithmetic (a float 2.0 ** n overflows past n = 1023 discordant scenes); the final int / int
    division is correctly rounded and can only underflow to 0.0 for p < 1e-308."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    term = tail = 1                                        # C(n, 0)
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i                     # C(n, i), exact
        tail += term
    return min(1.0, 2 * tail / (1 << n))


BOOT_BLOCK_ELEMENTS = 4_000_000      # resample indices per block (32 MB of int64)


def boot_ci(x: np.ndarray, reps: int, rng: np.random.Generator, alpha: float = 0.05):
    """Percentile bootstrap interval of the mean of per-scene values x [N].

    The [reps, N] index matrix is drawn in row blocks: numpy's generator yields the same draws as one big call
    (test_guide_eval_stats checks this), so the interval is unchanged while memory stays near 2 x 32 MB instead of
    ~1.4 GB at N ~ 9k and reps = 10000."""
    n = x.size
    if n == 0:
        return [None, None]
    rows = max(1, BOOT_BLOCK_ELEMENTS // n)
    blocks = []
    for start in range(0, reps, rows):
        idx = rng.integers(0, n, size=(min(rows, reps - start), n))
        blocks.append(x[idx].mean(axis=1))
    m = np.concatenate(blocks) if blocks else np.empty(0)
    return [float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))]


def load(name: str, path: str):
    z = np.load(path)
    keys = z["scene_key"].astype(str)
    gib = z["goal_in_buffer"].astype(bool)
    nets = {}
    for f in z.files:
        if f.count("__") == 2:
            net, cfg, metric = f.split("__")
            nets.setdefault((net, cfg), {})[metric] = z[f]
    return {"name": name, "path": path, "keys": keys, "gib": gib, "nets": nets}


def per_scene_sr(d: dict) -> np.ndarray:
    """[G, N] safe & reached."""
    return d["safe"].astype(bool) & d["reached"].astype(bool)


def summarise(J: dict, reps: int, rng: np.random.Generator) -> dict:
    out = {}
    for (net, cfg), d in sorted(J["nets"].items()):
        sr = per_scene_sr(d)
        G = sr.shape[0]
        sc = sr.mean(axis=0)                                   # per-scene success rate over the G samples
        row = {"G": int(G), "n_scenes": int(sc.size), "safe_reach": float(sc.mean()),
               "safe_reach_ci95": boot_ci(sc, reps, rng),
               "violation": float((~d["safe"].astype(bool)).mean()), "reached": float(d["reached"].astype(bool).mean()),
               "safe_reach_strict": float((d["safe_strict"].astype(bool) & d["reached"].astype(bool)).mean()),
               "goal_err_m": float(d["goal_err_m"].mean())}
        for sname, m in (("goal_clear", ~J["gib"]), ("goal_in_buffer", J["gib"])):
            row[sname] = {"n": int(m.sum()), "safe_reach": float(sc[m].mean()) if m.any() else None,
                          "safe_reach_ci95": boot_ci(sc[m], reps, rng) if m.any() else [None, None]}
        out[f"{net}|{cfg}"] = row
    return out


def paired(a_sr: np.ndarray, b_sr: np.ndarray, gib: np.ndarray, reps: int, rng: np.random.Generator) -> dict:
    """a_sr, b_sr: [G, N] on the same scenes.  Difference a - b."""
    sa, sb = a_sr.mean(axis=0), b_sr.mean(axis=0)
    res = {"n_scenes": int(sa.size), "a": float(sa.mean()), "b": float(sb.mean()), "diff": float((sa - sb).mean()),
           "diff_ci95": boot_ci(sa - sb, reps, rng)}
    if a_sr.shape[0] == 1 and b_sr.shape[0] == 1:
        x, y = a_sr[0], b_sr[0]
        b_, c_ = int((x & ~y).sum()), int((~x & y).sum())
        res.update(only_a=b_, only_b=c_, mcnemar_p=mcnemar_exact(b_, c_))
    for sname, m in (("goal_clear", ~gib), ("goal_in_buffer", gib)):
        if m.any():
            res[sname] = {"n": int(m.sum()), "diff": float((sa[m] - sb[m]).mean()),
                          "diff_ci95": boot_ci(sa[m] - sb[m], reps, rng)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", required=True, help="name=path;name=path (guide_eval_rows.npz files)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    jobs = [load(*it.split("=", 1)) for it in args.dumps.split(";") if it.strip()]
    report = {"jobs": {}, "within_job": {}, "across_jobs": {}, "base_identical": {}}
    for J in jobs:
        report["jobs"][J["name"]] = {"path": J["path"], **summarise(J, args.boot, rng)}
        for cfg in sorted({c for (n, c) in J["nets"] if n == "model"}):
            if ("base", cfg) in J["nets"]:
                report["within_job"][f"{J['name']}: model vs base | {cfg}"] = paired(
                    per_scene_sr(J["nets"][("model", cfg)]), per_scene_sr(J["nets"][("base", cfg)]), J["gib"],
                    args.boot, rng)
    for A, B in itertools.combinations(jobs, 2):
        common, ia, ib = np.intersect1d(A["keys"], B["keys"], return_indices=True)
        if common.size == 0:
            continue
        if not np.array_equal(A["gib"][ia], B["gib"][ib]):
            raise RuntimeError(f"{A['name']} / {B['name']}: goal_in_buffer differs on common scenes")
        for cfg in sorted({c for (n, c) in A["nets"] if n == "model"} & {c for (n, c) in B["nets"] if n == "model"}):
            report["across_jobs"][f"{A['name']} vs {B['name']} | {cfg}"] = paired(
                per_scene_sr(A["nets"][("model", cfg)])[:, ia], per_scene_sr(B["nets"][("model", cfg)])[:, ib],
                A["gib"][ia], args.boot, rng)
            if ("base", cfg) in A["nets"] and ("base", cfg) in B["nets"]:
                same = all(np.array_equal(A["nets"][("base", cfg)][k][:, ia], B["nets"][("base", cfg)][k][:, ib])
                           for k in ("safe", "reached", "goal_err_m"))
                report["base_identical"][f"{A['name']} vs {B['name']} | {cfg}"] = {"n_common": int(common.size),
                                                                                  "identical": bool(same)}
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    for name, J in report["jobs"].items():
        for k, r in J.items():
            if k == "path":
                continue
            lo, hi = r["safe_reach_ci95"]
            print(f"[STATS] {name:12s} {k:20s} n={r['n_scenes']:5d} G={r['G']}  SR {100 * r['safe_reach']:6.2f} % "
                  f"[{100 * lo:6.2f}, {100 * hi:6.2f}]  viol {100 * r['violation']:6.2f} %  reached {100 * r['reached']:6.2f} %")
    for sec in ("within_job", "across_jobs"):
        for k, r in report[sec].items():
            lo, hi = r["diff_ci95"]
            extra = (f"  only_a {r['only_a']} only_b {r['only_b']} McNemar p {r['mcnemar_p']:.2e}" if "mcnemar_p" in r else "")
            print(f"[STATS] {k:48s} diff {100 * r['diff']:+6.2f} pts [{100 * lo:+6.2f}, {100 * hi:+6.2f}]{extra}")
    for k, r in report["base_identical"].items():
        print(f"[STATS] base rows {k}: {'identical' if r['identical'] else 'DIFFER'} on {r['n_common']} common scenes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
