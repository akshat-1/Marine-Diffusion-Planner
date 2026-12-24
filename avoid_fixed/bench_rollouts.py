"""Closed-loop rollout benchmark summary (2026-12-21, plan Part B/C verification).

Each ``--runs`` entry is NAME=DIR, a synth_rollout --out-dir produced with one checkpoint on the SAME held-out seed
files (job_rollout_bench: md5 % 32 remainders never used for training rollouts).  Only attempts where the model was
actually run count (records with "steps"); A*-side failures (no_route, route_too_long) do not depend on the model.

Per run: success rate, failure reasons, rejected steps per generated step, replans per km of route, and success by
the turn the route demands at the start (start_turn_deg buckets <30, 30-60, >60 deg).  With --paired, the success
rates are also compared on the (src, ego, start, goal) attempts that every run made.

    python -m avoid_fixed.bench_rollouts --runs base=B/ midv3_wp=W/ [--out bench.json]
"""
import argparse
import collections
import glob
import json
import os

BUCKETS = ((0, 30), (30, 60), (60, 181))


def load(d):
    rows = []
    for pat, ok in (("rollouts_*.jsonl", True), ("failed_*.jsonl", False)):
        for f in sorted(glob.glob(os.path.join(d, "**", pat), recursive=True)):
            for line in open(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                if "steps" not in r:          # A* never produced a route: model not involved
                    continue
                r["ok"] = ok
                rows.append(r)
    return rows


def key(r):
    return (r["src"], r["ego"], r["start"], tuple(r["goal"]))


def summarize(rows):
    n = len(rows)
    out = {"attempts": n, "success": sum(r["ok"] for r in rows) / max(n, 1)}
    out["fail_reasons"] = dict(collections.Counter(r.get("fail") for r in rows if not r["ok"]).most_common())
    steps = sum(r.get("steps", 0) for r in rows)
    gens = sum(r.get("gens", 0) for r in rows)
    out["rejected_per_gen"] = sum(r.get("rejected_steps", 0) for r in rows) / max(gens, 1)
    out["replans_per_km"] = sum(r.get("replans", 0) for r in rows) / max(sum(r.get("route_len_m", 0) for r in rows) / 1e3, 1e-9)
    out["steps"] = steps
    for lo, hi in BUCKETS:
        b = [r for r in rows if r.get("start_turn_deg") is not None and lo <= r["start_turn_deg"] < hi]
        out[f"success_turn_{lo}_{min(hi, 180)}"] = [sum(r["ok"] for r in b) / max(len(b), 1), len(b)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=DIR")
    ap.add_argument("--paired", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    runs = dict(x.split("=", 1) for x in args.runs)
    data = {k: load(v) for k, v in runs.items()}
    res = {k: summarize(v) for k, v in data.items()}
    if args.paired and len(data) > 1:
        common = set.intersection(*[{key(r) for r in v} for v in data.values()])
        for k, v in data.items():
            res[k]["paired"] = summarize([r for r in v if key(r) in common])
    txt = json.dumps(res, indent=1)
    print(txt)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(txt + "\n")


if __name__ == "__main__":
    main()
