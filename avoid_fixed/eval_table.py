#!/usr/bin/env python3
"""Side-by-side table of train_rl --eval-only results (stdlib only).

    python eval_table.py runs/eval_A runs/eval_B ...        # run dirs (newest live_*.log inside logs/)
    python eval_table.py path/to/live_X.log ...              # or the logs themselves

Reads the 📏 EVAL / EVAL-BLOCKED / EVAL-GOAL lines and prints a markdown table, one row per run, plus a
delta table against the first row.  All runs must have been evaluated on the same subset (same
--eval-categories, --eval-max-scenes, seed) for the rows to be paired; the table says so if they differ.

Columns (per scene type from EVAL-GOAL; "open" = open water, "detour" = goal behind land incl. scenes whose
real track clips the land buffer, "cleanx" = detours whose expert path is exactly clear):
  err_m       mean endpoint distance to the goal (m)           -> natural behaviour / tracking
  reached     endpoint within 50 m of the goal                 -> goal reaching
  cross       sampled plan enters hull-buffered land           -> safety
  s&r         safe AND reached                                 -> the number RL should raise
"""
import glob
import os
import re
import sys

NUM = r"([-\d.eE+]+)"
EVAL = re.compile(r"📏 EVAL \((\d+) batches.*?subset=(\[.*?\]|\S+), map_mode=(\w+), checkpoint=(\S+), ema=(\w+)\) \| "
                  r"policy_reward=" + NUM + r" \| policy_reward_feasible=" + NUM +
                  r" \| policy_crossing_all=" + NUM + r" \| policy_crossing_feasible=" + NUM)
GOAL_TAG = re.compile(r"(\w+): n=(\d+) err_m=" + NUM + r" crossing=" + NUM + r" reached=" + NUM +
                      r" safe&reached=" + NUM)
TAGS = ("open", "detour", "cleanx", "clean")
FIELDS = (("err_m", "{:.1f}"), ("reached", "{:.3f}"), ("cross", "{:.3f}"), ("s&r", "{:.3f}"))
# for the delta table: +1 = higher is better, -1 = lower is better
SIGN = {"err_m": -1, "reached": 1, "cross": -1, "s&r": 1, "reward": 1}


def newest_log(path):
    if os.path.isfile(path):
        return path
    logs = sorted(glob.glob(os.path.join(path, "logs", "live_*.log")), key=os.path.getmtime)
    return logs[-1] if logs else None


def parse(log):
    row = {}
    with open(log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = EVAL.search(line)
            if m:
                row = {"batches": int(m[1]), "subset": m[2], "map_mode": m[3], "ckpt": m[4], "ema": m[5] == "True",
                       "reward": float(m[6]), "cross_all": float(m[8])}
                continue
            if "📏 EVAL-GOAL" in line and row:
                for g in GOAL_TAG.finditer(line):
                    tag = g[1]
                    row[tag] = {"n": int(g[2]), "err_m": float(g[3]), "cross": float(g[4]),
                                "reached": float(g[5]), "s&r": float(g[6])}
    return row or None


def fmt(v, f):
    return "—" if v is None else f.format(v)


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    rows = []
    for p in argv:
        log = newest_log(p)
        r = parse(log) if log else None
        name = os.path.basename(os.path.normpath(p if os.path.isdir(p) else os.path.dirname(os.path.dirname(p))))
        name = name[5:] if name.startswith("eval_") else name
        if r is None:
            print(f"<!-- {name}: no finished eval in {log or p} -->")
            continue
        rows.append((name, r))
    if not rows:
        print("no finished evals")
        return 1
    tags = [t for t in TAGS if any(t in r for _, r in rows)]

    head = ["run", "ema", "reward"] + [f"{t} {f}" for t in tags for f, _ in FIELDS]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for name, r in rows:
        cells = [name, "yes" if r["ema"] else "no", f"{r['reward']:.3f}"]
        for t in tags:
            for f, ff in FIELDS:
                cells.append(fmt(r.get(t, {}).get(f), ff))
        print("| " + " | ".join(cells) + " |")
    ns = {t: sorted({r[t]["n"] for _, r in rows if t in r}) for t in tags}
    print()
    print("scenes per type: " + ", ".join(f"{t}={'/'.join(map(str, v))}" for t, v in ns.items())
          + ("" if all(len(v) == 1 for v in ns.values()) else "  ⚠ counts differ: rows are NOT paired"))
    subsets = {(r["subset"], r["map_mode"]) for _, r in rows}
    if len(subsets) > 1:
        print(f"⚠ different eval subsets / map modes: {sorted(subsets)}")

    if len(rows) > 1:
        ref_name, ref = rows[0]
        print()
        print(f"Δ vs {ref_name} (✓ = better, ✗ = worse; |Δ| < 0.005 / 1 m shown as =)")
        print()
        head = ["run", "reward"] + [f"{t} {f}" for t in tags for f, _ in FIELDS]
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for name, r in rows[1:]:
            cells = [name, _delta(r["reward"], ref["reward"], "reward", "{:+.3f}", 0.005)]
            for t in tags:
                for f, ff in FIELDS:
                    a, b = r.get(t, {}).get(f), ref.get(t, {}).get(f)
                    tol = 1.0 if f == "err_m" else 0.005
                    cells.append("—" if a is None or b is None else
                                 _delta(a, b, f, "{:+.1f}" if f == "err_m" else "{:+.3f}", tol))
            print("| " + " | ".join(cells) + " |")
    return 0


def _delta(a, b, field, f, tol):
    d = a - b
    if abs(d) < tol:
        return "="
    return f.format(d) + (" ✓" if d * SIGN[field] > 0 else " ✗")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
