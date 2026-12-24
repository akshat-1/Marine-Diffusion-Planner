#!/usr/bin/env python3
"""Summarise avoid_fixed live logs (stdlib only):

    python -m avoid_fixed.log_summary runs/<run>/logs/live_<job>.log [more logs ...] [--bucket 500]

* train_goal logs: mean step_loss / obstacle loss per bucket of steps, per epoch, plus epoch losses.
* train_rl logs:   mean MeanR / Safe / Active per bucket, plus the per-epoch 🏁 goal tags
  (open and exact-clean detour: crossing, reached, safe&reached).
"""
import argparse
import re
from collections import defaultdict

GOAL = re.compile(r"Epoch (\d+)/\d+ \| Step (\d+)/\d+ \| step_loss=([\d.eE+-]+) \| avg_loss=([\d.eE+-]+) \| obstacle=([\d.eE+-]+)")
GOAL_EP = re.compile(r"Goal Epoch (\d+)/\d+ \| loss=([\d.eE+-]+) \| obstacle_loss=([\d.eE+-]+)")
RL = re.compile(r"RL Epoch (\d+)\]\[Step (\d+)/\d+\] Loss: ([\d.eE+-]+) \| MeanR: ([-\d.eE+]+) \| MaxR: [-\d.eE+]+ \| "
                r"Safe: ([\d.]+) \| Active: ([\d.]+)")
RL_EP = re.compile(r"🌟 Epoch (\d+)/\d+")
TAG = re.compile(r"(\w+): n=(\d+) err_m=([\d.]+) crossing=([\d.]+) reached=([\d.]+) safe&reached=([\d.]+)")


def summarise(path, bucket):
    goal, rl = defaultdict(list), defaultdict(list)
    goal_ep, rl_ep, epoch = [], [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = GOAL.search(line)
        if m:
            e, s = int(m[1]), int(m[2])
            goal[(e, (s - 1) // bucket)].append((float(m[3]), float(m[5])))
            continue
        m = GOAL_EP.search(line)
        if m:
            goal_ep.append((int(m[1]), float(m[2]), float(m[3])))
            continue
        m = RL.search(line)
        if m:
            e, s = int(m[1]), int(m[2])
            rl[(e, (s - 1) // bucket)].append((float(m[4]), float(m[5]), float(m[6])))
            continue
        m = RL_EP.search(line)
        if m:
            epoch = int(m[1])
            continue
        if "🏁 goal" in line and epoch is not None:
            tags = {t[0]: t for t in TAG.findall(line)}
            rl_ep.append((epoch, tags))
    print(f"##### {path}")
    if goal:
        print("train_goal: mean step_loss / obstacle per bucket")
        for (e, b), v in sorted(goal.items()):
            print(f"  epoch {e:3d} steps {b * bucket + 1:5d}-{(b + 1) * bucket:5d}: step_loss={sum(x for x, _ in v) / len(v):.3f}"
                  f" obstacle={sum(y for _, y in v) / len(v):.4f} (n={len(v)})")
        for e, l, o in goal_ep:
            print(f"  EPOCH {e}: loss={l:.4f} obstacle={o:.4f}")
    if rl:
        print("train_rl: mean MeanR / Safe / Active per bucket")
        for (e, b), v in sorted(rl.items()):
            n = len(v)
            print(f"  epoch {e:3d} steps {b * bucket + 1:4d}-{(b + 1) * bucket:4d}: MeanR={sum(x[0] for x in v) / n:6.2f} "
                  f"Safe={sum(x[1] for x in v) / n:.3f} Active={sum(x[2] for x in v) / n:.3f} (n={n})")
        for e, tags in rl_ep:
            parts = []
            for k in ("open", "detour", "cleanx", "cleanx_le450", "cleanx_gt450"):
                if k in tags:
                    _, n, err, cr, rc, sr = tags[k]
                    parts.append(f"{k}: cross={cr} reach={rc} s&r={sr}")
            print(f"  EPOCH {e}: " + " | ".join(parts))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+")
    p.add_argument("--bucket", type=int, default=500)
    a = p.parse_args(argv)
    for path in a.logs:
        summarise(path, a.bucket)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
