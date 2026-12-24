#!/usr/bin/env python3
"""How much did RL post-training change the model?

Usage:
    python compare_checkpoints.py BASE_CHECKPOINT.pt RL_CHECKPOINT.pt

Prints the relative weight change (||W_rl - W_base|| / ||W_base||) per module,
for the raw weights and, if both checkpoints have it, the EMA weights.
The frozen scene encoder must show exactly 0 change; if it does not, something
other than the RL decoder update touched it.

NOTE: weight change measures how far the model MOVED, not whether it got
better. Adam moves weights by ~lr per step even when gradients are mostly noise,
so use `train_rl.py --eval-only` on both checkpoints to measure quality.
"""
import sys
import torch


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                      # older torch without weights_only
        return torch.load(path, map_location="cpu")


def compare(sd_a, sd_b, title):
    groups = {}
    tot_d = tot_n = 0.0
    n_same = n_tensors = 0
    max_abs = 0.0
    for key, a in sd_a.items():
        b = sd_b.get(key)
        if b is None or not torch.is_tensor(a) or not a.is_floating_point():
            continue
        a, b = a.float(), b.float()
        diff = (b - a)
        d = diff.pow(2).sum().item()
        n = a.pow(2).sum().item()
        parts = key.split(".")
        name = ".".join(parts[:2]) if len(parts) > 2 else parts[0]
        g = groups.setdefault(name, [0.0, 0.0, 0])
        g[0] += d
        g[1] += n
        g[2] += a.numel()
        tot_d += d
        tot_n += n
        n_tensors += 1
        n_same += int(d == 0.0)
        max_abs = max(max_abs, diff.abs().max().item())
    print(f"\n=== {title} ===")
    print(f"{'module':<40}{'params':>14}{'rel. change':>16}")
    for name, (d, n, count) in sorted(groups.items(), key=lambda kv: -kv[1][0] / max(kv[1][1], 1e-30)):
        rel = (d ** 0.5) / max(n ** 0.5, 1e-30)
        print(f"{name:<40}{count:>14,}{rel:>16.3e}")
    rel_all = (tot_d ** 0.5) / max(tot_n ** 0.5, 1e-30)
    print(f"{'ALL':<40}{'':>14}{rel_all:>16.3e}")
    print(f"identical tensors: {n_same}/{n_tensors} | largest single-weight change: {max_abs:.3e}")


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    base, rl = load(sys.argv[1]), load(sys.argv[2])
    print(f"base epoch: {base.get('epoch')} | RL epoch: {rl.get('epoch')}")
    compare(base["model"], rl["model"], "raw weights")
    eb, er = base.get("ema"), rl.get("ema")
    if isinstance(eb, dict) and isinstance(er, dict) and "shadow" in eb and "shadow" in er:
        compare(eb["shadow"], er["shadow"], "EMA weights (keys present in both)")


if __name__ == "__main__":
    main()
