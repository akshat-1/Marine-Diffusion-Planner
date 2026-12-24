"""Collect train_scaling.py runs, fit scaling laws, write a markdown report + figures.

    python -m avoid_fixed.scaling_report runs/scaling [--out runs/scaling/report] [--metric vel|total]
                                                       [--base-steps 803300] [--ema]

Points: every fully decayed branch ("cooldown" records): N = parameters, S = optimiser steps (batch 128),
L = held-out loss (default the diffusion term `vel`; `total` = the whole training objective).
Fits (least squares in log space of L - E, scipy):
  per size   L(S)   = E + A * S^-alpha                      (needs >= 4 points)
  joint      L(N,S) = E + A * N^-a + B * S^-b               (Chinchilla form; only full-data runs)
Data-fraction runs give L vs epochs (trunk checks): the epoch where held-out loss stops falling / turns up is
the over-fitting onset; the base run did 100 epochs.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

import numpy as np


def _last_by(recs, key):
    """A resumed run re-logs the records after its last resume point: keep the newest per key, in key order."""
    out = {}
    for r in recs:
        out[r[key]] = r
    return [out[k] for k in sorted(out)]


def load_runs(root: str):
    runs = []
    for path in sorted(glob.glob(os.path.join(root, "*", "metrics.jsonl"))):
        recs = [json.loads(l) for l in open(path) if l.strip()]
        cfg = next((r for r in recs if r["kind"] == "config"), None)
        if cfg is None:
            continue
        runs.append({"name": os.path.basename(os.path.dirname(path)), "cfg": cfg,
                     "cool": _last_by([r for r in recs if r["kind"] == "cooldown"], "branch_at"),
                     "val": _last_by([r for r in recs if r["kind"] == "val"], "step"),
                     "train": [r for r in recs if r["kind"] == "train"],
                     "ckpt": [r for r in recs if r["kind"] == "checkpoint"],
                     "done": any(r["kind"] == "done" for r in recs)})
    return runs


def _fit_power(S, L, E_max):
    """L = E + A S^-alpha; grid over E, linear fit of log(L-E) vs log S; returns (E, A, alpha, rmse)."""
    best = None
    for E in np.linspace(0.0, E_max * 0.999, 400):
        y = np.log(L - E)
        X = np.vstack([np.ones_like(S), -np.log(S)]).T
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = E + np.exp(coef[0]) * S ** (-coef[1])
        rmse = float(np.sqrt(np.mean((np.log(pred) - np.log(L)) ** 2)))
        if coef[1] > 0 and (best is None or rmse < best[3]):
            best = (float(E), float(np.exp(coef[0])), float(coef[1]), rmse)
    return best


def _fit_joint(N, S, L):
    from scipy.optimize import least_squares

    def resid(p):
        E, a_, A, b_, B = np.exp(p[0]), p[1], np.exp(p[2]), p[3], np.exp(p[4])
        return np.log(E + A * N ** (-a_) + B * S ** (-b_)) - np.log(L)

    best = None
    for E0 in (0.3, 0.6, 0.9):
        for a0 in (0.2, 0.5):
            for b0 in (0.2, 0.5):
                p0 = [math.log(E0 * L.min()), a0, math.log(L.max()) + a0 * math.log(N.min()), b0,
                      math.log(L.max()) + b0 * math.log(S.min())]
                r = least_squares(resid, p0, bounds=([-20, 0.01, -50, 0.01, -50], [5, 2.0, 80, 2.0, 80]))
                if best is None or r.cost < best.cost:
                    best = r
    E, a_, A, b_, B = np.exp(best.x[0]), best.x[1], np.exp(best.x[2]), best.x[3], np.exp(best.x[4])
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    return {"E": float(E), "alpha_N": float(a_), "A": float(A), "beta_S": float(b_), "B": float(B), "rmse_log": rmse}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--metric", default="vel", choices=("vel", "total", "goal", "wpt"))
    ap.add_argument("--ema", action="store_true", help="use EMA weights' held-out loss")
    ap.add_argument("--base-steps", type=int, default=803300, help="base_tiles: 100 epochs x 8033 steps")
    ap.add_argument("--base-params", type=float, default=86.87e6)
    ap.add_argument("--fit-runs", default=r".*",
                    help="regex on run names: only these enter the fits (e.g. the per-size tuned-LR runs)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "report")
    os.makedirs(out, exist_ok=True)
    key = "val_ema" if args.ema else "val"
    runs = load_runs(args.root)
    lines = [f"# Scaling report ({args.metric}, {'EMA' if args.ema else 'raw'} weights)", "",
             f"Held-out = 4096 windows of eval hold-out files (never trained on by these runs); loss at 8 fixed "
             f"diffusion times, fixed noise.  Steps at batch 128.  base_tiles = {args.base_steps} steps, "
             f"{args.base_params / 1e6:.1f}M params, 100 epochs over all files (it also trained on the held-out "
             f"files, so its row is not held out).", "",
             "| run | params | lr | data frac | train windows | steps | epochs | held-out | train-probe | gap |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    pts = []
    for r in runs:
        c = r["cfg"]
        frac = c["args"]["data_frac"]
        for p in r["cool"]:
            v, pr = p[key][args.metric], p["probe"][args.metric]
            lr = c["args"]["lr"]
            lines.append(f"| {r['name']} | {c['n_params'] / 1e6:.1f}M | {lr:g} | {frac:g} | {c['n_train_windows']} | "
                         f"{p['step']} | {p['epochs']:.1f} | {v:.5f} | {pr:.5f} | {v - pr:+.5f} |")
            pts.append((c["n_params"], p["step"], v, frac, r["name"], p["epochs"], lr))
        for p in r["ckpt"]:
            lines.append(f"| {p['name']} (checkpoint) | {p['n_params'] / 1e6:.1f}M | - | - | - | - | - | "
                         f"{p[key][args.metric]:.5f} | {p['probe'][args.metric]:.5f} | "
                         f"{p[key][args.metric] - p['probe'][args.metric]:+.5f} |")
    lines.append("")

    # learning-rate sweep: same size, same branch step, different peak LR (full data)
    lr_cells = {}
    for n, st, v, frac, name, ep, lr in pts:
        if frac == 1.0:
            lr_cells.setdefault((n, st), {})[lr] = min(v, lr_cells.get((n, st), {}).get(lr, v))
    multi = {k: d for k, d in lr_cells.items() if len(d) > 1}
    if multi:
        lrs = sorted({lr for d in multi.values() for lr in d})
        lines += ["## Learning-rate sweep (held-out, fully decayed; best per row in bold)", "",
                  "| params | steps | " + " | ".join(f"lr {x:g}" for x in lrs) + " |",
                  "|---|---|" + "---|" * len(lrs)]
        for (n, st), d in sorted(multi.items()):
            b = min(d.values())
            cells = [("**%.5f**" % d[x] if d[x] == b else "%.5f" % d[x]) if x in d else "" for x in lrs]
            lines.append(f"| {n / 1e6:.1f}M | {st} | " + " | ".join(cells) + " |")
        lines.append("")

    fit_re = re.compile(args.fit_runs)
    full = [p for p in pts if p[3] == 1.0 and fit_re.fullmatch(p[4])]
    env = {}                                    # envelope over LR: best fully-decayed loss per (size, steps)
    for p in full:
        if (p[0], p[1]) not in env or p[2] < env[(p[0], p[1])][2]:
            env[(p[0], p[1])] = p
    full = sorted(env.values(), key=lambda p: (p[0], p[1]))
    lines += [f"Fits use runs matching `{args.fit_runs}`: {sorted({p[4] for p in full})}", ""]
    sizes = sorted({p[0] for p in full})
    lines += ["## Per-size fits  L(S) = E + A S^-alpha  (full data)", "",
              "| params | points | E (asymptote) | alpha | L at last point | predicted L at base steps | "
              "remaining gap to E at last point |", "|---|---|---|---|---|---|---|"]
    fits = {}
    for n in sizes:
        P = sorted((s, l) for nn, s, l, *_ in full if nn == n)
        S, L = np.array([p[0] for p in P], float), np.array([p[1] for p in P], float)
        if len(P) < 4:
            lines.append(f"| {n / 1e6:.1f}M | {len(P)} | (need 4) | | {L[-1]:.5f} | | |")
            continue
        f = _fit_power(S, L, L.min())
        fits[n] = f
        E, A, al, rm = f
        lines.append(f"| {n / 1e6:.1f}M | {len(P)} | {E:.5f} | {al:.3f} | {L[-1]:.5f} | "
                     f"{E + A * args.base_steps ** -al:.5f} | {100 * (L[-1] - E) / L[-1]:.1f}% |")
    lines.append("")
    if len(sizes) >= 3 and len(full) >= 8:
        N = np.array([p[0] for p in full], float)
        S = np.array([p[1] for p in full], float)
        L = np.array([p[2] for p in full], float)
        j = _fit_joint(N, S, L)
        lines += ["## Joint fit  L(N,S) = E + A N^-a + B S^-b  (full data)", "",
                  f"E={j['E']:.5f}  a={j['alpha_N']:.3f}  b={j['beta_S']:.3f}  rmse(log)={j['rmse_log']:.4f}", ""]
        Lb = j["E"] + j["A"] * args.base_params ** -j["alpha_N"] + j["B"] * args.base_steps ** -j["beta_S"]
        lines.append(f"Predicted held-out loss of a {args.base_params / 1e6:.0f}M model after {args.base_steps} "
                     f"steps (if data were not repeated): {Lb:.5f}; of which model-size term "
                     f"{j['A'] * args.base_params ** -j['alpha_N']:.5f}, steps term "
                     f"{j['B'] * args.base_steps ** -j['beta_S']:.5f}.")
        for mult in (2, 4, 10):
            lines.append(f"  - x{mult} params: {j['E'] + j['A'] * (mult * args.base_params) ** -j['alpha_N'] + j['B'] * args.base_steps ** -j['beta_S']:.5f}"
                         f" | x{mult} steps: {j['E'] + j['A'] * args.base_params ** -j['alpha_N'] + j['B'] * (mult * args.base_steps) ** -j['beta_S']:.5f}")
        # compute-optimal split for C = N*S (6NS FLOPs up to a constant)
        lines += ["", "Compute-optimal size for a budget C = N*S (from the joint fit):", ""]
        for Cmul in (0.1, 1.0, 10.0):
            C = Cmul * args.base_params * args.base_steps
            grid = np.logspace(6, 9.5, 400)
            Ls = j["E"] + j["A"] * grid ** -j["alpha_N"] + j["B"] * (C / grid) ** -j["beta_S"]
            k = int(np.argmin(Ls))
            lines.append(f"  - {Cmul:g} x base compute: N* = {grid[k] / 1e6:.0f}M params, S* = {C / grid[k]:.0f} "
                         f"steps, L = {Ls[k]:.5f}")
        lines.append("")
    # over-fitting onset per data fraction (trunk checks)
    lines += ["## Held-out loss along the constant-LR trunk (over-fitting check)", "",
              "| run | data frac | epochs at min held-out | min held-out | last epochs | last held-out | "
              "rise after min |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        if not r["val"]:
            continue
        ep = np.array([p["epochs"] for p in r["val"]])
        v = np.array([p["val"][args.metric] for p in r["val"]])
        k = int(np.argmin(v))
        lines.append(f"| {r['name']} | {r['cfg']['args']['data_frac']:g} | {ep[k]:.1f} | {v[k]:.5f} | {ep[-1]:.1f} | "
                     f"{v[-1]:.5f} | {100 * (v[-1] - v[k]) / v[k]:+.1f}% |")
    lines.append("")
    with open(os.path.join(out, f"report_{args.metric}{'_ema' if args.ema else ''}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        cmap = plt.get_cmap("viridis")
        for i, n in enumerate(sizes):
            P = sorted((s, l) for nn, s, l, *_ in full if nn == n)
            col = cmap(i / max(1, len(sizes) - 1))
            axes[0].plot([p[0] for p in P], [p[1] for p in P], "o", color=col, label=f"{n / 1e6:.0f}M")
            if n in fits:
                E, A, al, _ = fits[n]
                ss = np.logspace(np.log10(P[0][0]), np.log10(args.base_steps * 1.5), 100)
                axes[0].plot(ss, E + A * ss ** -al, "-", color=col, alpha=.6)
        axes[0].axvline(args.base_steps, color="grey", ls="--", lw=1)
        axes[0].text(args.base_steps, axes[0].get_ylim()[1], " base", va="top", color="grey")
        axes[0].set_xscale("log"); axes[0].set_yscale("log")
        axes[0].set_xlabel("optimiser steps (batch 128)"); axes[0].set_ylabel(f"held-out {args.metric} loss")
        axes[0].set_title("Fully decayed points, full data"); axes[0].legend(frameon=False)
        for i, r in enumerate(runs):
            if not r["val"]:
                continue
            axes[1].plot([p["epochs"] for p in r["val"]], [p["val"][args.metric] for p in r["val"]], "-",
                         label=f"{r['name']}")
        axes[1].set_xscale("log"); axes[1].set_yscale("log")
        axes[1].axvline(100, color="grey", ls="--", lw=1)
        axes[1].set_xlabel("epochs over the run's training windows"); axes[1].set_ylabel(f"held-out {args.metric}")
        axes[1].set_title("Constant-LR trunk"); axes[1].legend(frameon=False, fontsize=7)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"scaling_{args.metric}{'_ema' if args.ema else ''}.png"), dpi=130)
    except Exception as exc:  # noqa: BLE001
        print(f"(no figure: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
