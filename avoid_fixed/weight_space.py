#!/usr/bin/env python3
"""Weight-space editing of planner checkpoints (task arithmetic / interpolation / model soups).

    theta = theta_base + sum_i alpha_i * (theta_i - theta_base)

* one source, alpha in (0, 1): interpolate base -> RL;  alpha > 1: extrapolate the RL update;
  alpha < 0: move AWAY from the RL update ("negate" it);
* several sources with alphas summing to 1: a model soup.

Only floating-point tensors are edited (integer buffers are copied from the base), optionally
restricted to keys starting with ``--only-prefix`` (e.g. ``decoder`` / everything but the encoder).
Output checkpoints carry the BASE checkpoint's contract metadata and map_mode, an EMA copy equal to
the edited weights (so ``--eval-use-ema`` gives the same model), and a ``weight_space`` recipe.
They are evaluation candidates: there is no optimizer state, and nothing here says an edit is better
- run ``configs/eval.sh`` on each one on the same held-out scenes.

    python -m avoid_fixed.weight_space --base BASE.pt --source RL.pt --alphas -0.5,0.5,1.5,2 \
        --out-dir weights_edit/base_vs_oldrl
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import torch


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def state_of(ckpt, which):
    if which == "ema":
        ema = ckpt.get("ema")
        if not (isinstance(ema, dict) and isinstance(ema.get("shadow"), dict)):
            raise ValueError("checkpoint has no EMA shadow state")
        return ema["shadow"]
    return ckpt["model"]


def combine(base_sd, source_sds, alphas, only_prefix=None):
    """Return (edited state dict, per-module stats).  All state dicts must share keys and shapes."""
    if len(source_sds) != len(alphas):
        raise ValueError("one alpha per source")
    for i, sd in enumerate(source_sds):
        if set(sd) != set(base_sd):
            missing = sorted(set(base_sd) ^ set(sd))[:5]
            raise ValueError(f"source {i} keys differ from base, e.g. {missing}")
    out, stats = {}, defaultdict(lambda: {"delta2": 0.0, "base2": 0.0, "edited": 0})
    for key, b in base_sd.items():
        editable = torch.is_tensor(b) and b.is_floating_point() and (only_prefix is None or key.startswith(only_prefix))
        if not editable:
            out[key] = b.clone() if torch.is_tensor(b) else b
            continue
        acc = b.double().clone()
        for sd, a in zip(source_sds, alphas):
            s = sd[key]
            if s.shape != b.shape:
                raise ValueError(f"{key}: shape {tuple(s.shape)} != base {tuple(b.shape)}")
            acc += float(a) * (s.double() - b.double())
        out[key] = acc.to(b.dtype)
        group = ".".join(key.split(".")[:2])
        st = stats[group]
        st["delta2"] += float((acc - b.double()).pow(2).sum())
        st["base2"] += float(b.double().pow(2).sum())
        st["edited"] += 1
    return out, dict(stats)


def task_vector_report(base_sd, src_sd):
    """Relative size of (src - base) per module: shows WHERE an RL run changed the model."""
    rows = defaultdict(lambda: [0.0, 0.0])
    for key, b in base_sd.items():
        if not (torch.is_tensor(b) and b.is_floating_point()):
            continue
        group = ".".join(key.split(".")[:2])
        rows[group][0] += float((src_sd[key].double() - b.double()).pow(2).sum())
        rows[group][1] += float(b.double().pow(2).sum())
    return {g: (d ** 0.5) / max(n ** 0.5, 1e-12) for g, (d, n) in sorted(rows.items())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--source", action="append", required=True, help="repeat for several sources")
    p.add_argument("--alphas", required=True,
                   help="one source: comma list of alphas, one checkpoint each (e.g. -0.5,0.5,1.5); "
                        "several sources: one alpha per source separated by ':', several recipes by ',' "
                        "(e.g. 0.5:0.5,0.3:0.7)")
    p.add_argument("--base-weights", choices=("model", "ema"), default="model")
    p.add_argument("--source-weights", choices=("model", "ema"), default="model")
    p.add_argument("--only-prefix", default=None, help="edit only keys starting with this prefix")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--report-only", action="store_true", help="print the task-vector report, write nothing")
    args = p.parse_args(argv)

    base_ckpt = load(args.base)
    base_sd = state_of(base_ckpt, args.base_weights)
    src_ckpts = [load(s) for s in args.source]
    src_sds = [state_of(c, args.source_weights) for c in src_ckpts]
    base_mode = base_ckpt.get("map_mode") or (base_ckpt.get("rl_config") or {}).get("map_mode") or "ring"
    for path, c in zip(args.source, src_ckpts):
        mode = c.get("map_mode") or (c.get("rl_config") or {}).get("map_mode") or "ring"
        if mode != base_mode:
            raise ValueError(f"{path}: map_mode {mode!r} != base {base_mode!r}; weights of different map "
                             "encodings must not be mixed")

    for path, sd in zip(args.source, src_sds):
        print(f"task vector |src-base|/|base| per module: {os.path.basename(path)}")
        for g, r in task_vector_report(base_sd, sd).items():
            print(f"   {g:40s} {r:.3e}")
    if args.report_only:
        return 0

    recipes = []
    for item in args.alphas.split(","):
        parts = [float(x) for x in item.split(":")]
        if len(parts) != len(src_sds):
            raise ValueError(f"recipe {item!r} needs {len(src_sds)} alpha(s)")
        recipes.append(parts)

    os.makedirs(args.out_dir, exist_ok=True)
    written = []
    for alphas in recipes:
        merged, stats = combine(base_sd, src_sds, alphas, args.only_prefix)
        tag = "_".join(f"{a:+.2f}".replace("+", "p").replace("-", "m").replace(".", "") for a in alphas)
        out_path = os.path.join(args.out_dir, f"edit_a{tag}.pt")
        recipe = {
            "formula": "theta_base + sum_i alpha_i * (theta_i - theta_base)",
            "base": os.path.abspath(args.base), "base_weights": args.base_weights,
            "sources": [os.path.abspath(s) for s in args.source], "source_weights": args.source_weights,
            "alphas": alphas, "only_prefix": args.only_prefix,
            "relative_change_vs_base": {g: (s["delta2"] ** 0.5) / max(s["base2"] ** 0.5, 1e-12)
                                        for g, s in stats.items()},
        }
        ckpt = {
            "epoch": base_ckpt.get("epoch"),
            "model": merged,
            "ema": {"decay": 0.999, "shadow": merged},
            "checkpoint_contract": base_ckpt.get("checkpoint_contract"),
            "map_mode": base_mode,
            "map_crop_radius_m": base_ckpt.get("map_crop_radius_m", 2000.0),
            "map_tile_m": base_ckpt.get("map_tile_m", 300.0),
            "weight_space": recipe,
        }
        tmp = out_path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, out_path)
        written.append(out_path)
        print(f"wrote {out_path}  alphas={alphas}")
    with open(os.path.join(args.out_dir, "recipes.json"), "w") as fh:
        json.dump({"written": written, "base": args.base, "sources": args.source}, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
