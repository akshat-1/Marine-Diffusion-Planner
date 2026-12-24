"""Scaling-law runs: train_goal's model and objective (goal_loss.py) on the tensor cache (sample_cache.py), one
GPU per run, with a held-out loss curve.

* Split: windows of eval hold-out files (crc32 rule of train_rl, 30%) are NEVER trained on here; they give the
  validation set (fixed 4096 windows shared by every run).  --data-frac keeps a nested, file-level subset of the
  remaining 70% (a file kept at 1/16 is also kept at 1/4).
* Held-out metric: the training objective, without augmentation, at 8 fixed diffusion times with fixed noise
  (identical draws for every run), on raw and EMA weights; also on 2048 windows of the run's own training data
  (generalisation gap).
* Schedule: warm-up-stable-decay.  The constant-LR trunk is branched at every --cooldowns step S (and at
  --trunk-steps): the branch decays the LR to --min-lr over decay_frac*S steps, is evaluated, and is discarded,
  so one run yields several fully decayed points of the loss-vs-compute curve.
Records go to OUT/metrics.jsonl; OUT/final.pt holds the last branch's weights (model + EMA + architecture).

    python -m avoid_fixed.train_scaling --cache C --out runs/scaling/h512_d6_f1 --hidden 512 --depth 6 --heads 8 \
        --trunk-steps 64000 --cooldowns 4000,16000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "avoid_fixed"

from . import goal_loss as gl  # noqa: E402
from .model import DpVlaModel  # noqa: E402
from .sample_cache import CachedWindows  # noqa: E402
from .utils import ExponentialMovingAverage, apply_maritime_augmentations  # noqa: E402
from .checkpoint_contract import checkpoint_metadata  # noqa: E402

VAL_SEED, NOISE_SEED, T_GRID = 12345, 999, 8


def target_z_max(cache) -> np.ndarray:
    """Per row: max |normalised model target| (ego_target channels 2:6 through train_goal's state normaliser)."""
    state_norm, _ = gl.make_normalizers("cpu")
    mean = state_norm.mean.reshape(-1)[2:6].numpy() if hasattr(state_norm, "mean") else np.array([3.5, 0, 0, 0])
    std = state_norm.std.reshape(-1)[2:6].numpy() if hasattr(state_norm, "std") else np.array([3.0, 1, 1, 0.05])
    out = np.zeros(cache.n, dtype=np.float32)
    for lo, arr in zip(cache.lo, cache.arrays):
        et = arr["ego_target"]
        for a in range(0, len(et), 65536):
            x = (np.asarray(et[a:a + 65536, :, 2:6], dtype=np.float32) - mean) / std
            out[lo + a: lo + a + len(x)] = np.nan_to_num(np.abs(x), nan=np.inf).max(axis=(1, 2))
    return out


def data_subset_keep(name: str, frac: float) -> bool:
    return (zlib.crc32((name + "|data").encode("utf-8")) % 1_000_000) < int(round(frac * 1_000_000))


class EpochSampler:
    """Shuffled passes without replacement over the training rows (like train_goal's epochs)."""

    def __init__(self, rows: np.ndarray, seed: int):
        self.rows, self.rng, self.pos, self.epoch = rows, np.random.default_rng(seed), 0, 0
        self.perm = self.rng.permutation(len(rows))

    def next(self, n: int) -> np.ndarray:
        out = []
        while n > 0:
            if self.pos >= len(self.perm):
                self.perm, self.pos, self.epoch = self.rng.permutation(len(self.rows)), 0, self.epoch + 1
            take = min(n, len(self.perm) - self.pos)
            out.append(self.rows[self.perm[self.pos:self.pos + take]])
            self.pos += take
            n -= take
        return np.concatenate(out)


def lr_at(step: int, *, peak: float, floor: float, warmup: int, decay_start: int | None, decay_len: int) -> float:
    if step < warmup:
        return floor + (peak - floor) * step / max(1, warmup)
    if decay_start is None or step < decay_start:
        return peak
    p = min(1.0, (step - decay_start) / max(1, decay_len))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * p))


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_type = self.device.type
        self.use_amp = self.device_type == "cuda" and torch.cuda.is_bf16_supported()
        self.amp_dtype = torch.bfloat16 if self.use_amp else torch.float32
        torch.manual_seed(args.seed)
        self.config = gl.make_config(args.hidden, args.depth, args.heads)
        self.model = DpVlaModel(self.config).to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.ema = ExponentialMovingAverage(self.model, decay=args.ema_decay)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.min_lr, weight_decay=0.01)
        self.state_norm, self.map_norm = gl.make_normalizers(self.device)
        self.sde = gl.make_diffusion_sde()

        t0 = time.time()
        self.cache = CachedWindows(args.cache, in_ram=args.in_ram)
        ok, hold, names = self.cache.ok, self.cache.eval_holdout, self.cache.file_name
        keep_file = {}
        train_mask = ok & ~hold
        if args.data_frac < 1.0:
            for n in np.unique(names[train_mask]):
                keep_file[n] = data_subset_keep(str(n), args.data_frac)
            train_mask &= np.array([keep_file.get(n, False) for n in names])
        self.target_z = None
        if args.max_target_z > 0 or args.val_clean_z > 0:
            self.target_z = target_z_max(self.cache)
        self.n_dropped_outliers = 0
        if args.max_target_z > 0:
            drop = train_mask & (self.target_z > args.max_target_z)
            self.n_dropped_outliers = int(drop.sum())
            train_mask &= ~drop
        self.train_rows = np.nonzero(train_mask)[0]
        self.n_train_files = int(len(np.unique(names[self.train_rows])))
        vrng = np.random.default_rng(VAL_SEED)
        hold_rows = np.nonzero(ok & hold)[0]
        self.val_rows = np.sort(vrng.choice(hold_rows, size=min(args.val_windows, len(hold_rows)), replace=False))
        clean_z = args.val_clean_z or args.max_target_z
        self.val_clean_rows = (self.val_rows[self.target_z[self.val_rows] <= clean_z]
                               if self.target_z is not None and clean_z > 0 else None)
        prng = np.random.default_rng(VAL_SEED + 1)
        self.probe_rows = np.sort(prng.choice(self.train_rows, size=min(args.probe_windows, len(self.train_rows)),
                                              replace=False))
        g = torch.Generator().manual_seed(NOISE_SEED)
        self.noise = torch.randn(max(args.val_windows, args.probe_windows), T_GRID, 15, 4, generator=g)
        eps = self.sde.time_sampler.eps
        self.t_grid = [eps + (k + 0.5) / T_GRID * (1.0 - eps) for k in range(T_GRID)]
        self.sampler = EpochSampler(self.train_rows, args.seed)
        os.makedirs(args.out, exist_ok=True)
        self.log_path = os.path.join(args.out, "metrics.jsonl")
        self.log({"kind": "config", "args": vars(args), "n_params": self.n_params, "n_train_windows":
                  int(len(self.train_rows)), "n_train_files": self.n_train_files, "n_val": int(len(self.val_rows)),
                  "n_probe": int(len(self.probe_rows)), "n_dropped_outliers": self.n_dropped_outliers,
                  "n_val_clean": None if self.val_clean_rows is None else int(len(self.val_clean_rows)), "amp": str(self.amp_dtype), "device":
                  torch.cuda.get_device_name(0) if self.device_type == "cuda" else "cpu",
                  "cache_load_s": round(time.time() - t0, 1), "t_grid": self.t_grid})

    def log(self, rec: dict):
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        brief = {k: v for k, v in rec.items() if k not in ("args", "per_t", "t_grid")}
        print(json.dumps(brief)[:400], flush=True)

    def _losses(self, batch, **kw):
        return gl.goal_losses(self.model, self.model, batch, config=self.config, state_normalizer=self.state_norm,
                              map_normalizer=self.map_norm, diffusion_sde=self.sde, device=self.device,
                              use_amp=self.use_amp, amp_dtype=self.amp_dtype, device_type=self.device_type,
                              **gl.OBSTACLE_DEFAULTS, **kw)

    @torch.no_grad()
    def evaluate(self, rows: np.ndarray) -> dict:
        self.model.eval()
        sums = {k: 0.0 for k in ("vel", "wpt", "goal", "obstacle")}
        per_t = np.zeros(T_GRID)
        wsum = 0.0
        totals = []
        bs = self.args.eval_batch
        for i in range(0, len(rows), bs):
            batch = {k: v.to(self.device) for k, v in self.cache.gather(rows[i:i + bs]).items()}
            n = len(rows[i:i + bs])
            for k, tk in enumerate(self.t_grid):
                out = self._losses(batch, t_cont=torch.full((n,), tk, device=self.device),
                                   noise=self.noise[i:i + n, k].to(self.device))
                w = out["imit_w"].float()
                ws = float(w.sum())
                sums["vel"] += float((out["per_vel"] * w).sum())
                sums["wpt"] += float((out["per_wpt"] * w).sum())
                sums["goal"] += float((out["per_goal"] * w).sum())
                sums["obstacle"] += float(out["loss_obstacle"]) * ws
                per_t[k] += float((out["per_vel"] * w).sum())
                wsum += ws
                tot = out["per_vel"] + 0.1 * out["per_wpt"] + out["per_goal"]
                totals.append(tot[w > 0].float().cpu().numpy())
        self.model.train()
        res = {k: v / max(wsum, 1e-9) for k, v in sums.items()}
        res["total"] = res["vel"] + 0.1 * res["wpt"] + res["goal"] + gl.OBSTACLE_DEFAULTS["obstacle_weight"] * res["obstacle"]
        allt = np.concatenate(totals) if totals else np.zeros(1)
        res["median_total_no_obs"] = float(np.median(allt))
        res["per_t_vel"] = (per_t / max(wsum / T_GRID, 1e-9)).round(6).tolist()
        return res

    def eval_all(self) -> dict:
        out = {"val": self.evaluate(self.val_rows), "probe": self.evaluate(self.probe_rows)}
        if self.val_clean_rows is not None:   # same windows minus outlier targets (index-aligned noise kept)
            out["val_clean"] = self.evaluate(self.val_clean_rows)
        self.ema.apply_shadow(self.model)
        try:
            out["val_ema"] = self.evaluate(self.val_rows)
        finally:
            self.ema.restore(self.model)
        return out

    def train_steps(self, start: int, end: int, sampler: EpochSampler, sched: dict, tag: str) -> None:
        a = self.args
        losses = []
        t0 = time.time()
        for step in range(start, end):
            lr = lr_at(step, peak=a.lr, floor=a.min_lr, warmup=a.warmup_steps, **sched)
            for g_ in self.opt.param_groups:
                g_["lr"] = lr
            raw = {k: v.to(self.device, non_blocking=True) for k, v in self.cache.gather(sampler.next(a.batch_size)).items()}
            batch = apply_maritime_augmentations(raw)
            out = self._losses(batch)
            loss = out["loss"]
            if not (bool(out["finite_inputs"]) and torch.isfinite(loss)):
                self.opt.zero_grad(set_to_none=True)
                continue
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.ema.update(self.model)
            losses.append(float(loss.detach()))
            if (step + 1) % a.log_every == 0:
                dt = time.time() - t0
                self.log({"kind": "train", "branch": tag, "step": step + 1, "lr": lr,
                          "loss_mean": float(np.mean(losses)), "loss_median": float(np.median(losses)),
                          "steps_per_s": round(len(losses) / max(dt, 1e-9), 2), "epoch": sampler.epoch})
                losses, t0 = [], time.time()

    def evaluate_checkpoints(self, specs: str) -> None:
        """Score existing checkpoints (train_goal / train_rl / final.pt) on the same windows, noise and times."""
        for spec in [x for x in specs.split(",") if x.strip()]:
            name, path = spec.split("=", 1) if "=" in spec else (os.path.basename(spec), spec)
            ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
            arch = ck.get("arch") or {"hidden_size": 512, "depth": 6, "num_heads": 8}
            self.config = gl.make_config(arch["hidden_size"], arch["depth"], arch["num_heads"])
            self.model = DpVlaModel(self.config).to(self.device)
            self.model.load_state_dict(ck["model"], strict=True)
            self.ema = ExponentialMovingAverage(self.model, decay=self.args.ema_decay)
            if "ema" in ck:
                self.ema.load_state_dict(ck["ema"], strict=True)
            res = self.eval_all()
            self.ema.apply_shadow(self.model)
            try:
                res["probe_ema"] = self.evaluate(self.probe_rows)
            finally:
                self.ema.restore(self.model)
            self.log({"kind": "checkpoint", "name": name, "path": path, "epoch": ck.get("epoch"),
                      "n_params": sum(p.numel() for p in self.model.parameters()), **res})
            del ck

    def snapshot(self):
        return {"model": copy.deepcopy(self.model.state_dict()), "ema": copy.deepcopy(self.ema.state_dict()),
                "opt": copy.deepcopy(self.opt.state_dict()), "sampler": copy.deepcopy(self.sampler)}

    def restore(self, s):
        self.model.load_state_dict(s["model"])
        self.ema.load_state_dict(s["ema"])
        self.opt.load_state_dict(s["opt"])
        self.sampler = s["sampler"]

    def _resume_path(self) -> str:
        return os.path.join(self.args.out, "resume.pt")

    def save_resume(self, step: int, next_val: int, done: list) -> None:
        """Trunk state (never mid-cooldown), written atomically so a killed job can continue from it."""
        path = self._resume_path()
        tmp = path + ".tmp"
        torch.save({"model": self.model.state_dict(), "ema": self.ema.state_dict(), "opt": self.opt.state_dict(),
                    "sampler": self.sampler, "step": step, "next_val": next_val, "done": list(done),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if self.device_type == "cuda" else None,
                    "arch": [self.args.hidden, self.args.depth, self.args.heads],
                    "trunk_steps": self.args.trunk_steps, "data_frac": self.args.data_frac}, tmp)
        os.replace(tmp, path)

    def load_resume(self):
        path = self._resume_path()
        if not os.path.exists(path):
            return 0, self.args.val_every, []
        st = torch.load(path, map_location=self.device, weights_only=False)
        a = self.args
        if st["arch"] != [a.hidden, a.depth, a.heads] or st["trunk_steps"] != a.trunk_steps \
                or st["data_frac"] != a.data_frac:
            raise ValueError(f"{path} was written by a different run spec")
        self.model.load_state_dict(st["model"])
        self.ema.load_state_dict(st["ema"])
        self.opt.load_state_dict(st["opt"])
        self.sampler = st["sampler"]
        torch.set_rng_state(st["torch_rng"].cpu())
        if st["cuda_rng"] is not None and self.device_type == "cuda":
            torch.cuda.set_rng_state_all([r.cpu() for r in st["cuda_rng"]])
        self.log({"kind": "resume", "step": st["step"], "done": st["done"]})
        return st["step"], st["next_val"], st["done"]

    def run(self):
        a = self.args
        f = a.decay_frac
        branches = sorted({int(s) for s in a.cooldowns.split(",") if s.strip()} | {a.trunk_steps})
        if branches[0] <= a.warmup_steps:
            raise ValueError("every cooldown must start after the warm-up")
        step, next_val, done = self.load_resume() if a.resume else (0, a.val_every, [])
        for b in branches:
            if b in done:
                continue
            while step < b:                                   # constant-LR trunk, with periodic held-out checks
                stop = min(b, next_val)
                self.train_steps(step, stop, self.sampler, dict(decay_start=None, decay_len=1), "trunk")
                step = stop
                if step == next_val:
                    self.log({"kind": "val", "branch": "trunk", "step": step, "samples": step * a.batch_size,
                              "epochs": step * a.batch_size / len(self.train_rows), **self.eval_all()})
                    next_val += a.val_every
                    if a.resume:
                        self.save_resume(step, next_val, done)
            d = max(1, int(round(f * b)))
            final = b == branches[-1]
            snap = None if final else self.snapshot()
            if not final:
                self.sampler = copy.deepcopy(self.sampler)
                self.sampler.rng = np.random.default_rng(a.seed * 1000003 + b)
            self.train_steps(b, b + d, self.sampler, dict(decay_start=b, decay_len=d), f"cooldown@{b}")
            total = b + d
            self.log({"kind": "cooldown", "branch_at": b, "step": total, "samples": total * a.batch_size,
                      "epochs": total * a.batch_size / len(self.train_rows), "n_params": self.n_params,
                      "n_train_windows": int(len(self.train_rows)), **self.eval_all()})
            if final:
                if a.save_final:
                    torch.save({"model": self.model.state_dict(), "ema": self.ema.state_dict(),
                                "arch": {"hidden_size": a.hidden, "depth": a.depth, "num_heads": a.heads},
                                "steps": total, "data_frac": a.data_frac, "checkpoint_contract": checkpoint_metadata(),
                                "map_mode": "local_tiles", "map_crop_radius_m": 2000.0, "map_tile_m": 300.0},
                               os.path.join(a.out, "final.pt"))
            else:
                self.restore(snap)
                del snap
                done.append(b)
                if a.resume:
                    self.save_resume(step, next_val, done)
        self.log({"kind": "done"})
        if a.resume and os.path.exists(self._resume_path()):
            os.remove(self._resume_path())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128, help="= train_goal's global batch")
    p.add_argument("--trunk-steps", type=int, default=0, help="last branch point (its decay runs after it)")
    p.add_argument("--eval-checkpoints", type=str, default="",
                   help="name=path,...: only score these checkpoints on the held-out / training windows")
    p.add_argument("--cooldowns", type=str, default="", help="extra branch points, comma separated")
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-4, help="train_goal's peak")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--data-frac", type=float, default=1.0, help="fraction of the non-hold-out files")
    p.add_argument("--val-every", type=int, default=4000)
    p.add_argument("--val-windows", type=int, default=4096)
    p.add_argument("--probe-windows", type=int, default=2048)
    p.add_argument("--eval-batch", type=int, default=512)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--in-ram", action="store_true", help="read the whole cache into memory (~9.5 GB)")
    p.add_argument("--save-final", action="store_true")
    p.add_argument("--max-target-z", type=float, default=0.0,
                   help="drop training windows whose normalised target exceeds this anywhere (0 = keep all)")
    p.add_argument("--val-clean-z", type=float, default=0.0,
                   help="also report val_clean = held-out windows with max |target z| <= this (default: max-target-z)")
    p.add_argument("--resume", action="store_true",
                   help="keep OUT/resume.pt at every trunk check / branch return and continue from it if present")
    args = p.parse_args()
    if not 0.0 < args.data_frac <= 1.0:
        raise ValueError("--data-frac must be in (0, 1]")
    r = Runner(args)
    if args.eval_checkpoints:
        r.evaluate_checkpoints(args.eval_checkpoints)
    elif args.trunk_steps > 0:
        r.run()
    else:
        raise ValueError("give --trunk-steps (train) or --eval-checkpoints (score)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
