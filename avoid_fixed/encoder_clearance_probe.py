"""Can the planner's scene encoder "see" land?  Probe the encoder tokens for clearance (2026-12-19).

For held-out scenes (default: the 8,871-window test set test_v5_keys.json) this extracts the encoder's context tokens
c (135 x 512, the only scene information the DiT denoiser receives) and trains a small CROSS-ATTENTION probe -- the
same kind of read-out the denoiser uses -- to predict the clearance to raw land (25 m SDF raster, +-3 km, all land) at
a fixed 13 x 13 grid of points around the ship (x -300..900 m, y -600..600 m, 100 m apart).

Feature sets (all frozen, same probe and budget):
  <name>       encoder tokens of each --models checkpoint (e.g. base, midv5c)
  random       encoder with random initial weights           (architecture prior only)
  <name>_nomap encoder tokens of the first model with the map hidden (all map tokens padded)
  raw_map      the raw map input itself: one token per coastline point, Fourier position features (upper reference
               for "what the input tensor contains")
  prior        per-query mean clearance of the probe-train split (no scene information)

Reading: encoder ~ raw_map -> the encoder keeps the geometry (the problem is elsewhere: decoder / data / goal);
encoder << raw_map -> the encoder throws land geometry away; raw_map poor -> the input representation itself is
too coarse.  Probe-train / test split by scenario file (crc32), 10 % of probe-train held out for model selection.

    python -m avoid_fixed.encoder_clearance_probe --scenario-dir DIR --keys test_v5_keys.json \
        --models "base=...pt;midv5c=...pt" --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .buffer_rule import sample_clearance
from .eval_buffer import load_model
from .model import DpVlaConfig, DpVlaModel, ego_size_features
from .preparedataset import AISScenarioDataset, variable_size_collate
from .utils import ZScoreNormalizer, clamp_normalized_goal, normalize_xy

GX = np.arange(-300.0, 901.0, 100.0)
GY = np.arange(-600.0, 601.0, 100.0)
CLIP_LO, CLIP_HI = -200.0, 1000.0
NEAR_M = 250.0          # "inside a typical 4L buffer" for the classification metric
FREQS = 2.0 ** np.arange(7)


def fourier(xy):
    """xy [..., 2] in units of 2 km -> [..., 30]."""
    f = torch.as_tensor(FREQS, dtype=xy.dtype, device=xy.device) * math.pi
    a = xy[..., :, None] * f                                     # [..., 2, 7]
    return torch.cat([xy, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], dim=-1)


def query_grid():
    xx, yy = np.meshgrid(GX, GY, indexing="xy")
    return torch.tensor(np.stack([xx.ravel(), yy.ravel()], -1), dtype=torch.float32)   # [Q, 2] metres


class Probe(nn.Module):
    def __init__(self, d_in, d=256, heads=4):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))           # always-valid token (scenes with no map)
        self.q = nn.Sequential(nn.Linear(30, d), nn.GELU(), nn.Linear(d, d))
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, tokens, valid, qf):
        B = tokens.shape[0]
        kv = torch.cat([self.null.expand(B, -1, -1), self.tok(tokens)], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=valid.device), ~valid], 1)
        q = self.q(qf).unsqueeze(0).expand(B, -1, -1)
        h, _ = self.attn(q, kv, kv, key_padding_mask=pad, need_weights=False)
        return self.out(q + h).squeeze(-1)                       # [B, Q] in units of 200 m


def auc(score, label):
    """ROC AUC (label True = positive, higher score = more positive)."""
    order = np.argsort(score)
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    n1 = label.sum()
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(pred_m, true_m):
    err = np.abs(pred_m - true_m)
    near = true_m < 500.0
    ss_res = ((pred_m - true_m) ** 2).sum()
    ss_tot = ((true_m - true_m.mean()) ** 2).sum()
    lab = true_m < NEAR_M
    return {"mae_m": float(err.mean()), "mae_near500_m": float(err[near].mean()) if near.any() else float("nan"),
            "r2": float(1 - ss_res / ss_tot), "auc_within_250m": auc(-pred_m.ravel(), lab.ravel()),
            "acc_within_250m": float(((pred_m < NEAR_M) == lab).mean()), "near_share": float(near.mean())}


def train_probe(name, X, V, Y, tr, va, te, qf, args, device, log):
    torch.manual_seed(args.seed)
    probe = Probe(X.shape[-1]).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * max(1, math.ceil(len(tr) / args.probe_batch))
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(k, steps) / steps)))
    yn = (Y.clamp(CLIP_LO, CLIP_HI) / 200.0)

    def predict(idx):
        probe.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                j = idx[i:i + 256]
                outs.append(probe(X[j].to(device).float(), V[j].to(device), qf).cpu())
        probe.train()
        return torch.cat(outs) * 200.0

    best, best_state = float("inf"), None
    g = torch.Generator().manual_seed(args.seed)
    for ep in range(args.epochs):
        perm = tr[torch.randperm(len(tr), generator=g)]
        tot = 0.0
        for i in range(0, len(perm), args.probe_batch):
            j = perm[i:i + args.probe_batch]
            p = probe(X[j].to(device).float(), V[j].to(device), qf)
            loss = F.smooth_l1_loss(p, yn[j].to(device), beta=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(j)
        v = float((predict(va) - Y[va].clamp(CLIP_LO, CLIP_HI)).abs().mean())
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in probe.state_dict().items()}
        if ep % 5 == 4 or ep == args.epochs - 1:
            log(f"[PROBE] {name:14s} epoch {ep + 1:3d} train loss {tot / len(perm):.4f} val MAE {v:6.1f} m")
    probe.load_state_dict(best_state)
    pred = predict(te).numpy()
    return metrics(pred, Y[te].clamp(CLIP_LO, CLIP_HI).numpy()), best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--keys", required=True, help="json list of [file, ego_id, start_frame] (held-out windows)")
    ap.add_argument("--models", required=True, help="name=path;name=path (first one also gets the _nomap set)")
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--probe-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.0f}s] {msg}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": None})
    with open(args.keys) as fh:
        keys = {(str(k[0]), int(k[1]), int(k[2])) for k in json.load(fh)}
    rows = [i for i, e in enumerate(ds.index_map)
            if (os.path.basename(e["file_path"]), int(e["ego_id"]), int(e["start_frame"])) in keys]
    if args.max_windows and len(rows) > args.max_windows:
        rows = sorted(np.random.default_rng(args.seed).choice(rows, args.max_windows, replace=False).tolist())
    files = [os.path.basename(ds.index_map[i]["file_path"]) for i in rows]
    log(f"[DATA] {len(rows)}/{len(keys)} key windows found, {len(set(files))} scenario files, device {device}")

    state_norm = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
                                  std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5]).to(device)
    map_norm = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
    models = {}
    for item in args.models.split(";"):
        name, path = item.split("=", 1)
        models[name] = load_model(os.path.expanduser(path), "ema", device).eval()
    torch.manual_seed(1234)
    cfg = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15, dim_action=4,
                      dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    models["random"] = DpVlaModel(cfg).to(device).eval()
    first = next(iter(models))
    sets = list(models) + [f"{first}_nomap"]
    feats = {s: [] for s in sets}
    valid = {s: [] for s in sets}
    raw_t, raw_v, Ys = [], [], []
    Q = query_grid().to(device)

    loader = DataLoader(Subset(ds, rows), batch_size=args.batch, num_workers=args.workers,
                        collate_fn=variable_size_collate)
    with torch.no_grad():
        for bi, b in enumerate(loader):
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            B = b["ego_history"].shape[0]
            ego = state_norm.normalize(b["ego_history"].float())
            agents = state_norm.normalize(b["agents_history"].float())
            mlines = map_norm.normalize(b["map_lines"].float())
            amask, mmask = b["agent_mask"], b["map_mask"]
            pmask = b.get("map_point_mask")
            if pmask is None:
                pmask = torch.zeros(mlines.shape[:-1], dtype=torch.bool, device=device)
            goal = clamp_normalized_goal(normalize_xy(b["local_goal"].float(), state_norm), max_norm=4.5)
            for s in sets:
                net = models[first] if s.endswith("_nomap") else models[s]
                mm = torch.ones_like(mmask) if s.endswith("_nomap") else mmask
                enc = net.fallback_encoder(ego, agents, mlines, amask, mm, goal=goal, map_point_mask=pmask,
                                           land_sdf=b["clear_sdf"].float() if net.has_land_map else None,
                                           ego_size=ego_size_features(b["ego_length"].float(), b["ego_width"].float())
                                           if getattr(net, "has_ego_size", False) else None)
                feats[s].append(enc.last_hidden_state.half().cpu())
                valid[s].append(enc.attention_mask.bool().cpu())
            pv = ~(mmask[:, :, None] | pmask)                                    # [B, 20, 20] True = real point
            raw_t.append(fourier(mlines).flatten(1, 2).half().cpu())            # [B, 400, 30]
            raw_v.append(pv.flatten(1).cpu())
            Ys.append(sample_clearance(b["clear_sdf"].float(), Q[None].expand(B, -1, -1), 3000.0, 25.0).cpu())
            if bi % 20 == 0:
                log(f"[DATA] encoded {(bi + 1) * args.batch}/{len(rows)}")
    Y = torch.cat(Ys).float()
    X = {s: torch.cat(feats[s]) for s in sets}
    V = {s: torch.cat(valid[s]) for s in sets}
    X["raw_map"], V["raw_map"] = torch.cat(raw_t), torch.cat(raw_v)
    del models

    # salted hash: the key sets themselves were chosen with the plain crc32 rule, which would put ~all files in "test"
    hold = np.array([(zlib.crc32(("probe:" + f).encode()) % 10000) < int(args.test_frac * 10000) for f in files])
    te = torch.as_tensor(np.nonzero(hold)[0])
    trv = np.nonzero(~hold)[0]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(trv)
    nva = max(1, len(trv) // 10)
    va, tr = torch.as_tensor(np.sort(trv[:nva])), torch.as_tensor(np.sort(trv[nva:]))
    Yc = Y.clamp(CLIP_LO, CLIP_HI)
    log(f"[SPLIT] probe-train {len(tr)} / val {len(va)} / test {len(te)} windows; queries {Q.shape[0]}; "
        f"test share of queries within 500 m of land {(Yc[te] < 500).float().mean():.3f}, within {NEAR_M:.0f} m "
        f"{(Yc[te] < NEAR_M).float().mean():.3f}")

    res = {"n_windows": len(rows), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
           "grid": {"x": GX.tolist(), "y": GY.tolist()}, "clip_m": [CLIP_LO, CLIP_HI], "sets": {}}
    prior = Yc[tr].mean(0, keepdim=True).expand(len(te), -1).numpy()
    res["sets"]["prior"] = metrics(prior, Yc[te].numpy())
    log(f"[RESULT] prior          {json.dumps(res['sets']['prior'])}")
    qf = fourier(Q / 2000.0)
    for s in list(X):
        m, vbest = train_probe(s, X[s], V[s], Y, tr, va, te, qf, args, device, log)
        m["val_mae_m"] = vbest
        res["sets"][s] = m
        log(f"[RESULT] {s:14s} {json.dumps(m)}")
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
    log("[TABLE] set | MAE m | MAE near (<500 m) | R2 | AUC within 250 m")
    for s, m in res["sets"].items():
        log(f"[TABLE] {s:14s} | {m['mae_m']:6.1f} | {m['mae_near500_m']:6.1f} | {m['r2']:.3f} | {m['auc_within_250m']:.3f}")
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
