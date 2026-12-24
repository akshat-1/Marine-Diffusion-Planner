"""Why did mid-training v2 not change sampled paths?  CPU diagnostic on the SAME validation splits as the trainer.

For synthetic-val (teacher) and real-hold-out windows, and for each model (standard checkpoints, EMA):
  * target statistics per x0 channel [vx, vy, theta, r] (normalised): mean, std, |z| p99, share of rows with |z|>5
  * label self-consistency: integrate the target velocities -> waypoints, compare with the target positions (m)
  * x0 error per channel at t in {0.1, 0.3, 0.5, 0.7, 0.9}
  * sampled paths (6 DPM steps, temperature 0.5, identical noise per model): ADE / FDE to the target path (m),
    end distance to the goal (m), buffer-violation rate on feasible rows, mean violation depth (m)

    python -m avoid_fixed.diagnose_midv2 --scenario-dir ... --synthetic-dir ~/scratch/synthetic_4L \
        --models base=...pt,v2best=...pt --out runs/diag_midv2.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .train_goal import build_loader, _init_from_checkpoint
from .preparedataset import AISScenarioDataset, variable_size_collate
from .mixed_data import MixedScenarioDataset, SyntheticPool
from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
from .utils import ZScoreNormalizer, clamp_normalized_goal, normalize_xy, normalized_velocity_to_physical_waypoints
from .buffer_rule import (K_OPEN, K_PORT, effective_length, hull_radius, required_buffer, sample_clearance, tier_buffer,
                          tier_from_start_clearance)
from .train_midtrain_v2 import TaggedMixed, eval_holdout, patch_pool_scan_for_tier, path_points, syn_val_split

CH = ("vx", "vy", "theta", "r")
TS = (0.1, 0.3, 0.5, 0.7, 0.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--synthetic-dir", required=True)
    ap.add_argument("--models", required=True, help="name=ckpt,name=ckpt (standard checkpoints)")
    ap.add_argument("--weights", default="ema", choices=("ema", "model"))
    ap.add_argument("--n", type=int, default=512, help="windows per split")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None, help="npz: per-window difficulty features + per-model errors (syn split)")
    ap.add_argument("--n-syn", type=int, default=0, help="syn windows (default --n)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    device = torch.device("cpu")

    patch_pool_scan_for_tier()
    clear_spec = {"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": 2000.0}
    dkw = {"map_mode": "local_tiles", "map_crop_radius_m": 2000.0, "map_tile_m": 300.0, "expert_clear_check": False,
           "clearance_raster": clear_spec}
    real, _, _ = build_loader(args.scenario_dir, batch_size=args.batch, dataset_kwargs=dkw, is_distributed=False,
                              use_stratified_sampling=False, num_workers=0)
    hold_rows = [e for e in real.index_map if eval_holdout(e["file_path"])]
    real.index_map = [e for e in real.index_map if not eval_holdout(e["file_path"])]
    pool = SyntheticPool(lambda sd, cache: AISScenarioDataset(scenario_dir=sd, obs_frames=15, pred_frames=15,
                                                              max_agents=10, max_polylines=20, index_cache_file=cache,
                                                              **dkw),
                         args.synthetic_dir, rank=0, distributed=False)
    pool.sync()
    mixed = MixedScenarioDataset(real, pool)
    data = TaggedMixed(mixed)
    sval = np.array([syn_val_split(e["file_path"], 0.05) for e in pool.index_map], bool)
    rng = np.random.default_rng(1234)                                    # same draws as the trainer's validation
    syn_idx = np.flatnonzero(sval)
    syn_idx = mixed.n_real + rng.choice(syn_idx, size=min(2048, syn_idx.size), replace=False)
    hold = [hold_rows[i] for i in rng.choice(len(hold_rows), size=min(1024, len(hold_rows)), replace=False)]
    hold_ds = __import__("copy").copy(real)
    hold_ds.index_map = hold
    splits = {"syn": (data, syn_idx[: (args.n_syn or args.n)].tolist()), "real": (hold_ds, list(range(min(args.n, len(hold)))))}

    config = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15, dim_action=4,
                         dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    models = {}
    for item in args.models.split(","):
        name, path = item.split("=", 1)
        m = DpVlaModel(config).to(device)
        _init_from_checkpoint(path, args.weights, m, device, "local_tiles", False)
        models[name] = m.eval()

    state_norm = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
                                  std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5]).to(device)
    map_norm = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
    ac = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    sde = NoiseScheduleVP(schedule="discrete", betas=torch.clip(1.0 - ac[1:] / ac[:-1], 0.0001, 0.9999))
    dsde = DiffusionSDE(sde=sde, time_sampler=TimeSampler(sample_method="uniform", eps=1e-3), sample_order=2,
                        sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)

    def wpt(x, dt):
        return normalized_velocity_to_physical_waypoints(x, state_norm, dt, detach_window_size=3)

    def viol_depth(w, sdf, L_eff, tier):
        d = sample_clearance(sdf, path_points(w, 4), 3000.0, 25.0)
        r = hull_radius(L_eff)[:, None]
        B = tier_buffer(L_eff, tier)[:, None]
        deficit_m = torch.relu(B + r - d).amax(dim=1)
        return (deficit_m > 0) & (tier > 0), deficit_m, (d - r).amin(dim=1)

    out = {}
    for split, (ds, idx) in splits.items():
        dl = DataLoader(Subset(ds, idx), batch_size=args.batch, num_workers=args.workers,
                        collate_fn=variable_size_collate)
        tgt = []
        cons = []
        tv_, td_, ta_, tc_ = [], [], [], []
        acc = {n: {"x0_ch": torch.zeros(len(TS), 4), "ade": [], "fde": [], "goal": [], "viol": [], "depth": [],
                   "minclr": [], "act": []} for n in models}
        nt = 0
        feat = {k: [] for k in ("intrusion", "goal_margin", "start_margin", "turn_total_deg", "turn_max_deg", "tier",
                                "teacher_clear", "B", "L", "speed")}
        x0row = {n: [] for n in models}
        for bi, b in enumerate(dl):
            B = b["ego_target"].shape[0]
            is_syn = b["is_syn"].bool() if split == "syn" else torch.zeros(B, dtype=torch.bool)
            ego_hist = state_norm.normalize(b["ego_history"].float())
            target = state_norm.normalize(b["ego_target"].float())
            x0 = target[:, :, 2:6]
            agents = state_norm.normalize(b["agents_history"].float())
            map_lines = map_norm.normalize(b["map_lines"].float())
            goal = clamp_normalized_goal(normalize_xy(b["local_goal"].float(), state_norm), max_norm=4.5)
            proprio = torch.cat([ego_hist[:, -1, :], torch.zeros((B, max(0, 12 - ego_hist.shape[-1])))], -1)[:, :12]
            L_eff = effective_length(b["ego_length"].float())
            sdf = b["clear_sdf"].float()
            d0 = sample_clearance(sdf, torch.zeros(B, 1, 2), 3000.0, 25.0)[:, 0]
            syn_tier = b["syn_tier"].float() if "syn_tier" in b else torch.zeros(B)
            tier = torch.where(is_syn, syn_tier, tier_from_start_clearance(d0, L_eff))
            dt = b["dt"].float()
            tgt_w = b["ego_target"][:, :, :2].float()
            if args.dump:
                r_ = hull_radius(L_eff)
                Bt = tier_buffer(L_eff, tier)
                gp = b["local_goal"].float()
                straight = torch.linspace(0, 1, 16)[1:, None] * gp[:, None]
                cs = (sample_clearance(sdf, path_points(straight, 4), 3000.0, 25.0) - r_[:, None]).amin(dim=1)
                stp = torch.diff(torch.cat([torch.zeros(B, 1, 2), tgt_w], 1), dim=1)
                crs = torch.atan2(stp[..., 1], stp[..., 0])
                dc = torch.diff(crs, dim=1)
                dc = torch.atan2(torch.sin(dc), torch.cos(dc)).abs() * (stp[:, 1:].norm(dim=-1) > 2.0)
                for k_, v_ in (("intrusion", (Bt - cs) / Bt.clamp_min(1.0)),
                               ("goal_margin", sample_clearance(sdf, gp[:, None], 3000.0, 25.0)[:, 0] - r_ - Bt),
                               ("start_margin", d0 - r_ - Bt), ("turn_total_deg", torch.rad2deg(dc.sum(1))),
                               ("turn_max_deg", torch.rad2deg(dc.amax(1))), ("tier", tier),
                               ("teacher_clear", (sample_clearance(sdf, path_points(tgt_w, 4), 3000.0, 25.0)
                                                  - r_[:, None]).amin(dim=1)),
                               ("B", Bt), ("L", L_eff), ("speed", stp.norm(dim=-1).mean(1) / dt)):
                    feat[k_].append(v_.float())
            tgt.append(x0.reshape(-1, 4))
            cons.append((wpt(x0, dt) - tgt_w).norm(dim=-1).mean(dim=1))
            for w_ in (tgt_w, wpt(x0, dt)):                               # teacher/expert label itself
                v_, d_, c_ = viol_depth(w_, sdf, L_eff, tier)
                tv_.append(v_); td_.append(d_); tc_.append(c_); ta_.append(tier > 0)
            g = torch.Generator().manual_seed(1000 + bi)
            noises = [torch.randn(x0.shape, generator=g) for _ in TS]
            for name, m in models.items():
                enc = m.fallback_encoder(ego_hist, agents, map_lines, b["agent_mask"], b["map_mask"], goal=goal,
                                         map_point_mask=b.get("map_point_mask"))
                for k, tv in enumerate(TS):
                    t = torch.full((B,), tv)
                    a, s = sde.marginal_alpha(t), sde.marginal_std(t)
                    xt = a[:, None, None] * x0 + s[:, None, None] * noises[k]
                    pr = m(action_with_noise=xt, time=dsde.model_input_time(t), proprio=proprio,
                           encoder_hidden_states=enc.last_hidden_state, attention_mask=enc.attention_mask).prediction
                    acc[name]["x0_ch"][k] += ((pr.float() - x0) ** 2).sum(dim=(0, 1)) / x0.shape[1]
                    e_row = ((pr.float() - x0) ** 2).mean(dim=(1, 2)) / len(TS)
                    if k == 0:
                        x0row[name].append(e_row)
                    else:
                        x0row[name][-1] = x0row[name][-1] + e_row
                torch.manual_seed(7 + bi)
                samp = m.generate(diffusion_sde=dsde, encoder_hidden_states=enc.last_hidden_state, proprio=proprio,
                                  attention_mask=enc.attention_mask, steps=args.steps, sample_temperature=0.5).float()
                w = wpt(samp, dt)
                v, depth, minclr = viol_depth(w, sdf, L_eff, tier)
                acc[name]["ade"].append((w - tgt_w).norm(dim=-1).mean(dim=1))
                acc[name]["fde"].append((w[:, -1] - tgt_w[:, -1]).norm(dim=-1))
                acc[name]["goal"].append((w[:, -1] - b["local_goal"].float()).norm(dim=-1))
                acc[name]["viol"].append(v)
                acc[name]["depth"].append(depth)
                acc[name]["minclr"].append(minclr)
                acc[name]["act"].append(tier > 0)
            nt += B
            print(f"[DIAG] {split} {nt}/{len(idx)}", flush=True)
        T = torch.cat(tgt)
        rec = {"n": nt,
               "target": {c: {"mean": float(T[:, i].mean()), "std": float(T[:, i].std()),
                              "abs_p99": float(T[:, i].abs().quantile(0.99)), "abs_max": float(T[:, i].abs().max())}
                          for i, c in enumerate(CH)},
               "rows_z_gt5": float((torch.cat(tgt).reshape(-1, 15, 4).abs().flatten(1).amax(1) > 5).float().mean()),
               "label_consistency_m": {"mean": float(torch.cat(cons).mean()), "p90": float(torch.cat(cons).quantile(0.9))},
               "models": {}}
        for j, nm in enumerate(("label_positions", "label_integrated_velocity")):
            v_, d_, c_, a_ = (torch.cat(x[j::2]) for x in (tv_, td_, tc_, ta_))
            rec[nm] = {"feasible_rows": int(a_.sum()), "viol_rate": float(v_[a_].float().mean()) if a_.any() else None,
                       "viol_depth_m_median_of_violators": float(d_[v_].median()) if v_.any() else 0.0,
                       "min_clear_m_median_feasible": float(c_[a_].median()) if a_.any() else None}
        for name, a in acc.items():
            act = torch.cat(a["act"])
            depth = torch.cat(a["depth"])
            viol = torch.cat(a["viol"])
            rec["models"][name] = {
                "x0_err_per_t_channel": {f"t{tv}": {c: float(a["x0_ch"][k, i] / nt) for i, c in enumerate(CH)}
                                         for k, tv in enumerate(TS)},
                "x0_err_channel_mean": {c: float(a["x0_ch"][:, i].mean() / nt) for i, c in enumerate(CH)},
                "ade_m": float(torch.cat(a["ade"]).median()), "fde_m": float(torch.cat(a["fde"]).median()),
                "goal_end_err_m": float(torch.cat(a["goal"]).median()),
                "feasible_rows": int(act.sum()),
                "viol_rate": float(viol[act].float().mean()) if act.any() else None,
                "viol_depth_m_median_of_violators": float(depth[viol].median()) if viol.any() else 0.0,
                "min_clear_m_median_feasible": float(torch.cat(a["minclr"])[act].median()) if act.any() else None}
        out[split] = rec
        if args.dump and split == "syn":
            arr = {k: torch.cat(v).numpy() for k, v in feat.items() if v}
            for name, a in acc.items():
                for k_ in ("ade", "fde", "goal", "viol", "depth", "minclr"):
                    arr[f"{name}__{k_}"] = torch.cat(a[k_]).float().numpy()
                arr[f"{name}__x0"] = torch.cat(x0row[name]).numpy()
            np.savez(args.dump, **arr)
            print("[DIAG] dump ->", args.dump, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
