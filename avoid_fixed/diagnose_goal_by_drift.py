"""Per-window rollout endpoint error of one checkpoint, with convention-free drift features.

Run once per checkpoint, each in its own sign convention (AVOID_FIXED_STATE_SIGNS is read at import):
    AVOID_FIXED_STATE_SIGNS=legacy_mirrored python -m avoid_fixed.diagnose_goal_by_drift --checkpoint A.pt --out a.npz ...
    python -m avoid_fixed.diagnose_goal_by_drift --checkpoint B.pt --out b.npz ...
    python -m avoid_fixed.diagnose_goal_by_drift --compare a.npz b.npz

Windows: the same held-out labelled windows as train_rl --eval-categories (file-level holdout, rng(0)
cap per category). Rollouts: DPM-Solver, G samples per window, temperature 0.5, 8 steps, with the
initial noise seeded per batch, so both checkpoints see identical noise (a paired comparison).
Drift features come from positions and heading only (the heading channel is not affected by the
sway / yaw-rate sign convention), so they are identical in both runs.
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

os.environ.setdefault("TRAIN_RL_LIVE_LOG", os.path.join("/tmp", f"diag_goal_drift_{os.getpid()}.log"))

CATS_DEFAULT = "clean_detour,detour_expert_violates,open"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run(args):
    from .checkpoint_contract import STATE_SIGNS, validate_checkpoint
    from .preparedataset import AISScenarioDataset, variable_size_collate
    from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
    from .utils import ZScoreNormalizer, clamp_normalized_goal, normalize_xy, normalized_velocity_to_physical_waypoints
    from .train_rl import _load_label_pools

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint(ck, allow_legacy=False)        # refuses a convention mismatch
    map_mode = ck.get("map_mode") or "ring"
    ds = AISScenarioDataset(scenario_dir=args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10,
                            max_polylines=20, map_mode=map_mode)
    _, eval_pools, _ = _load_label_pools(args.labels, ds, args.holdout_frac)
    parts, cat_of = [], {}
    for c in args.categories.split(","):
        pool = eval_pools[c]
        if args.max_per_category > 0 and pool.size > args.max_per_category:
            pool = np.random.default_rng(0).choice(pool, size=args.max_per_category, replace=False)
        parts.append(pool)
        for i in pool:
            cat_of[int(i)] = c
    subset = np.sort(np.concatenate(parts))
    print(f"signs={STATE_SIGNS} checkpoint={args.checkpoint} epoch={ck.get('epoch')} map={map_mode} "
          f"ema={args.ema} windows={subset.size} G={args.samples}", flush=True)

    config = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15, dim_action=4,
                         dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    model = DpVlaModel(config)
    model.load_state_dict(ck["ema"]["shadow"] if args.ema else ck["model"], strict=True)
    model.eval()
    sn = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0], std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5])
    mn = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0])
    ac = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    sde = DiffusionSDE(sde=NoiseScheduleVP(schedule="discrete", betas=torch.clip(1.0 - ac[1:] / ac[:-1], 1e-4, 0.9999)),
                       time_sampler=TimeSampler(sample_method="uniform", eps=1e-3), sample_order=2,
                       sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)

    loader = DataLoader(Subset(ds, subset.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=variable_size_collate)
    G = args.samples
    rec = {k: [] for k in ("idx", "err", "expert_err", "goal_m", "drift_med_deg", "drift_max_deg", "turn_deg",
                           "speed", "oracle_gap_m")}
    done, t0 = 0, time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            B = batch["ego_target"].shape[0]
            tgt = batch["ego_target"].float()
            goal = batch["local_goal"].float()
            dt = batch["dt"].float()
            eh = sn.normalize(batch["ego_history"].float())
            ag = sn.normalize(batch["agents_history"].float())
            ml = mn.normalize(batch["map_lines"].float())
            gn = clamp_normalized_goal(normalize_xy(goal, sn), max_norm=4.5)
            enc = model.fallback_encoder(eh, ag, ml, batch["agent_mask"], batch["map_mask"], goal=gn,
                                         map_point_mask=batch["map_point_mask"])
            prop = torch.cat([eh[:, -1, :], torch.zeros(B, config.dim_y - eh.shape[-1])], -1)
            torch.manual_seed(args.seed * 100003 + bi)        # identical initial noise for both checkpoints
            acts = model.generate(diffusion_sde=sde, encoder_hidden_states=enc.last_hidden_state.repeat_interleave(G, 0),
                                  proprio=prop.repeat_interleave(G, 0),
                                  attention_mask=enc.attention_mask.repeat_interleave(G, 0),
                                  steps=args.steps, sample_temperature=args.temperature)
            pos = normalized_velocity_to_physical_waypoints(acts, sn, dt.repeat_interleave(G), detach_window_size=3)
            err = (pos[:, -1] - goal.repeat_interleave(G, 0)).norm(dim=-1).reshape(B, G)
            # convention-free features from positions + heading (relative heading channel)
            xy = torch.cat([torch.zeros(B, 1, 2), tgt[:, :, :2]], 1)
            dp = xy[:, 1:] - xy[:, :-1]
            cog = torch.atan2(dp[..., 1], dp[..., 0])
            hd = tgt[:, :, 4]
            moving = dp.norm(dim=-1) > 2.0
            drift = torch.rad2deg(wrap(cog - hd).abs()).masked_fill(~moving, float("nan"))
            oracle = normalized_velocity_to_physical_waypoints(sn.normalize(tgt)[:, :, 2:6], sn, dt, detach_window_size=3)
            rec["idx"] += subset[done:done + B].tolist()
            rec["err"] += err.tolist()
            rec["expert_err"] += (tgt[:, -1, :2] - goal).norm(dim=-1).tolist()
            rec["goal_m"] += goal.norm(dim=-1).tolist()
            rec["drift_med_deg"] += torch.nanmedian(drift, dim=1).values.nan_to_num(0.0).tolist()
            rec["drift_max_deg"] += torch.nan_to_num(drift, nan=0.0).max(dim=1).values.tolist()
            rec["turn_deg"] += torch.rad2deg(wrap(hd[:, -1]).abs()).tolist()
            rec["speed"] += (dp.norm(dim=-1) / dt[:, None]).median(dim=1).values.tolist()
            rec["oracle_gap_m"] += (oracle - tgt[:, :, :2]).norm(dim=-1).max(dim=1).values.tolist()
            done += B
            if bi % 10 == 0:
                print(f"  {done}/{subset.size} {time.time() - t0:.0f}s", flush=True)
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["category"] = np.asarray([cat_of[int(i)] for i in out["idx"]])
    out["signs"] = np.asarray(STATE_SIGNS)
    np.savez(args.out, **out)
    print(f"wrote {args.out}: mean endpoint err {out['err'].mean():.1f} m, reached(<=50m) {(out['err'] <= 50).mean():.3f}")


def compare(a_path, b_path, n_boot=2000):
    A, B = np.load(a_path), np.load(b_path)
    assert np.array_equal(A["idx"], B["idx"]), "different windows"
    la, lb = str(A["signs"]), str(B["signs"])
    print(f"A={a_path} ({la})   B={b_path} ({lb})   windows={len(A['idx'])}")
    rng = np.random.default_rng(0)

    def stat(mask, name):
        if mask.sum() < 20:
            return
        ea, eb = A["err"][mask], B["err"][mask]
        ma, mb = ea.mean(1), eb.mean(1)                     # per-window mean over G samples
        ra, rb = (ea <= 50).mean(1), (eb <= 50).mean(1)
        d = mb - ma
        boots = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        dr = rb - ra
        bootr = [dr[rng.integers(0, dr.size, dr.size)].mean() for _ in range(n_boot)]
        rlo, rhi = np.percentile(bootr, [2.5, 97.5])
        print(f"  {name:34s} n={mask.sum():5d}  err A {ma.mean():6.1f}  B {mb.mean():6.1f}  dB-A {d.mean():+6.1f} "
              f"[{lo:+5.1f},{hi:+5.1f}] m | reached A {ra.mean():.3f} B {rb.mean():.3f} d {dr.mean():+.3f} "
              f"[{rlo:+.3f},{rhi:+.3f}] | B better in {(d < 0).mean():.2f}")

    print("\n=== by category")
    for c in np.unique(A["category"]):
        stat(A["category"] == c, c)
    stat(np.ones(len(A["idx"]), bool), "ALL")
    dm = A["drift_med_deg"]
    print("\n=== by median drift |COG_track - heading| (convention-free)")
    for lo_, hi_ in ((0, 1), (1, 2), (2, 5), (5, 10), (10, 30), (30, 181)):
        stat((dm >= lo_) & (dm < hi_), f"drift {lo_}-{hi_} deg")
    print("\n=== by heading change over the horizon")
    for lo_, hi_ in ((0, 5), (5, 20), (20, 60), (60, 181)):
        stat((A["turn_deg"] >= lo_) & (A["turn_deg"] < hi_), f"turn {lo_}-{hi_} deg")
    print("\n=== by goal distance")
    for lo_, hi_ in ((0, 300), (300, 450), (450, 800), (800, 1e9)):
        stat((A["goal_m"] >= lo_) & (A["goal_m"] < hi_), f"goal {lo_:.0f}-{hi_:.0f} m")
    print("\n=== by target self-consistency in each run's own convention (oracle gap)")
    for lo_, hi_ in ((0, 20), (20, 50), (50, 100), (100, 1e9)):
        stat((A["oracle_gap_m"] >= lo_) & (A["oracle_gap_m"] < hi_), f"A-convention gap {lo_:.0f}-{hi_:.0f} m")
    print(f"\n  oracle gap median: A ({la}) {np.median(A['oracle_gap_m']):.1f} m, B ({lb}) {np.median(B['oracle_gap_m']):.1f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--checkpoint")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--scenario-dir")
    ap.add_argument("--labels")
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--categories", default=CATS_DEFAULT)
    ap.add_argument("--max-per-category", type=int, default=1500)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
