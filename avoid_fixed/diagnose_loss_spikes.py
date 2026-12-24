"""Find the training windows behind train_goal's rare huge step losses.

Reproduces train_goal's per-sample loss (x0 MSE over [vx, vy, rel_heading, yaw_rate] + 0.1 waypoint
+ 1.0 goal, all in train_goal's normalisation) on random windows with a trained checkpoint, splits it
by term / channel, and reports which data properties the worst windows share.  It also computes an
"oracle" loss with prediction == target: a non-zero oracle waypoint/goal loss means the expert's
velocities do not integrate to its positions, i.e. an irreducible data error.

    python -m avoid_fixed.diagnose_loss_spikes --scenario-dir ... --checkpoint ... --n 6000
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .preparedataset import AISScenarioDataset, variable_size_collate
from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
from .utils import ZScoreNormalizer, clamp_normalized_goal, normalize_xy, normalized_velocity_to_physical_waypoints

CH = ("vx", "vy", "heading", "yaw_rate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--repeats", type=int, default=4, help="noise/time draws per window")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map-mode", default="local_tiles")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default=None, help="write per-window records as .npz")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ds = AISScenarioDataset(scenario_dir=args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10,
                            max_polylines=20, map_mode=args.map_mode, expert_clear_check=True,
                            expert_clear_margin_m=25.0)
    idx = rng.choice(len(ds), size=min(args.n, len(ds)), replace=False)
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=variable_size_collate)

    config = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15,
                         dim_action=4, dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    model = DpVlaModel(config)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    print(f"checkpoint epoch={ck.get('epoch')} map_mode={ck.get('map_mode')} windows={len(idx)} repeats={args.repeats}")

    sn = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0], std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5])
    mn = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0])
    ac = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = torch.clip(1.0 - ac[1:] / ac[:-1], 0.0001, 0.9999)
    sde = DiffusionSDE(sde=NoiseScheduleVP(schedule="discrete", betas=betas),
                       time_sampler=TimeSampler(sample_method="uniform", eps=1e-3), sample_order=2,
                       sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)

    rec = {k: [] for k in ("loss", "vel", "wpt", "goal", "t", "ch_vx", "ch_vy", "ch_heading", "ch_yaw_rate",
                           "oracle_wpt", "oracle_goal", "goal_m", "path_m", "max_step_m", "max_speed_pos",
                           "max_speed_vel", "max_abs_heading", "max_abs_yaw", "max_z", "dt", "len_m",
                           "expert_clear", "hist_jump_m", "pos_vel_gap_m", "ds_idx")}
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            B = batch["ego_target"].shape[0]
            tgt = batch["ego_target"].float()
            wpt = tgt[:, :, :2]
            goal = batch["local_goal"].float()
            dt = batch["dt"].float()
            L = batch["ego_length"].float()
            hist = batch["ego_history"].float()
            clear = batch["expert_clear"].float() if "expert_clear" in batch else torch.ones(B)

            # data-only stats
            steps = torch.cat([wpt[:, :1], wpt[:, 1:] - wpt[:, :-1]], 1).norm(dim=-1)        # [B,T]
            spd_vel = tgt[:, :, 2:4].norm(dim=-1)
            oracle = normalized_velocity_to_physical_waypoints(sn.normalize(tgt)[:, :, 2:6], sn, dt, detach_window_size=3)
            ow = ((oracle - wpt) / 100.0).square().mean(dim=(-1, -2))
            og = ((oracle[:, -1] - goal) / 100.0).square().mean(dim=-1)
            hsteps = (hist[:, 1:, :2] - hist[:, :-1, :2]).norm(dim=-1)
            zt = sn.normalize(tgt)[:, :, 2:6]

            # model losses, R draws of (t, noise)
            R = args.repeats
            rep = lambda x: x.repeat_interleave(R, 0)
            eh, tf, ag = sn.normalize(hist), sn.normalize(tgt), sn.normalize(batch["agents_history"].float())
            ml = mn.normalize(batch["map_lines"].float())
            gn = clamp_normalized_goal(normalize_xy(goal, sn), max_norm=4.5)
            acts = rep(tf[:, :, 2:6])
            xn, tc, td = sde.sample(acts)
            tt = sde.model_input_time(tc)
            prop = torch.cat([eh[:, -1, :], torch.zeros(B, config.dim_y - eh.shape[-1])], -1)
            enc = model.fallback_encoder(rep(eh), rep(ag), rep(ml), rep(batch["agent_mask"]), rep(batch["map_mask"]),
                                         goal=rep(gn), map_point_mask=rep(batch["map_point_mask"]))
            out = model(action_with_noise=xn, time=tt, proprio=rep(prop), encoder_hidden_states=enc.last_hidden_state,
                        attention_mask=enc.attention_mask)
            pred = out.prediction.float()
            sq = (pred - td["x_start"].float()).square()                       # [BR,T,4]
            per_ch = sq.mean(dim=1)                                            # [BR,4]
            vel = sq.mean(dim=(-1, -2))
            pw = normalized_velocity_to_physical_waypoints(pred, sn, rep(dt), detach_window_size=3)
            lw = ((pw - rep(wpt)) / 100.0).square().mean(dim=(-1, -2))
            lg = ((pw[:, -1] - rep(goal)) / 100.0).square().mean(dim=-1)
            tot = vel + 0.1 * lw + lg

            def worst(x):           # keep the worst draw per window (that is what makes a spike)
                return x.reshape(B, R, *x.shape[1:])
            k = worst(tot).argmax(1)
            ar = torch.arange(B)
            rec["loss"] += worst(tot)[ar, k].tolist()
            rec["vel"] += worst(vel)[ar, k].tolist()
            rec["wpt"] += worst(lw)[ar, k].tolist()
            rec["goal"] += worst(lg)[ar, k].tolist()
            rec["t"] += worst(tc.reshape(-1).float())[ar, k].tolist()
            pc = worst(per_ch)[ar, k]
            for j, c in enumerate(CH):
                rec[f"ch_{c}"] += pc[:, j].tolist()
            rec["oracle_wpt"] += ow.tolist()
            rec["oracle_goal"] += og.tolist()
            rec["goal_m"] += goal.norm(dim=-1).tolist()
            rec["path_m"] += steps.sum(1).tolist()
            rec["max_step_m"] += steps.max(1).values.tolist()
            rec["max_speed_pos"] += (steps.max(1).values / dt).tolist()
            rec["max_speed_vel"] += spd_vel.max(1).values.tolist()
            rec["max_abs_heading"] += tgt[:, :, 4].abs().max(1).values.tolist()
            rec["max_abs_yaw"] += tgt[:, :, 5].abs().max(1).values.tolist()
            rec["max_z"] += zt.abs().flatten(1).max(1).values.tolist()
            rec["dt"] += dt.tolist()
            rec["len_m"] += L.tolist()
            rec["expert_clear"] += clear.tolist()
            rec["hist_jump_m"] += hsteps.max(1).values.tolist()
            rec["pos_vel_gap_m"] += (oracle - wpt).norm(dim=-1).max(1).values.tolist()
            rec["ds_idx"] += idx[done:done + B].tolist()
            done += B
            if bi % 20 == 0:
                print(f"  {done}/{len(idx)} windows  {time.time() - t0:.0f}s", flush=True)

    r = {k: np.asarray(v, dtype=np.float64) for k, v in rec.items()}
    loss = r["loss"]
    w = r["expert_clear"] > 0.5
    print(f"\n=== per-window worst-of-{args.repeats} loss (train_goal weighting), {len(loss)} windows, "
          f"{w.mean():.3f} expert-clear (only those are trained on)")
    for name, m in (("all", np.ones_like(w)), ("clear", w)):
        q = np.percentile(loss[m], [50, 90, 99, 99.9, 100])
        print(f"  {name:5s} p50={q[0]:.3f} p90={q[1]:.3f} p99={q[2]:.2f} p99.9={q[3]:.1f} max={q[4]:.1f}")
    for th in (5, 20, 100):
        print(f"  windows with loss>{th}: {(loss[w] > th).sum()} ({(loss[w] > th).mean() * 100:.2f}% of clear)")
    share = {k: r[k][w].sum() / max(1e-9, (r['vel'][w] + 0.1 * r['wpt'][w] + r['goal'][w]).sum())
             for k in ("vel", "goal")}
    share["wpt"] = 0.1 * r["wpt"][w].sum() / max(1e-9, (r['vel'][w] + 0.1 * r['wpt'][w] + r['goal'][w]).sum())
    print("  loss share overall: " + " ".join(f"{k}={v:.2f}" for k, v in share.items()))
    hi = w & (loss > np.percentile(loss[w], 99))
    lo = w & (loss <= np.percentile(loss[w], 50))
    print(f"\n=== top 1% (n={hi.sum()}) vs bottom 50% (n={lo.sum()}) of clear windows: medians")
    for k in ("vel", "wpt", "goal", "ch_vx", "ch_vy", "ch_heading", "ch_yaw_rate", "t", "oracle_wpt", "oracle_goal",
              "goal_m", "path_m", "max_step_m", "max_speed_pos", "max_speed_vel", "max_abs_heading", "max_abs_yaw",
              "max_z", "dt", "len_m", "hist_jump_m", "pos_vel_gap_m"):
        print(f"  {k:16s} top={np.median(r[k][hi]):10.3f}  bottom={np.median(r[k][lo]):10.3f}")
    tops = w & (loss > 5)
    if tops.any():
        num = r["vel"][tops] + 0.1 * r["wpt"][tops] + r["goal"][tops]
        print(f"\n=== spike windows (loss>5, n={tops.sum()}): term share  vel={r['vel'][tops].sum() / num.sum():.2f} "
              f"wpt={0.1 * r['wpt'][tops].sum() / num.sum():.2f} goal={r['goal'][tops].sum() / num.sum():.2f}; "
              f"vel by channel: " + " ".join(f"{c}={r['ch_' + c][tops].sum() / max(1e-9, 4 * r['vel'][tops].sum()):.2f}" for c in CH))
        cond = {
            "oracle_goal>0.25 (velocities miss own endpoint by >50 m)": r["oracle_goal"] > 0.25,
            "max_speed_pos>15 m/s (position jump)": r["max_speed_pos"] > 15,
            "max_abs_heading>0.5 rad": r["max_abs_heading"] > 0.5,
            "max_abs_heading>2.5 rad (near reversal / heading flip)": r["max_abs_heading"] > 2.5,
            "max_abs_yaw>0.1 rad/s": r["max_abs_yaw"] > 0.1,
            "max_z>20 (normalised target channel)": r["max_z"] > 20,
            "goal_m>1500": r["goal_m"] > 1500,
            "hist_jump_m>200": r["hist_jump_m"] > 200,
            "t>0.8 (high noise)": r["t"] > 0.8,
        }
        print("  condition                                             spikes   all-clear  lift")
        for name, c in cond.items():
            a, b = c[tops].mean(), c[w].mean()
            print(f"  {name:54s} {a:6.3f}   {b:8.4f}  {a / max(b, 1e-9):6.1f}x")
    order = np.argsort(-np.where(w, loss, -1))[: args.top]
    print(f"\n=== top {args.top} clear windows")
    hdr = ("loss", "vel", "wpt", "goal", "ch_heading", "ch_yaw_rate", "t", "oracle_goal", "goal_m", "max_speed_pos",
           "max_speed_vel", "max_abs_heading", "max_abs_yaw", "hist_jump_m", "dt")
    print("  " + " ".join(f"{h[:11]:>11s}" for h in hdr) + "  file:start_frame")
    for i in order:
        m = ds.index_map[int(r["ds_idx"][i])]
        print("  " + " ".join(f"{r[h][i]:11.3f}" for h in hdr)
              + f"  {os.path.basename(str(m['file_path']))}:{m['start_frame']}:ego{m['ego_id']}")
    if args.out:
        np.savez(args.out, **r)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
