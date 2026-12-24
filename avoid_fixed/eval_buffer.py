"""Open-loop evaluation under the 4L buffer rule (buffer_rule.py) on eval hold-out scenes.

For each scene (eval hold-out files only, crc32 30 % rule) and each checkpoint: G sampled 15-step paths
(DPM-Solver, temperature T).  Distances use ALL land within the 3 km raster (not only what the encoder sees).

Per scene, strata (from the expert window and the straight line to the goal):
  infeasible   start inside the 2L zone (tier 0) -> no buffer requirement, only hard contact is reported
  phantom      the recorded track's centreline crosses land polygons (map error; excluded from the others)
  open         straight line anchor -> goal satisfies the tier buffer
  detour       straight line violates it (the ship must bend away from land)
Metrics (per stratum, over scenes x samples):
  viol         any path point closer than B_tier to land, measured from the hull edge (d - L~/2 < B)
  contact      hull touches land (d - L~/2 < 0)
  goal_err_m   endpoint distance to the window's goal; reached = goal_err < max(50 m, 10 % of goal distance)
  safe_reached = not viol and reached
  min_clear_m  median over paths of min_p (d - L~/2)
The expert's own viol/contact rates are reported as the reference row.

    python -m avoid_fixed.eval_buffer --scenario-dir DIR --labels LABELS.npz \\
        --models "base=runs/base_tiles/weights/checkpoint_epoch_100.pt;v2_e10=.../checkpoint_epoch_10.pt" --out OUT.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .preparedataset import AISScenarioDataset, variable_size_collate
from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler, state_dict_has_land
from .model import state_dict_has_ego_size, ego_size_features
from .utils import ZScoreNormalizer, clamp_normalized_goal, normalize_xy, normalized_velocity_to_physical_waypoints
from .buffer_rule import (K_CONF, K_OPEN, K_PORT, corridor_required, effective_length, hull_radius, required_buffer,
                          sample_clearance, tier_buffer,
                          tier_from_start_clearance)
from .train_midtrain_v2 import TAG_SYN, bake_tag, path_points
from . import guidance


def holdout(path, frac=0.3):
    return (zlib.crc32(os.path.basename(str(path)).encode("utf-8")) % 10000) < int(round(frac * 10000))


def load_model(path, which, device):
    """Standard checkpoints (base, RL, mid-training snapshots) load as-is.  A mid-training v2 RESUME file
    (runs/<name>/weights/v2_epoch_*.pt) still holds the training-only ``source_tag_embed``; it is folded into the
    goal projection bias with the syn tag, exactly as train_midtrain_v2.standard_ckpt exports the snapshots, so both
    files give identical weights.  (Dropping the key instead would silently evaluate a different model.)
    with_encoder=False is correct for every avoid_fixed checkpoint: map tiles go through the fallback encoder."""
    cfg = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15, dim_action=4,
                      dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    m = DpVlaModel(cfg).to(device)
    ck = torch.load(path, map_location=device)
    sd = dict(ck["model"])
    if which == "ema" and isinstance(ck.get("ema"), dict) and "shadow" in ck["ema"]:
        sd.update(ck["ema"]["shadow"])
    if "source_tag_embed.weight" in sd:
        sd = bake_tag(sd, sd["source_tag_embed.weight"][TAG_SYN])
        print(f"[load] {os.path.basename(path)}: mid-training resume file, syn source tag baked "
              f"(same weights as its *_snapshots export)", flush=True)
    if state_dict_has_land(sd):
        m.add_land_map()                                   # clearance-map checkpoint (2026-12-20)
        # 2026-12-23 (perception audit P8): the branch's INPUT is the raster it was trained on (train_midtrain_v2
        # --sdf-visible, land within 2 km); the scoring raster (clear_sdf, visible None) keeps all land.
        targs = ck.get("midtrain_v2") if isinstance(ck.get("midtrain_v2"), dict) else ck.get("args")
        m.land_visible_m = float((targs or {}).get("sdf_visible") or 2000.0)
        print(f"[load] {os.path.basename(path)}: clearance-map encoder, input raster = land within "
              f"{m.land_visible_m:.0f} m (as in training); scoring raster = all land", flush=True)
    if state_dict_has_ego_size(sd):
        m.add_ego_size()                                   # own-ship size input (2026-12-23)
    m.load_state_dict(sd, strict=True)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--labels", default=None, help="scene_labels npz (only used to oversample near-coast scenes)")
    ap.add_argument("--models", default="", help="name=path;name=path (may be empty with --screen-out)")
    ap.add_argument("--screen-out", default=None,
                    help="screening only (no models): save the dataset indices per stratum (npz) for --scene-list")
    ap.add_argument("--scene-list", default=None,
                    help="npz from --screen-out: evaluate exactly its --scene-key indices instead of random scenes")
    ap.add_argument("--scene-key", default="detour_goal_ok")
    ap.add_argument("--screen-all-holdout", action="store_true",
                    help="with --screen-out: screen EVERY eval-hold-out window (not only the labelled subset)")
    ap.add_argument("--rule", choices=("v5", "v4"), default="v5",
                    help="v5 (user decision 2026-12-13): tiers 4 / 2 / confined 1 and the approach corridor for goals "
                         "inside the buffer; v4: tiers 4 / 2 only, no corridor (numbers reported before 2026-12-13)")
    ap.add_argument("--dump-rows", default=None, help="npz with per-scene features + per-sample results")
    ap.add_argument("--screen-split", choices=("holdout", "train", "all"), default="holdout",
                    help="with --screen-all-holdout: which files to screen (train = the files training may use)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--weights", choices=("ema", "model"), default="ema")
    ap.add_argument("--n-scenes", type=int, default=3000)
    ap.add_argument("--coastal-share", type=float, default=0.67, help="share of scenes drawn from non-open labels")
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--guide", default="0.3x8g0.5", help="sampling-time land guidance spec (guidance.py), applied to every "
                    "model; '0' = unguided (pre-2026-12-15 behaviour).  Default chosen on select_v5, confirmed on the "
                    "held-out test set (safe_reach 27.6%% -> 79.6%%)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sdf-cell", type=float, default=25.0)
    ap.add_argument("--sdf-half", type=float, default=3000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = AISScenarioDataset(args.scenario_dir, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                            map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                            clearance_raster={"cell_size_m": args.sdf_cell, "half_extent_m": args.sdf_half,
                                              "visible_radius_m": None})
    rng = np.random.default_rng(args.seed)
    if args.screen_all_holdout:                       # full screening: the scene labels are not needed
        pick = np.zeros(0, np.int64)
    else:
        lab = np.load(args.labels, allow_pickle=True)
        if int(lab["dataset_len"]) != len(ds):
            raise SystemExit(f"labels were made for {int(lab['dataset_len'])} windows, dataset has {len(ds)}")
        idx, cat = lab["index"], lab["category"]
        hold = np.array([holdout(ds.index_map[i]["file_path"]) for i in idx], bool)
        n_coast = int(round(args.n_scenes * args.coastal_share))
        coast = idx[hold & (cat != 0)]
        opn = idx[hold & (cat == 0)]
        pick = np.concatenate([rng.choice(coast, size=min(n_coast, coast.size), replace=False),
                               rng.choice(opn, size=min(args.n_scenes - n_coast, opn.size), replace=False)])
    if args.screen_all_holdout:
        allh = np.array([i for i, e in enumerate(ds.index_map)
                         if args.screen_split == "all" or holdout(e["file_path"]) == (args.screen_split == "holdout")],
                        dtype=np.int64)
        pick = allh[args.shard::args.num_shards]
        print(f"[SCREEN] {args.screen_split} windows {allh.size}, shard {args.shard}/{args.num_shards}: {pick.size}",
              flush=True)
    if args.scene_list:
        lists = [np.load(f)[args.scene_key] for f in sorted(glob.glob(args.scene_list))]
        pick = np.unique(np.concatenate(lists).astype(np.int64)) if lists else np.zeros(0, np.int64)
        print(f"[EVAL] scene list {args.scene_list} ({len(lists)} files): {pick.size} '{args.scene_key}' scenes", flush=True)
        if args.n_scenes and pick.size > args.n_scenes:
            pick = np.sort(rng.choice(pick, size=args.n_scenes, replace=False))
    order = np.sort(pick)
    screened = {k: [] for k in ("open", "detour_goal_ok", "detour_goal_in_buffer", "phantom", "infeasible")}
    sfeat = {k: [] for k in ("id", "L", "tier", "B", "start_margin", "goal_margin", "straight_clear", "expert_clear",
                             "goal_dist", "speed", "code")}
    CODES = {"open": 0, "detour_goal_ok": 1, "detour_goal_in_buffer": 2, "phantom": 3, "infeasible": 4}
    dump = {"scene": [], "L": [], "tier": [], "B": [], "start_margin": [], "goal_margin": [], "straight_clear": [],
            "expert_clear": [], "goal_dist": [], "speed": []}
    dump_m = {}
    loader = DataLoader(Subset(ds, order.tolist()), batch_size=args.batch, num_workers=args.workers,
                        collate_fn=variable_size_collate)

    state_norm = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
                                  std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5]).to(device)
    map_norm = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
    ac = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    sde = NoiseScheduleVP(schedule="discrete", betas=torch.clip(1.0 - ac[1:] / ac[:-1], 0.0001, 0.9999))
    dsde = DiffusionSDE(sde=sde, time_sampler=TimeSampler(sample_method="uniform", eps=1e-3), sample_order=2,
                        sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)
    models = {}
    for item in filter(None, args.models.split(";")):
        name, path = item.split("=", 1)
        models[name] = load_model(os.path.expanduser(path), args.weights, device)
    vis = {m.land_visible_m for m in models.values() if m.has_land_map}
    if len(vis) > 1:
        raise ValueError(f"land-map models trained with different visible radii {sorted(vis)}: evaluate them separately")
    if vis:                     # set before the loader's workers start (they copy the dataset at the first batch)
        ds.land_input_raster = {"cell_size_m": args.sdf_cell, "half_extent_m": args.sdf_half,
                                "visible_radius_m": vis.pop()}

    G = args.G
    rows = {name: [] for name in list(models) + ["expert"]}
    t0 = time.time()
    with torch.no_grad():
        for bi, b in enumerate(loader):
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            B = b["ego_target"].shape[0]
            L = effective_length(b["ego_length"].float())
            r = hull_radius(L)
            sdf = b["clear_sdf"].float()
            d0 = sample_clearance(sdf, torch.zeros(B, 1, 2, device=device), args.sdf_half, args.sdf_cell)[:, 0]
            tier = tier_from_start_clearance(d0, L)
            if args.rule == "v4":
                tier = torch.where(tier < K_PORT, torch.zeros_like(tier), tier)
            Bt = tier_buffer(L, tier)
            goal = b["local_goal"].float()
            expert = b["ego_target"][:, :, :2].float()
            g_clr = sample_clearance(sdf, goal[:, None], args.sdf_half, args.sdf_cell)[:, 0] - r
            corr_gc = g_clr if args.rule == "v5" else torch.full_like(g_clr, float("inf"))

            def clear_of(wpt, rep):
                d = sample_clearance(sdf.repeat_interleave(rep, 0), path_points(wpt, 4), args.sdf_half, args.sdf_cell)
                return (d - r.repeat_interleave(rep)[:, None]).amin(dim=1)

            def rule_margin(wpt, rep):
                """min over the path of (clearance - required clearance); >= 0 <=> compliant (corridor in v5)."""
                pts = path_points(wpt, 4)
                d = sample_clearance(sdf.repeat_interleave(rep, 0), pts, args.sdf_half, args.sdf_cell)
                req = corridor_required((pts - goal.repeat_interleave(rep, 0)[:, None]).norm(dim=-1),
                                        Bt.repeat_interleave(rep)[:, None], corr_gc.repeat_interleave(rep)[:, None])
                return (d - r.repeat_interleave(rep)[:, None] - req).amin(dim=1)

            straight = torch.linspace(0, 1, 16, device=device)[1:, None] * goal[:, None]
            c_straight = clear_of(straight, 1)
            c_exp_centre = sample_clearance(sdf, path_points(expert, 4), args.sdf_half, args.sdf_cell).amin(dim=1)
            stratum = np.where(tier.cpu().numpy() == 0, "infeasible",
                               np.where(c_exp_centre.cpu().numpy() < 0, "phantom",
                                        np.where((c_straight >= Bt).cpu().numpy(), "open", "detour")))
            gdist = goal.norm(dim=-1)
            # is the goal point itself outside the buffer?  If not, "safe and reached" is impossible by construction
            goal_ok = ((sample_clearance(sdf, goal[:, None], args.sdf_half, args.sdf_cell)[:, 0] - r) >= Bt).cpu().numpy()
            if args.screen_out:
                ids = order[bi * args.batch: bi * args.batch + B]
                for k in range(B):
                    key = (stratum[k] if stratum[k] != "detour" else
                           ("detour_goal_ok" if goal_ok[k] else "detour_goal_in_buffer"))
                    screened[key].append(int(ids[k]))
                    sfeat["code"].append(CODES[key])
                ex_c = clear_of(expert, 1)
                g_c = sample_clearance(sdf, goal[:, None], args.sdf_half, args.sdf_cell)[:, 0] - r
                for key_, val_ in (("id", torch.as_tensor(ids)), ("L", L), ("tier", tier), ("B", Bt),
                                   ("start_margin", d0 - r - Bt), ("goal_margin", g_c - Bt),
                                   ("straight_clear", c_straight), ("expert_clear", ex_c), ("goal_dist", gdist),
                                   ("speed", gdist / (15.0 * b["dt"].float()))):
                    sfeat[key_].append(np.asarray(val_.cpu() if torch.is_tensor(val_) else val_, dtype=np.float32))
                if bi % 20 == 0:
                    print(f"[SCREEN] {(bi + 1) * args.batch}/{len(order)} " +
                          " ".join(f"{k}={len(v)}" for k, v in screened.items()), flush=True)
                continue

            if args.dump_rows:
                gclr = sample_clearance(sdf, goal[:, None], args.sdf_half, args.sdf_cell)[:, 0] - r
                for key, val in (("scene", order[bi * args.batch: bi * args.batch + B]), ("L", L), ("tier", tier),
                                 ("B", Bt), ("start_margin", d0 - r - Bt), ("goal_margin", gclr - Bt),
                                 ("straight_clear", c_straight), ("expert_clear", clear_of(expert, 1)),
                                 ("goal_dist", gdist), ("speed", gdist / (15.0 * b["dt"].float()))):
                    dump[key].append(np.asarray(val.cpu() if torch.is_tensor(val) else val, dtype=np.float64))

            def record(name, wpt, rep):
                c = clear_of(wpt, rep)
                err = (wpt[:, -1] - goal.repeat_interleave(rep, 0)).norm(dim=-1)
                reach = err < torch.clamp(0.1 * gdist.repeat_interleave(rep), min=50.0)
                viol = rule_margin(wpt, rep) < 0
                if args.dump_rows:
                    dm = dump_m.setdefault(name, {"viol": [], "reach": [], "clear": [], "err": []})
                    for key, val in (("viol", viol), ("reach", reach), ("clear", c), ("err", err)):
                        dm[key].append(val.float().reshape(-1, rep).cpu().numpy())
                st = np.repeat(stratum, rep)
                gok = np.repeat(goal_ok, rep)
                for k in range(c.shape[0]):
                    rows[name].append((st[k], bool(viol[k]), bool(c[k] < 0), float(err[k]), bool(reach[k]),
                                       float(c[k]), bool(gok[k])))

            record("expert", expert, 1)
            ego_hist = state_norm.normalize(b["ego_history"])
            agents = state_norm.normalize(b["agents_history"])
            mlines = map_norm.normalize(b["map_lines"])
            g_n = clamp_normalized_goal(normalize_xy(b["local_goal"], state_norm), max_norm=4.5)
            proprio = torch.cat([ego_hist[:, -1, :], torch.zeros((B, max(0, 12 - ego_hist.shape[-1])), device=device)],
                                dim=-1)[:, :12]
            spec = guidance.parse_spec(args.guide)
            n = max(1, spec.best_of)
            K = G * n                                               # candidates per scene (best-of-N keeps G)
            rp = lambda t: t.repeat_interleave(K, 0)
            sdf_K = rp(sdf)
            clr_K = lambda pts: sample_clearance(sdf_K, pts, args.sdf_half, args.sdf_cell)
            guide_fn = guidance.land_guide(spec, clr_K, rp(L), rp(tier), rp(goal), rp(corr_gc), rp(b["dt"].float()),
                                           state_norm, 4)
            for name, m in models.items():
                enc = m.fallback_encoder(ego_hist, agents, mlines, b["agent_mask"], b["map_mask"], goal=g_n,
                                         map_point_mask=b.get("map_point_mask"),
                                         land_sdf=b["land_in_sdf"].float() if m.has_land_map else None,
                                         ego_size=ego_size_features(b["ego_length"].float(), b["ego_width"].float())
                                         if m.has_ego_size else None)
                torch.manual_seed(args.seed * 1000 + bi)
                act = m.generate(diffusion_sde=dsde, encoder_hidden_states=enc.last_hidden_state.repeat_interleave(K, 0),
                                 proprio=proprio.repeat_interleave(K, 0),
                                 attention_mask=enc.attention_mask.repeat_interleave(K, 0), steps=args.steps,
                                 sample_temperature=args.temperature, x0_guide=guide_fn).float()
                wpt = normalized_velocity_to_physical_waypoints(act, state_norm, b["dt"].float().repeat_interleave(K),
                                                                detach_window_size=3)
                if n > 1:   # keep the best of each group of n -> G plans per scene
                    rg = lambda t: t.repeat_interleave(G, 0)
                    wpt = wpt[guidance.pick_best(wpt, n, clr_K, rg(L), rg(tier), rg(goal), rg(corr_gc), 4)]
                record(name, wpt, G)
            if bi % 10 == 0:
                print(f"{(bi + 1) * args.batch}/{len(pick)} scenes {time.time() - t0:.0f}s", flush=True)

    if args.screen_out:
        feats = {f"feat_{k}": (np.asarray(v, np.int8) if k == "code" else np.concatenate(v)) for k, v in sfeat.items() if v}
        np.savez(args.screen_out, **{k: np.asarray(v, np.int64) for k, v in screened.items()}, **feats)
        print("[SCREEN] saved", args.screen_out, {k: len(v) for k, v in screened.items()})
        return
    if args.dump_rows:
        out = {k: np.concatenate(v) for k, v in dump.items() if v}
        for name, dm in dump_m.items():
            for k, v in dm.items():
                out[f"{name}__{k}"] = np.concatenate(v)
        np.savez(args.dump_rows, **out)
        print("[EVAL] per-scene dump ->", args.dump_rows, flush=True)
    summary = {}
    for name, rs in rows.items():
        arr = np.array(rs, dtype=object)
        summary[name] = {}
        for s in ("open", "detour", "detour_goal_ok", "detour_goal_in_buffer", "phantom", "infeasible", "all_feasible"):
            if s == "all_feasible":
                sel = (arr[:, 0] != "infeasible") & (arr[:, 0] != "phantom")
            elif s.startswith("detour_goal"):
                sel = (arr[:, 0] == "detour") & (arr[:, 6].astype(bool) == (s == "detour_goal_ok"))
            else:
                sel = arr[:, 0] == s
            if not sel.any():
                continue
            a = arr[sel]
            viol, cont, err, reach, c = (a[:, k].astype(float) for k in range(1, 6))
            summary[name][s] = {"n": int(sel.sum()), "viol": float(viol.mean()), "contact": float(cont.mean()),
                                "goal_err_m": float(np.median(err)), "reached": float(reach.mean()),
                                "safe_reached": float(((1 - viol) * reach).mean()), "min_clear_m": float(np.median(c))}
    with open(args.out, "w") as fh:
        json.dump({"args": vars(args), "summary": summary}, fh, indent=1)
    cols = ("n", "viol", "contact", "goal_err_m", "reached", "safe_reached", "min_clear_m")
    for s in ("all_feasible", "open", "detour", "detour_goal_ok", "detour_goal_in_buffer", "phantom", "infeasible"):
        print(f"\n== {s}")
        print("| model | " + " | ".join(cols) + " |")
        for name in summary:
            if s in summary[name]:
                v = summary[name][s]
                print(f"| {name} | " + " | ".join(f"{v[c]:.3f}" if isinstance(v[c], float) else str(v[c]) for c in cols)
                      + " |")


if __name__ == "__main__":
    main()
