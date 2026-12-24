"""Mid-training v2: synthetic 4L-teacher supervision + KL-to-base on REAL scenes + absolute land barrier.

Objective (per batch; rows are real or synthetic windows drawn by MixedSampler):

  synthetic rows i (teacher label x0 = 4L-compliant A* path, tag s_i = syn, dropped to null w.p. p_drop):
      l_sup  = ||x0_hat - x0||^2 / 60  +  0.1 * sum_k ||P_hat_k - P_k||^2 / (15 * 100^2)  +  ||P_hat_15 - g||^2 / 100^2
  real rows j (label NEVER imitated; x0_j only builds the noisy input; tag s_j ~ {real, syn, null}):
      l_kl   = m_j * ||f_theta(x_t, t, c_j, s_j) - sg f_ref(x_t, t, c_j)||^2 / 60
               m_j = 0 where the frozen base's x0_hat breaks the buffer (do not anchor to unsafe behaviour)
  all rows with a feasible tier and a visible map:
      l_bar  = alpha_t^2 * mean_{p in K} [ relu(B + r - d(p)) / B ]^2       K = anchor, waypoints, sub-points

  L = mean_syn(w * l_sup) + lambda_kl * mean_real(l_kl) + lambda_bar * mean_all(l_bar) [+ lambda_sp ||theta - theta0||^2]

B / r / tiers: buffer_rule.py (B = max(4 L~, 100 m), port/narrow fallback max(2 L~, 100 m)).
d(p): raw-land signed distance raster (dataset ``clearance_raster``), land limited to what the map encoder sees.

Anti-overfitting / 50-epoch safeguards:
  * synthetic validation split (source-file hash, never trained) -> held-out teacher loss + sampled-path buffer
    compliance every epoch; snapshot of the best epoch; early stop after --patience epochs without improvement
  * per-epoch reuse cap (each synthetic window <= --syn-max-reuse draws per epoch) and a cumulative cap
    (--syn-total-reuse); the pool can keep growing while training runs (--synthetic-live)
  * drift monitor: KL distance to the base on fixed eval-hold-out real windows (with the syn and the real tag)
  * eval hold-out files (crc32 30 %, same rule as the eval suite) are excluded from every training stream
  * source-tag embedding (zero-initialised, so step 0 == base); checkpoints/snapshots for evaluation are exported
    with the syn tag baked into the goal-projection bias, i.e. standard DpVla checkpoints.

    torchrun ... -m avoid_fixed.train_midtrain_v2 --scenario-dir ... --synthetic-dir ... --init-ckpt base.pt \\
        --weight-dir runs/midtrain_v2/weights --epochs 50
"""
from __future__ import annotations

import os

os.environ.setdefault("TRAIN_LIVE_LOG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_midtrain_v2_live.log"))

import argparse
import collections
import copy
import datetime
import glob
import json
import math
import re
import time
import zlib

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset

from . import splits as _splits
from .train_goal import (build_loader, _init_from_checkpoint, live_print, _checkpoint_value_to_cpu,
                         _all_ranks_finite)
from .preparedataset import AISScenarioDataset, variable_size_collate
from .mixed_data import MixedScenarioDataset, SyntheticPool, source_exists
from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler, state_dict_has_land
from .model import state_dict_has_ego_size, ego_size_features
from .utils import (ExponentialMovingAverage, apply_maritime_augmentations, clamp_normalized_goal,
                    ZScoreNormalizer, normalize_xy, normalized_velocity_to_physical_waypoints)
from .checkpoint_contract import checkpoint_metadata
from . import guidance
from .buffer_rule import (K_OPEN, K_PORT, corridor_required, effective_length, hull_radius, required_buffer,
                          sample_clearance, tier_buffer,
                          tier_from_start_clearance)

TAG_REAL, TAG_SYN, TAG_NULL, TAG_WAYPOINT = 0, 1, 2, 3
TAG_NAMES = {TAG_REAL: "real", TAG_SYN: "syn", TAG_NULL: "null", TAG_WAYPOINT: "waypoint"}
TAG_ROW = {TAG_REAL: 0, TAG_SYN: 1, TAG_WAYPOINT: 2}     # embedding row per tag (null adds nothing)
N_TAG_ROWS = 3
EVAL_HOLDOUT_FRAC = 0.3


def eval_holdout(path, frac=EVAL_HOLDOUT_FRAC):
    return _splits.eval_holdout(path, frac)


def syn_val_split(path, frac):
    return (zlib.crc32((os.path.basename(str(path)) + "|synval").encode("utf-8")) % 10000) < int(round(frac * 10000))


# --------------------------------------------------------------------------------------------- data
class TaggedMixed(Dataset):
    """MixedScenarioDataset + per-row source flag and synthetic tier (fast index access, no list rebuilds)."""

    def __init__(self, mixed):
        self.mixed = mixed

    @property
    def n_real(self):
        return self.mixed.n_real

    @property
    def n_syn(self):
        return self.mixed.n_syn

    def __len__(self):
        return len(self.mixed)

    def _syn_entry(self, j):
        pool = self.mixed.synthetic
        n_xml = len(pool.xml.index_map)
        return pool.xml.index_map[j] if j < n_xml else pool.refs.index_map[j - n_xml]

    def __getitem__(self, idx):
        s = self.mixed[idx]
        is_syn = idx >= self.mixed.n_real
        s["is_syn"] = torch.tensor(bool(is_syn))
        tier = 0.0
        if is_syn:
            tier = self._syn_entry(idx - self.mixed.n_real).get("tier") or 0.0
        s["syn_tier"] = torch.tensor(float(tier))
        lvl = self._syn_entry(idx - self.mixed.n_real).get("level") if is_syn else None
        s["syn_level"] = torch.tensor(-1.0 if lvl is None else float(lvl))      # precomputed (rollout pool) or -1
        return s

    def refresh(self):
        return False


def patch_pool_scan_for_tier():
    """SyntheticPool keeps only a few reference fields; also keep the teacher tier."""
    orig = SyntheticPool._scan

    def _scan(self, first):
        xml_new, ref_new = orig(self, first)
        return xml_new, ref_new
    # tier is read from the jsonl in _read_new_lines; re-read is cheaper to do by wrapping _read_new_lines
    orig_read = SyntheticPool._read_new_lines

    def _read(self, pattern, offsets):
        rows = orig_read(self, pattern, offsets)
        if pattern.startswith("refs_"):
            self._pending_tiers = [r.get("tier") for r in rows if source_exists(r.get("src", ""))]
        return rows

    def _scan2(self, first):
        xml_new, ref_new = orig(self, first)
        tiers = getattr(self, "_pending_tiers", [])
        if len(tiers) == len(ref_new):
            for e, t in zip(ref_new, tiers):
                e["tier"] = t
        self._pending_tiers = []
        return xml_new, ref_new
    SyntheticPool._read_new_lines = _read
    SyntheticPool._scan = _scan2


# --------------------------------------------------------------------------------------------- tag embedding
class SourceTag:
    """Adds e_s to the goal embedding via a forward hook on goal_feature_proj (null tag -> nothing added)."""

    def __init__(self, raw_model):
        hidden = raw_model.fallback_encoder.goal_feature_proj[-1].out_features
        # rows: real, syn (label-endpoint goal), waypoint (rollout-pool A* waypoint goal, 2026-12-21); all zero-init
        raw_model.source_tag_embed = torch.nn.Embedding(N_TAG_ROWS, hidden)
        torch.nn.init.zeros_(raw_model.source_tag_embed.weight)
        self.raw_model = raw_model
        self.tags = None
        raw_model.fallback_encoder.goal_feature_proj.register_forward_hook(self._hook)

    def _hook(self, module, inputs, out):
        if self.tags is None:
            return out
        tags = self.tags
        rows = torch.where(tags == TAG_WAYPOINT, torch.full_like(tags, TAG_ROW[TAG_WAYPOINT]), tags.clamp(max=1))
        emb = self.raw_model.source_tag_embed(rows) * (tags != TAG_NULL).unsqueeze(-1).to(out.dtype)
        return out + emb.to(out.dtype).reshape(out.shape[0], *([1] * (out.dim() - 2)), -1)


def pad_tag_rows(sd):
    """Resume files written before the waypoint tag hold a 2-row source_tag_embed: append zero rows."""
    for k in [k for k in sd if k.endswith("source_tag_embed.weight")]:
        w = sd[k]
        if w.shape[0] < N_TAG_ROWS:
            sd[k] = torch.cat([w, w.new_zeros(N_TAG_ROWS - w.shape[0], w.shape[1])], 0)
    return sd


def bake_tag(state, tag_vec):
    """Standard DpVla state dict with e_tag folded into goal_feature_proj's last bias (+ tag key dropped)."""
    out = {k: v for k, v in state.items() if not k.startswith("source_tag_embed")}
    keys = [k for k in out if k.endswith("goal_feature_proj.2.bias")]
    if len(keys) != 1:
        raise RuntimeError(f"expected one goal_feature_proj.2.bias, found {keys}")
    out[keys[0]] = out[keys[0]] + tag_vec.to(out[keys[0]].device, out[keys[0]].dtype)
    return out


# --------------------------------------------------------------------------------------------- geometry
def path_points(wpt, sub):
    """Anchor + waypoints + ``sub`` interior points per segment: [B, 1 + 15 * (sub + 1), 2]."""
    anchor = torch.zeros_like(wpt[:, :1])
    pts = torch.cat([anchor, wpt], dim=1)
    seg_a, seg_b = pts[:, :-1], pts[:, 1:]
    fr = torch.linspace(0.0, 1.0, sub + 2, device=wpt.device, dtype=wpt.dtype)[1:]       # exclude start
    inner = seg_a[:, :, None] + fr[None, None, :, None] * (seg_b - seg_a)[:, :, None]
    return torch.cat([anchor, inner.reshape(wpt.shape[0], -1, 2)], dim=1)


def barrier_terms(wpt, sdf, half_m, cell_m, L_eff, tier, sub, per_waypoint=False, goal_xy=None, goal_clr=None):
    """Per-row barrier [B] and per-row violation flag [B] (any point closer than B to land, from the hull edge).
    per_waypoint: sum over the 15 waypoints (sub-points averaged per segment) instead of the mean over all points,
    i.e. 15x stronger; a path that crosses the buffer at a few waypoints is no longer averaged away.
    goal_xy [B, 2] / goal_clr [B] (hull-edge clearance of the goal, inf = no corridor): approach corridor of
    buffer_rule.corridor_required for rows whose goal lies inside the buffer (required clearance tapers to the goal's
    own clearance near the goal).  B = tier_buffer (4 / 2 / confined 1); the deficit is normalised by B."""
    d = sample_clearance(sdf, path_points(wpt, sub), half_m, cell_m)                     # [B, N]
    r = hull_radius(L_eff)[:, None]
    B = tier_buffer(L_eff, tier).clamp_min(1.0)[:, None]
    if goal_xy is not None and goal_clr is not None:
        pts = path_points(wpt, sub)
        dist = torch.sqrt(((pts - goal_xy[:, None].to(pts.dtype)) ** 2).sum(-1) + 1e-6)   # finite grad at 0
        B_req = corridor_required(dist, B, goal_clr[:, None])
    else:
        B_req = B
    deficit = torch.relu(B_req + r - d) / B
    active = tier > 0
    bar = deficit.square().mean(dim=1)
    if per_waypoint:
        bar = bar * (deficit.shape[1] / (sub + 1))
    return bar * active, ((deficit > 0).any(dim=1) & active)


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--synthetic-dir", default=None, help="SyntheticPool dir (refs / XML); or use --frozen-dir")
    ap.add_argument("--frozen-dir", default=None,
                    help="frozen window store (freeze_windows.py, plan v2 2026-12-21): synthetic rows are read ONLY "
                         "from these verified, sha256-checked bytes (no XML re-rendering, no augmentation)")
    ap.add_argument("--frozen-levels", default="v2", choices=["v2", "v3"],
                    help="--frozen-dir: v3 (plan v3) = levels from FROZEN_v3.json: 2 = goal blocked (incl. kept "
                         "inserted islands), 1 = obstruct, 0 = guide/coast; island windows without a blocked goal "
                         "are not used")
    ap.add_argument("--l2-bow-clear-min", type=float, default=0.4,
                    help="--frozen-levels v3: min share of level-2 draws whose bow does NOT point at land")
    ap.add_argument("--syn-passes", type=float, default=0.0,
                    help=">0: set --epochs so the run makes this many passes over the synthetic training rows "
                         "(epochs = ceil(passes * rows / (epoch_size * syn_frac)))")
    ap.add_argument("--curriculum-passes", default="",
                    help="E1:E2 in synthetic passes (converted to epochs once the pool size is known); "
                         "overrides --curriculum")
    ap.add_argument("--island-cap", type=float, default=0.4, help="--frozen-dir: max inserted-island share of the "
                                                                   "synthetic draw")
    ap.add_argument("--synthetic-live", action="store_true", help="pick up new synthetic windows every epoch")
    ap.add_argument("--init-ckpt", required=True, help="base checkpoint: init weights AND the frozen KL reference")
    ap.add_argument("--ref-ckpt", default=None, help="reference/base net (default: --init-ckpt)")
    ap.add_argument("--init-weights", choices=("ema", "model"), default="ema")
    ap.add_argument("--weight-dir", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--epoch-size", type=int, default=300000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--real-weights", default=None,
                    help="npz from make_real_weights.py (base / ego / start / w): per-window sampling weight of real "
                         "rows by screened category (user decision 2026-12-14: upweight corridor / near-coast / real "
                         "detours, skip map errors and starts inside the buffer); unscreened rows get "
                         "--real-weight-default")
    ap.add_argument("--real-weight-default", type=float, default=1.0)
    ap.add_argument("--syn-frac", type=float, default=0.5, help="share of each epoch drawn from the synthetic pool")
    ap.add_argument("--syn-max-reuse", type=float, default=1.0, help="max draws per synthetic window per epoch")
    ap.add_argument("--syn-total-reuse", type=float, default=30.0,
                    help="cap on cumulative draws per synthetic window over the run (shrinks later epochs' share)")
    ap.add_argument("--syn-val-frac", type=float, default=0.05)
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--lambda-bar", type=float, default=1.0)
    ap.add_argument("--lambda-sp", type=float, default=0.0, help="L2-SP to the init weights (off by default)")
    ap.add_argument("--w-wpt", type=float, default=0.1)
    ap.add_argument("--w-goal", type=float, default=1.0)
    ap.add_argument("--tag-dropout", type=float, default=0.1)
    ap.add_argument("--kl-tag-probs", default="0.70,0.20,0.10",
                    help="real,syn,null tag probabilities on real rows (run 1: 0.45 syn anchored the syn tag to base)")
    ap.add_argument("--kl-mask", choices=("ref_sample", "ref_unsafe", "none"), default="ref_sample",
                    help="ref_sample: KL off where the frozen base's SAMPLED path (--kl-mask-steps) breaks the buffer; "
                         "ref_unsafe (run 1/2): its one-step x0 estimate at the training noise level (noisy)")
    ap.add_argument("--kl-mask-steps", type=int, default=3)
    ap.add_argument("--map-drop-real", type=float, default=0.15,
                    help="map dropout on REAL rows only (never on synthetic rows; barrier off on dropped rows)")
    ap.add_argument("--max-target-z", type=float, default=5.0,
                    help="REAL rows with |normalised target| above -> weight 0 (AIS spikes)")
    ap.add_argument("--syn-max-target-z", type=float, default=25.0,
                    help="sanity bound for SYNTHETIC rows only: a turning teacher legitimately has |vy_anchor| >> 5 "
                         "(v2 run 1 dropped 22-40%% of detour windows with the real-row threshold)")
    ap.add_argument("--syn-vel-from-pos", type=int, default=1,
                    help="1: synthetic velocity labels = teacher position steps / dt, so the integrated label path IS "
                         "the teacher path (copied real AIS speeds put it 22 m off on average, 5%% into the buffer)")
    ap.add_argument("--barrier-norm", choices=("points", "waypoints"), default="waypoints",
                    help="points: mean over all path points (run 1, ~2%% of the loss); waypoints: sum per waypoint")
    ap.add_argument("--early-stop-metric", choices=("auto", "x0", "ade", "safe_reach"), default="auto",
                    help="x0 / ade: synthetic-val imitation; safe_reach: safe-and-reached rate on the real winnable "
                         "detour selection set (--select-keys); auto = safe_reach if a selection set is given, else ade")
    ap.add_argument("--select-keys", default=None,
                    help="json [[file basename, ego_id, start_frame], ...]: real hold-out winnable detours used ONLY "
                         "for model selection (make_winnable_split.py; disjoint from the reported test list)")
    ap.add_argument("--select-G", type=int, default=4, help="samples per selection scene")
    ap.add_argument("--curriculum", default="",
                    help="E1,E2 or E1:E2 (epochs): easy-to-hard weighting of the SYNTHETIC supervision.  Level 0 = straight line "
                         "clear of the buffer and teacher turning < 45 deg (weight 1); level 1 = straight line < 0.5 B into "
                         "the buffer and turning < 90 deg (weight 0.2 -> 1 over [0, E1]); level 2 = the rest: deep "
                         "intrusions, land crossings, >= 90 deg turns (weight 0.1 until E1, -> 1 at E2).  Barrier and KL "
                         "are not weighted.  Empty = off.  Early stopping is not allowed before E2 + 5.")
    ap.add_argument("--curriculum-mode", default="loss", choices=["loss", "sample", "both"],
                    help="apply the curriculum level weights to the synthetic loss (old behaviour), to the synthetic "
                         "SAMPLING probability (rollout pool, 2026-12-21), or both")
    ap.add_argument("--curriculum-gate", type=int, default=0,
                    help="1: the curriculum clock advances a full epoch only when the sampled-path buffer violation of "
                         "the current frontier level on syn-val is <= the base's (+ --gate-tol); otherwise by "
                         "--gate-creep.  Early stopping waits until the clock passes E2")
    ap.add_argument("--gate-tol", type=float, default=0.0)
    ap.add_argument("--gate-creep", type=float, default=0.25)
    ap.add_argument("--guide-eval-out", default="", help="eval only: selection set with sampling-time land guidance "
                    "for each --guide-configs entry, model and base, corrected (corridor) metric; write json and exit")
    ap.add_argument("--val-guide", default="0.3x8g0.5", help="guidance spec for the per-epoch selection eval (guidance.py; "
                    "'0' = unguided); the unguided numbers are also logged as select_unguided")
    ap.add_argument("--guide-configs", default="0;0.05x5;0.15x5;0.3x8", help="'eta x iters' list, 0 = unguided")
    ap.add_argument("--syn-audit-out", default="", help="audit only: teacher path of EVERY synthetic row against the "
                    "trainer's raster metric (strict and corridor margins) -> npz keyed by syn_id + inserted; exit")
    ap.add_argument("--diag-out", default="", help="diagnostic only: score teacher / one-step / sampled / no-map paths "
                    "on the syn-val windows with the val violation metric, write <diag-out>.json/.npz and exit")
    ap.add_argument("--select-n", type=int, default=0, help="cap on selection scenes (0 = all; smoke tests)")
    ap.add_argument("--select-all-files", type=int, default=0,
                    help="1 (eval only, with --guide-eval-out): look the --select-keys up in EVERY file of --scenario-dir, "
                         "not only the 30 %% crc32 eval hold-out; for a separate test folder no run trained on "
                         "(clean test, 2026-12-23).  Refused in training runs")
    ap.add_argument("--guide-eval-dump", default="",
                    help="with --guide-eval-out: also write per-scene results to this .npz (scene keys, goal_in_buffer, "
                         "tier_active and, per 'model|cfg' / 'base|cfg', [G, N] arrays of safe/reached/margins/goal "
                         "error) for bootstrap intervals and paired tests")
    ap.add_argument("--bar-grad-window", type=int, default=15,
                    help="detach window of the waypoint integral used by the barrier: 15 = full gradient to every "
                         "earlier velocity (early turns); 3 = run 1/2 (only the 3 velocities before each point)")
    ap.add_argument("--real-goal-buffer", choices=("corridor", "off", "none"), default="corridor",
                    help="rows (real or synthetic) whose goal lies inside the buffer: corridor = buffer_rule approach "
                         "corridor (user decision 2026-12-13); off = no barrier on those rows; none = full buffer")
    ap.add_argument("--drop-map-errors", type=int, default=1,
                    help="1: real rows whose start overlaps land or whose real path crosses land on our map (rivers / "
                         "harbours missing from the coastline) get no KL and no barrier")
    ap.add_argument("--hist-map-errors", type=int, default=0,
                    help="1 (2026-12-20): also a map error when the ego's recorded 15-frame HISTORY enters land on the "
                         "clearance raster (7%% of real and synthetic windows; synthetic pools were cleaned of these "
                         "on 2026-12-20 by clean_history_land.py).  Real rows: no KL / no barrier, like "
                         "--drop-map-errors; synthetic rows: no supervision.  0 = old behaviour")
    ap.add_argument("--hist-margin-beam", type=float, default=0.5,
                    help="--hist-map-errors hull margin as a fraction of the ego's beam (0.5 = half beam, as the "
                         "generator); 0 = centre line inside land only")
    ap.add_argument("--syn-yaw-from-heading", type=int, default=1,
                    help="1: synthetic yaw-rate label = wrap(diff(teacher heading)) / dt (was the real ship's ROT)")
    ap.add_argument("--syn-max-turn-deg", type=float, default=45.0,
                    help="drop synthetic windows whose teacher heading or course jumps more than this per step "
                         "(A* kinks / AIS heading spikes); 0 = off")
    ap.add_argument("--land-map", type=int, default=0,
                    help="1: add the clearance-map encoder (model.ClearanceMapEncoder, 2026-12-20): the clearance "
                         "raster (clear_sdf) -> 256 tokens read by a zero-gated cross-attention in every DiT block "
                         "(identical to the init checkpoint at step 0).  The input is the batch's clear_sdf, i.e. land "
                         "within --sdf-visible (default 2 km = the map crop), the same raster the selection / test "
                         "metric uses; inference_direct builds it with the same visible radius")
    ap.add_argument("--ego-size", type=int, default=0,
                    help="1: add the own-ship size input (model.EgoSizeEmbed, perception audit 2026-12-23): log hull "
                         "length / beam -> zero-initialised MLP added to every ego token (identity at step 0); "
                         "trained in the --land-lr-mult group")
    ap.add_argument("--land-lr-mult", type=float, default=5.0, help="LR multiplier for the new clearance-map params")
    ap.add_argument("--sdf-cell", type=float, default=25.0)
    ap.add_argument("--sdf-half", type=float, default=3000.0)
    ap.add_argument("--sdf-visible", type=float, default=2000.0, help="= map crop radius (land the encoder sees)")
    ap.add_argument("--barrier-subpoints", type=int, default=4)
    ap.add_argument("--snapshot-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=10, help="early stop after N epochs w/o syn-val improvement (0=off)")
    ap.add_argument("--min-epochs", type=int, default=10)
    ap.add_argument("--val-syn-n", type=int, default=2048)
    ap.add_argument("--val-real-n", type=int, default=1024)
    ap.add_argument("--val-sample-steps", type=int, default=6)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="smoke tests / lambda calibration")
    ap.add_argument("--log-grad-split-every", type=int, default=0, help="single process: per-term grad norms")
    ap.add_argument("--map-crop-radius-m", type=float, default=2000.0)
    ap.add_argument("--map-tile-m", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("GOAL_NUM_WORKERS", "12")))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if bool(args.synthetic_dir) == bool(args.frozen_dir):
        ap.error("give exactly one of --synthetic-dir / --frozen-dir")
    if args.select_all_files and not args.guide_eval_out:
        ap.error("--select-all-files is for evaluation only (--guide-eval-out): a training run must select from the "
                 "eval hold-out")
    if args.guide_eval_dump and not args.guide_eval_out:
        ap.error("--guide-eval-dump needs --guide-eval-out")
    cur_e = [float(v) for v in re.split(r"[,;:]", args.curriculum)] if args.curriculum else None
    if cur_e is not None:
        if len(cur_e) != 2 or not 0 < cur_e[0] < cur_e[1]:
            raise ValueError("--curriculum needs E1,E2 with 0 < E1 < E2")
        args.min_epochs = max(args.min_epochs, int(math.ceil(cur_e[1])) + 5)

    def cur_weights(level, ep):
        if cur_e is None:
            return torch.ones_like(level)
        e1, e2 = cur_e
        w1 = min(1.0, 0.2 + 0.8 * ep / e1)
        w2 = 0.1 if ep < e1 else min(1.0, 0.1 + 0.9 * (ep - e1) / (e2 - e1))
        return torch.where(level >= 2, torch.full_like(level, w2), torch.where(level >= 1, torch.full_like(level, w1),
                                                                                torch.ones_like(level)))
    kl_p = [float(v) for v in args.kl_tag_probs.split(",")]
    if len(kl_p) != 3 or abs(sum(kl_p) - 1.0) > 1e-6:
        raise ValueError("--kl-tag-probs needs three probabilities summing to 1")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=7200))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(args.seed + 17 * rank)
    is_main = rank == 0

    # ---------------- data
    patch_pool_scan_for_tier()
    clear_spec = {"cell_size_m": args.sdf_cell, "half_extent_m": args.sdf_half, "visible_radius_m": args.sdf_visible}
    dkw = {"map_mode": "local_tiles", "map_crop_radius_m": args.map_crop_radius_m, "map_tile_m": args.map_tile_m,
           "expert_clear_check": False, "clearance_raster": clear_spec}
    real, _, _ = build_loader(args.scenario_dir, batch_size=args.batch_size, dataset_kwargs=dkw, is_distributed=False,
                              use_stratified_sampling=False, num_workers=0)
    all_rows = list(real.index_map) if args.select_all_files else None
    hold_rows = [e for e in real.index_map if eval_holdout(e["file_path"])]
    real.index_map = [e for e in real.index_map if not eval_holdout(e["file_path"])]

    def _make_syn(sd, cache):
        return AISScenarioDataset(scenario_dir=sd, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                                  index_cache_file=cache, **dkw)
    if args.frozen_dir:
        from .frozen_pool import FrozenWindowPool
        pool = FrozenWindowPool(args.frozen_dir, island_cap=args.island_cap,     # refuses on any sha256 mismatch
                                levels=args.frozen_levels, l2_bow_clear_min=args.l2_bow_clear_min)
        args.frozen_manifest_sha256 = pool.manifest_sha256                       # saved in every checkpoint (args)
        if is_main:
            lv = collections.Counter(int(e["level"]) for e in pool.index_map)
            live_print(f"[V2] frozen stores {len(pool.stores)} ({args.frozen_levels}) dup_dropped {pool.dup_dropped} "
                       f"{pool.dup_stats}")
            live_print(f"[V2] frozen store {args.frozen_dir} ({args.frozen_levels}): {pool.n_windows} windows / "
                       f"{len(pool)} rows, levels {dict(sorted(lv.items()))}, manifest sha256 "
                       f"{pool.manifest_sha256[:16]}")
    else:
        pool = SyntheticPool(_make_syn, args.synthetic_dir, rank=rank, distributed=distributed)
    pool.sync()
    mixed = MixedScenarioDataset(real, pool)
    data = TaggedMixed(mixed)

    def syn_weights():
        w = pool.weights("auto")
        w = np.ones(len(pool)) if w is None else np.asarray(w, float)
        val = np.array([syn_val_split(e["file_path"], args.syn_val_frac) for e in pool.index_map], bool)
        w[val] = 0.0
        return w, val

    def syn_levels():
        return torch.tensor([float(e.get("level") or 0) for e in pool.index_map])

    def sampling_weights(w, ctime):
        """--curriculum-mode sample/both: scale each synthetic window's draw probability by its level weight."""
        if cur_e is None or args.curriculum_mode == "loss":
            return w
        return w * cur_weights(syn_levels(), ctime).numpy()

    def cur_clock(epoch):
        """Curriculum time: the epoch, or with --curriculum-gate the competence clock in state["cur_t"]."""
        return float(state["cur_t"]) if args.curriculum_gate else float(epoch)

    def augment(batch):
        """Base augmentation; with --frozen-dir the synthetic rows are put back exactly as saved."""
        if not args.frozen_dir:
            return apply_maritime_augmentations(batch, p_map_drop=0.0)
        m = batch["is_syn"].bool()
        n = m.shape[0]
        keep = {k: v.clone() for k, v in batch.items() if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n}
        out = apply_maritime_augmentations(batch, p_map_drop=0.0)
        if m.any():
            for k, v in keep.items():
                if k in out and torch.is_tensor(out[k]) and out[k].shape == v.shape:
                    out[k] = out[k].clone()
                    out[k][m] = v[m].to(out[k].dtype)
                elif k in out:
                    raise RuntimeError(f"augmentation changed the shape of {k}: cannot restore frozen rows")
        return out

    def pool_has_waypoint():
        return any(e.get("syn_tag") == "waypoint" for e in pool.refs.index_map)

    sw, sval = syn_weights()
    real_w = None
    if args.real_weights:
        z = np.load(args.real_weights, allow_pickle=False)
        wmap = {(str(b), int(e), int(s)): float(w) for b, e, s, w in zip(z["base"], z["ego"], z["start"], z["w"])}
        real_w = np.array([wmap.get((os.path.basename(e["file_path"]), int(e["ego_id"]), int(e["start_frame"])),
                                    args.real_weight_default) for e in real.index_map], float)
        if is_main:
            hit = sum((os.path.basename(e["file_path"]), int(e["ego_id"]), int(e["start_frame"])) in wmap
                      for e in real.index_map)
            live_print(f"[V2] real weights {args.real_weights}: {hit}/{len(real.index_map)} rows screened, "
                       f"zero-weight {int((real_w == 0).sum())}, mean {real_w.mean():.3f}")
    n_syn_train = int((~sval).sum())
    if n_syn_train == 0:
        raise RuntimeError(f"{args.synthetic_dir or args.frozen_dir}: no synthetic training windows")
    epochs_per_pass = n_syn_train / max(1.0, args.epoch_size * args.syn_frac)
    if args.syn_passes > 0:                             # plan v3: training length in passes over the synthetic rows
        args.epochs = max(1, int(math.ceil(args.syn_passes * epochs_per_pass)))
    if args.curriculum_passes:
        cp = [float(v) for v in re.split(r"[,;:]", args.curriculum_passes)]
        if len(cp) != 2 or not 0 < cp[0] < cp[1]:
            raise ValueError("--curriculum-passes needs P1:P2 with 0 < P1 < P2")
        cur_e = [cp[0] * epochs_per_pass, cp[1] * epochs_per_pass]
        args.curriculum = f"{cur_e[0]:.3f}:{cur_e[1]:.3f}"
    if cur_e is not None:
        args.min_epochs = min(max(args.min_epochs, int(math.ceil(cur_e[1])) + 5), args.epochs)
    if is_main:
        live_print(f"[V2] {n_syn_train} synthetic training rows: {epochs_per_pass:.2f} epochs per pass, "
                   f"epochs {args.epochs} (= {args.epochs / epochs_per_pass:.2f} passes), curriculum "
                   f"{args.curriculum or 'off'}, min epochs {args.min_epochs}")
    _, loader, sampler = build_loader(args.scenario_dir, batch_size=args.batch_size, is_distributed=distributed,
                                      wait_if_empty=False, existing_dataset=data, mixed_frac=args.syn_frac,
                                      syn_weights=sw, max_reuse=args.syn_max_reuse * n_syn_train / max(len(pool), 1),
                                      epoch_size=args.epoch_size, num_workers=args.workers, real_weights=real_w)
    # fixed validation sets (rank 0 only)
    rng = np.random.default_rng(1234)
    syn_val_idx = np.flatnonzero(sval)
    syn_val_idx = mixed.n_real + rng.choice(syn_val_idx, size=min(args.val_syn_n, syn_val_idx.size), replace=False)
    hold_ds = copy.copy(real)
    hold_ds.index_map = [hold_rows[i] for i in rng.choice(len(hold_rows), size=min(args.val_real_n, len(hold_rows)),
                                                          replace=False)] if hold_rows else []

    sel_ds = None
    if args.select_keys:
        with open(args.select_keys) as fh:
            keys = {(str(k[0]), int(k[1]), int(k[2])) for k in json.load(fh)}
        sel_rows = [e for e in (all_rows if args.select_all_files else hold_rows)
                    if (os.path.basename(e["file_path"]), int(e["ego_id"]), int(e["start_frame"])) in keys]
        if args.select_n:
            sel_rows = sel_rows[:args.select_n]
        sel_ds = copy.copy(real)
        sel_ds.index_map = sel_rows
        if is_main:
            live_print(f"[V2] selection set {args.select_keys}: {len(sel_rows)}/{len(keys)} scenes found"
                       + (" (all files of --scenario-dir)" if args.select_all_files else ""))
        if not sel_rows:
            sel_ds = None
    es_metric = args.early_stop_metric
    if es_metric == "auto":
        es_metric = "safe_reach" if sel_ds is not None else "ade"
    if es_metric == "safe_reach" and sel_ds is None:
        raise ValueError("--early-stop-metric safe_reach needs --select-keys with scenes")

    # ---------------- models
    config = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15, dim_action=4,
                         dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    model = DpVlaModel(config).to(device)
    ref = DpVlaModel(config).to(device)
    # reference ("base") net: KL target in training, "base" row of --guide-eval-out.  --ref-ckpt (default
    # --init-ckpt) lets the guided test score any checkpoint as "model" (via --init-ckpt) against the usual base.
    _init_from_checkpoint(args.ref_ckpt or args.init_ckpt, "ema", ref, device, "local_tiles", False)
    ref.eval().requires_grad_(False)

    os.makedirs(args.weight_dir, exist_ok=True)
    resume = sorted(glob.glob(os.path.join(args.weight_dir, "v2_epoch_*.pt")),
                    key=lambda p: int(re.search(r"v2_epoch_(\d+)\.pt$", p).group(1)))
    init_from = None
    # clearance-map checkpoints (resume file of a --land-map run, or one passed as --init-ckpt, e.g. by
    # --guide-eval-out): add the branch BEFORE loading, and before the EMA / optimizer are built below
    peek = torch.load(resume[-1] if resume else os.path.expanduser(args.init_ckpt), map_location="cpu")
    if state_dict_has_land(peek["model"]):
        model.add_land_map()
    if state_dict_has_ego_size(peek["model"]):
        model.add_ego_size()
    del peek
    if not resume:
        init_from = _init_from_checkpoint(args.init_ckpt, args.init_weights, model, device, "local_tiles", False)
    if args.land_map:
        model.add_land_map()            # no-op if present; fresh branch (zero gates) on top of the init weights
    if args.ego_size:
        model.add_ego_size()            # no-op if present; zero-initialised (identity) on top of the init weights
    tagger = SourceTag(model)
    model.source_tag_embed.to(device)
    theta0 = [p.detach().clone() for p in model.parameters()] if args.lambda_sp > 0 else None
    ema = ExponentialMovingAverage(model, decay=0.999)
    land_params = [q for n, q in model.named_parameters() if ".land_" in n or n.startswith("land_")]
    land_ids = {id(q) for q in land_params}
    groups = [{"params": [q for q in model.parameters() if id(q) not in land_ids], "lr_mult": 1.0}]
    if land_params:
        groups.append({"params": land_params, "lr_mult": args.land_lr_mult})
        if is_main:
            live_print(f"[V2] clearance-map encoder: {sum(q.numel() for q in land_params) / 1e6:.2f}M new params, "
                       f"LR x{args.land_lr_mult}, raster visible radius {args.sdf_visible or 'all'}")
    optimizer = torch.optim.AdamW(groups, lr=args.min_lr, weight_decay=0.01)
    state = {"epoch": 0, "syn_draws": 0.0, "best_val": float("inf"), "best_epoch": 0, "bad_epochs": 0,
             "history": [], "global_step": 0, "cur_t": 0.0}
    if resume:
        ck = torch.load(resume[-1], map_location=device)
        ck_args = ck.get("args") if isinstance(ck.get("args"), dict) else {}
        old_sha = ck_args.get("frozen_manifest_sha256")
        if args.frozen_dir and old_sha and old_sha != args.frozen_manifest_sha256:
            raise RuntimeError(f"resume {resume[-1]}: frozen store manifest {old_sha} != current "
                               f"{args.frozen_manifest_sha256} (different windows; refuse to resume)")
        pad_tag_rows(ck["model"])
        pad_tag_rows(ck["ema"].get("shadow", {}))
        model.load_state_dict(ck["model"], strict=True)
        ema.load_state_dict(ck["ema"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        state.update(ck["v2_state"])
        init_from = ck.get("init_from")
        if is_main:
            live_print(f"[V2] resumed {resume[-1]} at epoch {state['epoch']}")
    ddp = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None) if distributed else model

    state_norm = ZScoreNormalizer(mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
                                  std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5]).to(device)
    map_norm = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
    ac = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = torch.clip(1.0 - ac[1:] / ac[:-1], 0.0001, 0.9999)
    sde = NoiseScheduleVP(schedule="discrete", betas=betas)
    dsde = DiffusionSDE(sde=sde, time_sampler=TimeSampler(sample_method="uniform", eps=1e-3), sample_order=2,
                        sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def lr_at(epoch_frac):
        prog = min(1.0, epoch_frac / max(1, args.epochs))
        return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def prepare(batch):
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        B = b["ego_target"].shape[0]
        is_syn = b["is_syn"].bool()
        ego_hist = state_norm.normalize(b["ego_history"])
        tgt_raw = b["ego_target"].float()
        if args.syn_vel_from_pos and bool(is_syn.any()):
            pos = tgt_raw[:, :, :2]
            vel = torch.diff(pos, dim=1, prepend=torch.zeros_like(pos[:, :1])) / b["dt"].float()[:, None, None]
            tgt_raw = tgt_raw.clone()
            tgt_raw[:, :, 2:4] = torch.where(is_syn[:, None, None], vel, tgt_raw[:, :, 2:4])
        syn_kink = torch.zeros(B, dtype=torch.bool, device=device)
        if bool(is_syn.any()):
            th = tgt_raw[:, :, 4]                                     # heading relative to the anchor (0 at t0)
            dth = torch.diff(th, dim=1, prepend=torch.zeros_like(th[:, :1]))
            dth = torch.atan2(torch.sin(dth), torch.cos(dth))
            if args.syn_yaw_from_heading:
                tgt_raw = tgt_raw.clone()
                tgt_raw[:, :, 5] = torch.where(is_syn[:, None], dth / b["dt"].float()[:, None], tgt_raw[:, :, 5])
            if args.syn_max_turn_deg > 0:
                lim = math.radians(args.syn_max_turn_deg)
                stp = torch.diff(tgt_raw[:, :, :2], dim=1, prepend=torch.zeros_like(tgt_raw[:, :1, :2]))
                crs = torch.atan2(stp[..., 1], stp[..., 0])
                dc = torch.diff(crs, dim=1)
                dc = torch.atan2(torch.sin(dc), torch.cos(dc)).abs()
                moving = (stp[:, 1:].norm(dim=-1) > 2.0) & (stp[:, :-1].norm(dim=-1) > 2.0)
                syn_kink = is_syn & ((dth.abs() > lim).any(dim=1) | ((dc > lim) & moving).any(dim=1))
        target = state_norm.normalize(tgt_raw)
        x0 = target[:, :, 2:6]
        zmax = x0.abs().flatten(1).amax(1)
        z_ok = torch.where(is_syn, (zmax <= args.syn_max_target_z) & ~syn_kink, zmax <= args.max_target_z)
        agents = state_norm.normalize(b["agents_history"])
        map_lines = map_norm.normalize(b["map_lines"])
        map_mask = b["map_mask"].clone()
        dropped = torch.zeros(B, dtype=torch.bool, device=device)
        if model.training and args.map_drop_real > 0:
            dropped = (torch.rand(B, device=device) < args.map_drop_real) & ~is_syn
            map_mask[dropped] = True
        goal = clamp_normalized_goal(normalize_xy(b["local_goal"], state_norm), max_norm=4.5)
        dim_state = ego_hist.shape[-1]
        proprio = torch.cat([ego_hist[:, -1, :], torch.zeros((B, max(0, config.dim_y - dim_state)), device=device)],
                            dim=-1)[:, :config.dim_y]
        L_eff = effective_length(b["ego_length"].float())
        sdf = b["clear_sdf"].float()
        land_in = torch.where(dropped[:, None, None], torch.full_like(sdf, args.sdf_half), sdf)   # map hidden: no land
        d0 = sample_clearance(sdf, torch.zeros(B, 1, 2, device=device), args.sdf_half, args.sdf_cell)[:, 0]
        tier_real = tier_from_start_clearance(d0, L_eff)
        tier = torch.where(is_syn, b["syn_tier"].float(), tier_real)
        tier = torch.where(dropped, torch.zeros_like(tier), tier)
        # real rows whose GOAL is inside the buffer: safe arrival is impossible, so the full barrier would only teach
        # stopping short (no goal loss on real rows; KL is usually masked there because the base violates)
        r_h = hull_radius(L_eff)
        B_t = tier_buffer(L_eff, tier).clamp_min(1.0)
        g_clr = sample_clearance(sdf, b["local_goal"].float()[:, None], args.sdf_half, args.sdf_cell)[:, 0] - r_h
        goal_in_buf = (tier > 0) & (g_clr < B_t)
        bar_gclr = torch.full((B,), float("inf"), device=device)
        tier_bar = tier
        if args.real_goal_buffer == "corridor":
            bar_gclr = torch.where(goal_in_buf, g_clr, bar_gclr)
            tier_bar = torch.where(goal_in_buf & (g_clr < 0), torch.zeros_like(tier), tier)   # goal on land
        elif args.real_goal_buffer == "off":
            tier_bar = torch.where(goal_in_buf, torch.zeros_like(tier), tier)
        map_err = torch.zeros(B, dtype=torch.bool, device=device)
        if args.drop_map_errors:
            exp_c = sample_clearance(sdf, path_points(b["ego_target"][:, :, :2].float(), 2), args.sdf_half,
                                     args.sdf_cell).amin(dim=1)
            map_err = (~is_syn) & ((d0 - r_h < 0) | (exp_c < 0))
            z_ok = z_ok & ~map_err
            tier_bar = torch.where(map_err, torch.zeros_like(tier_bar), tier_bar)
        if args.hist_map_errors:
            hist_c = sample_clearance(sdf, path_points(b["ego_history"][:, :, :2].float(), 2), args.sdf_half,
                                      args.sdf_cell).amin(dim=1)
            beam = b["ego_width"].float() if "ego_width" in b else torch.full_like(hist_c, 10.0)
            beam = torch.where(beam > 1.0, beam, torch.full_like(beam, 10.0))   # unknown AIS beam = 10 m
            hist_bad = hist_c < args.hist_margin_beam * beam             # raster clearance vs half the beam
            map_err = map_err | ((~is_syn) & hist_bad)
            z_ok = z_ok & ~hist_bad
            tier_bar = torch.where(hist_bad, torch.zeros_like(tier_bar), tier_bar)
        cur_level = torch.zeros(B, device=device)
        if cur_e is not None and bool(is_syn.any()):
            gl = b["local_goal"].float()
            straight = torch.linspace(0, 1, 16, device=device)[1:, None] * gl[:, None]
            c_st = (sample_clearance(sdf, path_points(straight, args.barrier_subpoints), args.sdf_half, args.sdf_cell)
                    - r_h[:, None]).amin(dim=1)
            intr = (B_t - c_st) / B_t
            stp_ = torch.diff(b["ego_target"][:, :, :2].float(), dim=1,
                              prepend=torch.zeros_like(b["ego_target"][:, :1, :2].float()))
            dcr = torch.diff(torch.atan2(stp_[..., 1], stp_[..., 0]), dim=1)
            mov = (stp_[:, 1:].norm(dim=-1) > 2.0) & (stp_[:, :-1].norm(dim=-1) > 2.0)
            turn = torch.rad2deg((torch.atan2(torch.sin(dcr), torch.cos(dcr)).abs() * mov).sum(dim=1))
            cur_level = torch.where((intr <= 0) & (turn < 45), torch.zeros_like(intr),
                                    torch.where((intr < 0.5) & (turn < 90), torch.ones_like(intr), torch.full_like(intr, 2.0)))
            cur_level = torch.where(is_syn, cur_level, torch.zeros_like(cur_level))
        if "syn_level" in b:                     # rollout pool: level precomputed by build_rollout_pool.py
            lv = b["syn_level"].to(device).float()
            cur_level = torch.where(is_syn & (lv >= 0), lv, cur_level)
        g_ovr = b["goal_override"].to(device).bool() if "goal_override" in b else torch.zeros(B, dtype=torch.bool,
                                                                                               device=device)
        mpm = b.get("map_point_mask")
        return dict(B=B, is_syn=is_syn, ego_hist=ego_hist, x0=x0, z_ok=z_ok, agents=agents, map_lines=map_lines,
                    map_mask=map_mask, agent_mask=b["agent_mask"], map_point_mask=mpm, goal=goal, proprio=proprio,
                    L_eff=L_eff, sdf=sdf, tier=tier, tier_bar=tier_bar, bar_gclr=bar_gclr, goal_in_buf=goal_in_buf,
                    map_err=map_err, land_in=land_in,
                    ego_size=ego_size_features(b["ego_length"].float(), b["ego_width"].float() if "ego_width" in b
                                               else torch.full_like(b["ego_length"].float(), 10.0)),
                    syn_kink=syn_kink, cur_level=cur_level, goal_override=g_ovr & is_syn, dt=b["dt"].float(), goal_phys=b["local_goal"].float(),
                    tgt_wpt=b["ego_target"][:, :, :2].float())

    def encode(net, p, tags):
        tagger.tags = tags if net is model else None
        try:
            return net.fallback_encoder(p["ego_hist"], p["agents"], p["map_lines"], p["agent_mask"], p["map_mask"],
                                        goal=p["goal"], map_point_mask=p["map_point_mask"],
                                        land_sdf=p["land_in"] if net.has_land_map else None,
                                        ego_size=p["ego_size"] if net.has_ego_size else None)
        finally:
            if net is not model:
                tagger.tags = None

    def predict(net_call, enc, xt, t, p):
        return net_call(action_with_noise=xt, time=dsde.model_input_time(t), proprio=p["proprio"],
                        encoder_hidden_states=enc.last_hidden_state, attention_mask=enc.attention_mask).prediction.float()

    def to_wpt(x, dt):
        return normalized_velocity_to_physical_waypoints(x, state_norm, dt, detach_window_size=3)

    def max_deficit_m(wpt, p):
        d = sample_clearance(p["sdf"], path_points(wpt, args.barrier_subpoints), args.sdf_half, args.sdf_cell)
        L_eff, tier = p["L_eff"], p["tier"]
        B_ = tier_buffer(L_eff, tier)[:, None]
        return torch.relu(B_ + hull_radius(L_eff)[:, None] - d).amax(dim=1)

    def clr_fn(sdf):
        return lambda pts: sample_clearance(sdf, pts, args.sdf_half, args.sdf_cell)

    def make_guide(p, spec):
        """guidance.land_guide on this batch (v5 tier buffer + goal corridor on the clearance raster)."""
        return guidance.land_guide(spec, clr_fn(p["sdf"]), p["L_eff"], p["tier"], p["goal_phys"], p["bar_gclr"],
                                   p["dt"], state_norm, args.barrier_subpoints)

    def plan_safety(w_, p):
        """[B] corridor margin (min over path of clearance - required, required tapering to the goal's own clearance
        when the goal lies inside the buffer) and strict margin (clearance - B everywhere, the pre-2026-12-15 metric)."""
        pts = path_points(w_, args.barrier_subpoints)
        d = sample_clearance(p["sdf"], pts, args.sdf_half, args.sdf_cell) - hull_radius(p["L_eff"])[:, None]
        Bt = tier_buffer(p["L_eff"], p["tier"])[:, None]
        dist = torch.sqrt(((pts - p["goal_phys"][:, None]) ** 2).sum(-1) + 1e-6)
        req = corridor_required(dist, Bt, p["bar_gclr"][:, None])
        return (d - req).amin(dim=1), (d - Bt).amin(dim=1)

    @torch.no_grad()
    def select_eval(net, G, spec=None, rows=None):
        """rows (dict, optional): filled with per-sample [G, N] arrays in selection-set order (--guide-eval-dump).
        Selection-set plans.  safe_reach / violation use the CORRIDOR rule (2026-12-15 fix: the old strict rule made
        every goal-in-buffer scene -- half of select_v5 -- count as a violation whenever the plan reached its goal);
        *_strict keep the old numbers for comparison.  Also split by goal_clear / goal_in_buffer scenes."""
        dl = DataLoader(Subset(sel_ds, list(range(len(sel_ds.index_map)))), batch_size=64,
                        num_workers=min(8, args.workers), collate_fn=variable_size_collate)
        acc = {}
        per = {k: [[] for _ in range(G)] for k in ("safe", "safe_strict", "reached", "margin_corr_m", "margin_strict_m",
                                                   "goal_err_m")} if rows is not None else None
        scene = {"goal_in_buffer": [], "tier_active": []}
        for batch in dl:
            Bn = batch["ego_target"].shape[0]
            batch["is_syn"] = torch.zeros(Bn, dtype=torch.bool)
            batch["syn_tier"] = torch.zeros(Bn)
            p = prepare(batch)
            tags = torch.full((Bn,), TAG_SYN, device=device, dtype=torch.long) if net is model else None
            enc = encode(net, p, tags)
            gd = p["goal_phys"].norm(dim=-1)
            act = p["tier"] > 0
            spec = spec or guidance.GuideSpec()
            n = max(1, spec.best_of)
            pn = {k: (v.repeat_interleave(n, 0) if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == Bn else v)
                  for k, v in p.items()} if n > 1 else p
            for gi in range(G):
                torch.manual_seed(1000 + gi)
                with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                    smp = net.generate(diffusion_sde=dsde, encoder_hidden_states=enc.last_hidden_state.repeat_interleave(n, 0),
                                       proprio=pn["proprio"], attention_mask=enc.attention_mask.repeat_interleave(n, 0),
                                       steps=args.val_sample_steps, sample_temperature=0.5, x0_guide=make_guide(pn, spec))
                w_ = to_wpt(smp.float(), pn["dt"])
                if n > 1:     # best-of-N: keep one candidate per scene (safe & reached > safe > margin, then goal error)
                    w_ = w_[guidance.pick_best(w_, n, clr_fn(pn["sdf"]), p["L_eff"], p["tier"], p["goal_phys"],
                                               p["bar_gclr"], args.barrier_subpoints)]
                m_corr, m_strict = plan_safety(w_, p)
                err = (w_[:, -1] - p["goal_phys"]).norm(dim=-1)
                reach = err < torch.clamp(0.1 * gd, min=50.0)
                safe, safe_s = (m_corr >= 0) & act, (m_strict >= 0) & act
                if per is not None:
                    for k, v in (("safe", safe), ("safe_strict", safe_s), ("reached", reach), ("margin_corr_m", m_corr),
                                 ("margin_strict_m", m_strict), ("goal_err_m", err)):
                        per[k][gi].append(v.detach().float().cpu().numpy())
                for name, m in (("all", torch.ones_like(act)), ("goal_clear", ~p["goal_in_buf"]),
                                ("goal_in_buffer", p["goal_in_buf"])):
                    for key, val in (("n", m), ("safe_reach", safe & reach & m), ("violation", ~safe & m),
                                     ("reached", reach & m), ("safe_reach_strict", safe_s & reach & m),
                                     ("violation_strict", ~safe_s & m)):
                        acc[(name, key)] = acc.get((name, key), 0.0) + float(val.sum())
                    acc[(name, "goal_err_m")] = acc.get((name, "goal_err_m"), 0.0) + float((err * m).sum())
            if per is not None:
                scene["goal_in_buffer"].append(p["goal_in_buf"].detach().cpu().numpy().astype(bool))
                scene["tier_active"].append(act.detach().cpu().numpy().astype(bool))
        if per is not None:
            rows.update({k: np.stack([np.concatenate(g) for g in v]).astype(np.float32 if k.endswith("_m") else bool)
                         for k, v in per.items()})
            rows.update({k: np.concatenate(v) for k, v in scene.items()})
        res = {}
        for (name, key), v in acc.items():
            res.setdefault(name, {})[key] = v if key == "n" else v / max(acc[(name, "n")], 1.0)
        out = dict(res["all"])
        out["n_samples"] = int(out.pop("n"))
        out["by_scene"] = {k: v for k, v in res.items() if k != "all"}
        return out

    # ---------------- validation (rank 0, EMA weights)
    @torch.no_grad()
    def validate():
        ema.apply_shadow(model)
        model.eval()
        g = torch.Generator(device="cpu").manual_seed(99)
        out = {}
        try:
            for name, ds, idx in (("syn", data, syn_val_idx.tolist()), ("real", hold_ds, list(range(len(hold_ds))))):
                if not idx:
                    continue
                dl = DataLoader(Subset(ds, idx), batch_size=64, num_workers=min(8, args.workers),
                                collate_fn=variable_size_collate)
                acc = {"x0": 0.0, "kl_syn": 0.0, "kl_real": 0.0, "viol": 0.0, "viol_ref": 0.0, "n": 0, "n_t": 0,
                       "ade": 0.0, "ade_ref": 0.0, "n_ade": 0, "depth": 0.0, "depth_ref": 0.0}
                for batch in dl:
                    if name == "real":
                        batch["is_syn"] = torch.zeros(batch["ego_target"].shape[0], dtype=torch.bool)
                        batch["syn_tier"] = torch.zeros(batch["ego_target"].shape[0])
                    p = prepare(batch)
                    B = p["B"]
                    syn_tags = torch.where(p["goal_override"], torch.full((B,), TAG_WAYPOINT, device=device),
                                           torch.full((B,), TAG_SYN, device=device)).long()
                    enc_s = encode(model, p, syn_tags)
                    enc_r = encode(model, p, torch.full_like(syn_tags, TAG_REAL))
                    enc_ref = encode(ref, p, None)
                    with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                        for tv in (0.1, 0.3, 0.5, 0.7, 0.9):
                            t = torch.full((B,), tv, device=device)
                            z = torch.randn(p["x0"].shape, generator=g).to(device)
                            a, s = sde.marginal_alpha(t), sde.marginal_std(t)
                            xt = a[:, None, None] * p["x0"] + s[:, None, None] * z
                            ps = predict(model, enc_s, xt, t, p)
                            pr = predict(ref, enc_ref, xt, t, p)
                            acc["x0"] += float(((ps - p["x0"]) ** 2).mean(dim=(1, 2)).sum())
                            acc["kl_syn"] += float(((ps - pr) ** 2).mean(dim=(1, 2)).sum())
                            acc["kl_real"] += float(((predict(model, enc_r, xt, t, p) - pr) ** 2).mean(dim=(1, 2)).sum())
                            acc["n_t"] += B
                        # sampled paths (syn tag) vs base: buffer violation rate on rows with a feasible tier
                        torch.manual_seed(7)
                        samp = model.generate(diffusion_sde=dsde, encoder_hidden_states=enc_s.last_hidden_state,
                                              proprio=p["proprio"], attention_mask=enc_s.attention_mask,
                                              steps=args.val_sample_steps, sample_temperature=0.5).float()
                        torch.manual_seed(7)
                        samp_ref = ref.generate(diffusion_sde=dsde, encoder_hidden_states=enc_ref.last_hidden_state,
                                                proprio=p["proprio"], attention_mask=enc_ref.attention_mask,
                                                steps=args.val_sample_steps, sample_temperature=0.5).float()
                    act = p["tier"] > 0
                    w_s, w_r = to_wpt(samp, p["dt"]), to_wpt(samp_ref, p["dt"])
                    _, v = barrier_terms(w_s, p["sdf"], args.sdf_half, args.sdf_cell, p["L_eff"], p["tier"],
                                         args.barrier_subpoints)
                    _, vr = barrier_terms(w_r, p["sdf"], args.sdf_half, args.sdf_cell, p["L_eff"],
                                          p["tier"], args.barrier_subpoints)
                    acc["viol"] += float(v[act].sum())
                    acc["viol_ref"] += float(vr[act].sum())
                    for lv in (0, 1, 2):            # per curriculum level (competence gate)
                        ml = act & (p["cur_level"] == lv)
                        acc[f"viol_L{lv}"] = acc.get(f"viol_L{lv}", 0.0) + float(v[ml].sum())
                        acc[f"viol_ref_L{lv}"] = acc.get(f"viol_ref_L{lv}", 0.0) + float(vr[ml].sum())
                        acc[f"n_L{lv}"] = acc.get(f"n_L{lv}", 0) + int(ml.sum())
                    acc["n"] += int(act.sum())
                    acc["depth"] += float(max_deficit_m(w_s, p)[act].sum())
                    acc["depth_ref"] += float(max_deficit_m(w_r, p)[act].sum())
                    acc["ade"] += float((w_s - p["tgt_wpt"]).norm(dim=-1).mean(dim=1).sum())
                    acc["ade_ref"] += float((w_r - p["tgt_wpt"]).norm(dim=-1).mean(dim=1).sum())
                    acc["n_ade"] += B
                out[name] = {"x0_mse": acc["x0"] / max(acc["n_t"], 1), "kl_to_base_syn_tag": acc["kl_syn"] / max(acc["n_t"], 1),
                             "kl_to_base_real_tag": acc["kl_real"] / max(acc["n_t"], 1),
                             "buffer_violation": acc["viol"] / max(acc["n"], 1),
                             "buffer_violation_base": acc["viol_ref"] / max(acc["n"], 1), "n_feasible": acc["n"],
                             "viol_depth_m": acc["depth"] / max(acc["n"], 1),
                             "viol_depth_m_base": acc["depth_ref"] / max(acc["n"], 1),
                             "ade_m": acc["ade"] / max(acc["n_ade"], 1), "ade_m_base": acc["ade_ref"] / max(acc["n_ade"], 1)}
                for lv in (0, 1, 2):
                    nl = acc.get(f"n_L{lv}", 0)
                    out[name][f"n_L{lv}"] = nl
                    out[name][f"viol_L{lv}"] = acc.get(f"viol_L{lv}", 0.0) / max(nl, 1)
                    out[name][f"viol_ref_L{lv}"] = acc.get(f"viol_ref_L{lv}", 0.0) / max(nl, 1)
            if sel_ds is not None:
                vg = guidance.parse_spec(args.val_guide)
                out["select"] = select_eval(model, args.select_G, vg)
                if vg.on or vg.best_of > 1:
                    out["select_unguided"] = select_eval(model, args.select_G)
        finally:
            ema.restore(model)
            model.train()
        return out

    # ---------------- checkpoints
    @torch.no_grad()
    def run_diag():
        """2026-12-15: why sampled plans keep violating on syn-val although x0-MSE fell 0.48 -> 0.19."""
        ema.apply_shadow(model)
        model.eval()
        dl = DataLoader(Subset(data, syn_val_idx.tolist()), batch_size=64, num_workers=min(8, args.workers),
                        collate_fn=variable_size_collate)
        g = torch.Generator(device="cpu").manual_seed(99)
        rows = {}

        def put(k, v):
            rows.setdefault(k, []).append(v.detach().float().cpu().numpy())

        def score(name, w, p):
            _, v = barrier_terms(w, p["sdf"], args.sdf_half, args.sdf_cell, p["L_eff"], p["tier"], args.barrier_subpoints)
            _, vc = barrier_terms(w, p["sdf"], args.sdf_half, args.sdf_cell, p["L_eff"], p["tier"],
                                  args.barrier_subpoints, goal_xy=p["goal_phys"], goal_clr=p["bar_gclr"])
            put(f"{name}/viol", v)
            put(f"{name}/viol_corr", vc)
            put(f"{name}/depth_m", max_deficit_m(w, p))
            put(f"{name}/ade_m", (w - p["tgt_wpt"]).norm(dim=-1).mean(dim=1))
            put(f"{name}/goal_err_m", (w[:, -1] - p["goal_phys"]).norm(dim=-1))

        for batch in dl:
            p = prepare(batch)
            B = p["B"]
            tags = torch.full((B,), TAG_SYN, device=device, dtype=torch.long)
            enc_s, enc_ref = encode(model, p, tags), encode(ref, p, None)
            p_nm = dict(p, map_mask=torch.ones_like(p["map_mask"], dtype=torch.bool))
            enc_nm = encode(model, p_nm, tags)
            straight = torch.linspace(0, 1, 16, device=device)[1:, None] * p["goal_phys"][:, None]
            put("tier", p["tier"])
            put("goal_in_buf", p["goal_in_buf"])
            put("L_eff", p["L_eff"])
            score("teacher_pos", p["tgt_wpt"], p)
            score("straight", straight, p)
            with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                score("teacher_x0", to_wpt(p["x0"], p["dt"]), p)
                for tv in (0.3, 0.7):
                    t = torch.full((B,), tv, device=device)
                    z = torch.randn(p["x0"].shape, generator=g).to(device)
                    xt = sde.marginal_alpha(t)[:, None, None] * p["x0"] + sde.marginal_std(t)[:, None, None] * z
                    score(f"onestep_t{tv}", to_wpt(predict(model, enc_s, xt, t, p), p["dt"]), p)
                for name, net, enc, temp in (("model_T0.5", model, enc_s, 0.5), ("model_T1.0", model, enc_s, 1.0),
                                             ("base_T0.5", ref, enc_ref, 0.5), ("model_nomap_T0.5", model, enc_nm, 0.5)):
                    torch.manual_seed(7)
                    x = net.generate(diffusion_sde=dsde, encoder_hidden_states=enc.last_hidden_state, proprio=p["proprio"],
                                     attention_mask=enc.attention_mask, steps=args.val_sample_steps,
                                     sample_temperature=temp).float()
                    score(name, to_wpt(x, p["dt"]), p)
        R = {k: np.concatenate(v) for k, v in rows.items()}
        act = R["tier"] > 0
        det = act & (R["straight/viol"] > 0)
        subsets = {"all_active": act, "straight_line_violates": det, "straight_line_clear": act & ~det,
                   "goal_in_buffer": act & (R["goal_in_buf"] > 0)}
        names = sorted({k.split("/")[0] for k in R if "/" in k})
        summ = {sn: {"n": int(m.sum()), **{nm: {met: float(R[f"{nm}/{met}"][m].mean()) if m.any() else None
                                                for met in ("viol", "viol_corr", "depth_m", "ade_m", "goal_err_m")}
                                           for nm in names}} for sn, m in subsets.items()}
        os.makedirs(os.path.dirname(os.path.abspath(args.diag_out)), exist_ok=True)
        np.savez(args.diag_out + ".npz", **{k.replace("/", "__"): v for k, v in R.items()})
        with open(args.diag_out + ".json", "w") as fh:
            json.dump(summ, fh, indent=1)
        for sn, d in summ.items():
            live_print(f"[DIAG] subset {sn} n={d['n']}")
            for nm in names:
                m = d[nm]
                live_print(f"[DIAG]   {nm:18s} viol {m['viol']:.3f}  viol_corridor {m['viol_corr']:.3f}  depth "
                           f"{m['depth_m']:6.1f} m  ADE-to-teacher {m['ade_m']:6.1f} m  goal err {m['goal_err_m']:6.1f} m"
                           if m["viol"] is not None else f"[DIAG]   {nm}: empty")

    def run_guide_eval():
        ema.apply_shadow(model)
        model.eval()
        res = {}
        dump = None
        if args.guide_eval_dump:
            dump = {"scene_key": np.array([f"{os.path.basename(e['file_path'])}|{int(e['ego_id'])}|{int(e['start_frame'])}"
                                           for e in sel_ds.index_map])}
        for cfg in args.guide_configs.split(";"):
            spec = guidance.parse_spec(cfg)
            cfg = str(spec)
            for tag, net in (("model", model), ("base", ref)):
                t0 = time.time()
                rows = {} if dump is not None else None
                r = select_eval(net, args.select_G, spec, rows=rows)
                res[f"{tag}|{cfg}"] = r
                if dump is not None:
                    for k in ("goal_in_buffer", "tier_active"):
                        if k in dump and not np.array_equal(dump[k], rows[k]):
                            raise RuntimeError(f"per-scene {k} differs between evaluations: scene order not stable")
                        dump[k] = rows.pop(k)
                    dump.update({f"{tag}__{cfg}__{k}": v for k, v in rows.items()})
                    tmp = args.guide_eval_dump + ".tmp.npz"
                    np.savez_compressed(tmp, **dump)
                    os.replace(tmp, args.guide_eval_dump)
                live_print(f"[GUIDE] {tag:5s} guide {cfg:7s} safe_reach {r['safe_reach']:.3f} violation "
                           f"{r['violation']:.3f} reached {r['reached']:.3f} goal_err {r['goal_err_m']:.0f} m | strict SR "
                           f"{r['safe_reach_strict']:.3f} | goal_clear SR {r['by_scene']['goal_clear']['safe_reach']:.3f} "
                           f"goal_in_buffer SR {r['by_scene']['goal_in_buffer']['safe_reach']:.3f} ({time.time() - t0:.0f}s)")
                with open(args.guide_eval_out, "w") as fh:
                    json.dump(res, fh, indent=1)

    @torch.no_grad()
    def run_syn_audit():
        idx = list(range(mixed.n_real, mixed.n_real + mixed.n_syn))
        dl = DataLoader(Subset(data, idx), batch_size=128, num_workers=args.workers, collate_fn=variable_size_collate)
        cols = {k: [] for k in ("m_corr", "m_strict", "goal_in_buf", "tier", "g_clr")}
        for batch in dl:
            p = prepare(batch)
            mc, ms = plan_safety(p["tgt_wpt"], p)
            for k, v in (("m_corr", mc), ("m_strict", ms), ("goal_in_buf", p["goal_in_buf"]), ("tier", p["tier"]),
                         ("g_clr", p["bar_gclr"])):
                cols[k].append(v.float().cpu().numpy())
        ents = [data._syn_entry(j - mixed.n_real) for j in idx]
        out = {k: np.concatenate(v) for k, v in cols.items()}
        out["syn_id"] = np.array([e.get("syn_id", "") for e in ents])
        out["inserted"] = np.array([e.get("extra_land") is not None for e in ents])
        out["kind"] = np.array([str(e.get("kind")) for e in ents])
        np.savez(args.syn_audit_out, **out)
        act = out["tier"] > 0
        for nm, m in (("all", act), ("v5b", act & ~out["inserted"]), ("inserted", act & out["inserted"]),
                      ("detour", act & (out["kind"] == "detour")), ("goal_in_buf", act & (out["goal_in_buf"] > 0))):
            live_print(f"[AUDIT] {nm:12s} n={int(m.sum()):6d} teacher passes corridor rule {np.mean(out['m_corr'][m] >= 0):.3f}"
                       f"  within 10 m {np.mean(out['m_corr'][m] >= -10):.3f}  strict {np.mean(out['m_strict'][m] >= 0):.3f}")

    def export(state_dict, tag):
        w = state_dict["source_tag_embed.weight"]
        vec = w[TAG_ROW[tag]] if tag in TAG_ROW else torch.zeros_like(w[0])
        return bake_tag(state_dict, vec)

    def standard_ckpt(epoch, tag=TAG_SYN):
        raw_sd = _checkpoint_value_to_cpu(model.state_dict())
        ema_sd = _checkpoint_value_to_cpu(ema.state_dict())
        ema_full = dict(raw_sd)
        ema_full.update(ema_sd["shadow"])
        ema_std = export(ema_full, tag)
        names = {n for n, p_ in DpVlaModel(config).named_parameters() if p_.requires_grad}
        return {"epoch": epoch, "model": export(raw_sd, tag),
                "ema": {"decay": ema_sd["decay"], "shadow": {k: v for k, v in ema_std.items() if k in names}},
                "checkpoint_contract": checkpoint_metadata(), "map_mode": "local_tiles",
                "map_crop_radius_m": args.map_crop_radius_m, "map_tile_m": args.map_tile_m,
                "source_tag_baked": TAG_NAMES[tag], "init_from": init_from, "midtrain_v2": vars(args),
                "land_map": bool(model.has_land_map), "ego_size": bool(model.has_ego_size)}

    snap_dir = args.snapshot_dir or (os.path.realpath(args.weight_dir).rstrip(os.sep) + "_snapshots")

    def save(epoch, val):
        if not is_main:
            return
        path = os.path.join(args.weight_dir, f"v2_epoch_{epoch}.pt")
        torch.save({"model": _checkpoint_value_to_cpu(model.state_dict()), "ema": _checkpoint_value_to_cpu(ema.state_dict()),
                    "optimizer": _checkpoint_value_to_cpu(optimizer.state_dict()), "v2_state": state,
                    "init_from": init_from, "args": vars(args), "checkpoint_contract": checkpoint_metadata()},
                   path + ".tmp")
        os.replace(path + ".tmp", path)
        for old in glob.glob(os.path.join(args.weight_dir, "v2_epoch_*.pt")):
            if old != path:
                os.remove(old)
        os.makedirs(snap_dir, exist_ok=True)
        exports = [(TAG_SYN, "")] + ([(TAG_WAYPOINT, "_waypoint")] if pool_has_waypoint() else [])
        if (args.snapshot_every and epoch % args.snapshot_every == 0) or epoch == args.epochs:
            for tg, sfx in exports:              # atomic, like checkpoint_best: a killed job leaves no half file
                snap_p = os.path.join(snap_dir, f"checkpoint_epoch_{epoch}{sfx}.pt")
                torch.save(standard_ckpt(epoch, tg), snap_p + ".tmp")
                os.replace(snap_p + ".tmp", snap_p)
        if state["best_epoch"] == epoch:
            for tg, sfx in exports:
                tmp_p = os.path.join(snap_dir, f"checkpoint_best{sfx}.pt.tmp")
                torch.save(standard_ckpt(epoch, tg), tmp_p)
                os.replace(tmp_p, os.path.join(snap_dir, f"checkpoint_best{sfx}.pt"))
        with open(os.path.join(snap_dir, "history.jsonl"), "a") as fh:
            fh.write(json.dumps({"epoch": epoch, "val": val, "train": state["history"][-1] if state["history"] else None,
                                 "syn_draws_per_window": state["syn_draws"] / max(n_syn_train, 1)}) + "\n")

    if is_main:
        live_print(f"[V2] real train windows {mixed.n_real} (eval hold-out excluded: {len(hold_rows)}), synthetic "
                   f"{len(pool)} ({n_syn_train} train / {int(sval.sum())} val), steps/epoch {len(loader)}, "
                   f"lambda_kl {args.lambda_kl} lambda_bar {args.lambda_bar} lambda_sp {args.lambda_sp}, early stop on "
                   f"{es_metric}")
        if state["epoch"] == 0:
            v0 = validate()
            live_print(f"[V2] epoch 0 (= base) val {json.dumps(v0)}")

    if args.guide_eval_out or args.syn_audit_out:
        if is_main:
            run_guide_eval() if args.guide_eval_out else run_syn_audit()
        if distributed:
            dist.barrier()
        return

    if args.diag_out:
        if is_main:
            run_diag()
        if distributed:
            dist.barrier()
        return

    end_epoch = args.epochs
    if state.get("early_stopped"):      # 2026-12-23: chain parts (afterany) resume after an early stop -> nothing to do
        end_epoch = state["epoch"]
        if is_main:
            live_print(f"[V2] run already early-stopped at epoch {state['early_stopped']} (best epoch "
                       f"{state['best_epoch']}); not training further")
    for epoch in range(state["epoch"], end_epoch):
        # synthetic pool growth + reuse caps
        if args.synthetic_live and epoch > 0:
            if pool.sync():
                sw, sval = syn_weights()
                n_syn_train = int((~sval).sum())
                sampler.update(len(pool), sw)
        remaining = max(0.0, args.syn_total_reuse * n_syn_train - state["syn_draws"])
        epochs_left = args.epochs - epoch
        frac_cap = min(args.syn_frac, args.syn_max_reuse * n_syn_train / sampler.total_size,
                       remaining / epochs_left / sampler.total_size)
        sampler.target_frac = frac_cap
        sampler.max_reuse = None
        sampler.update(len(pool), sampling_weights(sw, cur_clock(epoch)))
        sampler.set_epoch(epoch)
        draws = sampler.syn_frac * sampler.total_size
        model.train()
        ref.eval()
        sums = {k: 0.0 for k in ("loss", "sup", "kl", "bar", "viol_pred", "kl_mask_off", "n_syn", "n_real",
                                 "syn_kink", "goal_in_buf", "cur_l1", "cur_l2", "map_err")}
        steps_in_epoch = len(loader) if not args.max_steps_per_epoch else min(len(loader), args.max_steps_per_epoch)
        t0 = time.time()
        for step, batch in enumerate(loader, 1):
            if args.max_steps_per_epoch and step > args.max_steps_per_epoch:
                break
            gstep = state["global_step"]
            lr = lr_at(epoch + step / steps_in_epoch)
            if gstep < args.warmup_steps:
                lr *= (gstep + 1) / args.warmup_steps
            for grp in optimizer.param_groups:
                grp["lr"] = lr * grp.get("lr_mult", 1.0)
            batch = augment(batch)
            p = prepare(batch)
            B, is_syn = p["B"], p["is_syn"]
            xt, t, _ = dsde.sample(p["x0"])
            syn_tag = torch.where(p["goal_override"], torch.full((B,), TAG_WAYPOINT, device=device),
                                  torch.full((B,), TAG_SYN, device=device))
            tags = torch.where(is_syn, syn_tag,
                               torch.multinomial(torch.tensor(kl_p, device=device), B, replacement=True))
            tags = torch.where(is_syn & (torch.rand(B, device=device) < args.tag_dropout),
                               torch.full_like(tags, TAG_NULL), tags)
            with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                enc = encode(model, p, tags)
                pred = predict(ddp, enc, xt, t, p)
                with torch.no_grad():
                    real_rows = ~is_syn
                    pred_ref = torch.zeros_like(pred)
                    if real_rows.any():
                        enc_ref = encode(ref, p, None)
                        pred_ref = predict(ref, enc_ref, xt, t, p)
            tagger.tags = None
            wpt = to_wpt(pred, p["dt"])
            wpt_bar = wpt if args.bar_grad_window == 3 else normalized_velocity_to_physical_waypoints(
                pred, state_norm, p["dt"], detach_window_size=args.bar_grad_window)
            ctime = cur_clock(epoch) + step / steps_in_epoch
            w_sup = (is_syn & p["z_ok"]).float()
            if args.curriculum_mode in ("loss", "both"):
                w_sup = w_sup * cur_weights(p["cur_level"], ctime)
            l_x0 = ((pred - p["x0"]) ** 2).mean(dim=(1, 2))
            l_wpt = (((wpt - p["tgt_wpt"]) / 100.0) ** 2).mean(dim=(1, 2))
            # waypoint rows: the goal is the A* waypoint, not where the label ends -> no endpoint anchor
            l_goal = (((wpt[:, -1] - p["goal_phys"]) / 100.0) ** 2).mean(dim=-1) * (~p["goal_override"]).float()
            sup = (w_sup * (l_x0 + args.w_wpt * l_wpt + args.w_goal * l_goal)).sum() / w_sup.sum().clamp_min(1.0)
            m = (real_rows & p["z_ok"]).float()
            if args.kl_mask == "ref_sample":
                with torch.no_grad():
                    ref_viol = torch.zeros(B, dtype=torch.bool, device=device)
                    if real_rows.any():
                        ii = real_rows.nonzero(as_tuple=True)[0]
                        am = enc_ref.attention_mask
                        with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                            rs = ref.generate(diffusion_sde=dsde, encoder_hidden_states=enc_ref.last_hidden_state[ii],
                                              proprio=p["proprio"][ii], attention_mask=None if am is None else am[ii],
                                              steps=args.kl_mask_steps, sample_temperature=0.5)
                        _, v_ii = barrier_terms(to_wpt(rs.float(), p["dt"][ii]), p["sdf"][ii], args.sdf_half,
                                                args.sdf_cell, p["L_eff"][ii], p["tier_bar"][ii], args.barrier_subpoints,
                                                goal_xy=p["goal_phys"][ii], goal_clr=p["bar_gclr"][ii])
                        ref_viol[ii] = v_ii
                kl_off = ref_viol & real_rows
                m = m * (~ref_viol).float()
            elif args.kl_mask == "ref_unsafe":
                with torch.no_grad():
                    _, ref_viol = barrier_terms(to_wpt(pred_ref, p["dt"]), p["sdf"], args.sdf_half, args.sdf_cell, p["L_eff"],
                                                p["tier_bar"], args.barrier_subpoints, goal_xy=p["goal_phys"],
                                                goal_clr=p["bar_gclr"])
                kl_off = ref_viol & real_rows
                m = m * (~ref_viol).float()
            else:
                kl_off = torch.zeros_like(real_rows)
            l_kl = ((pred - pred_ref) ** 2).mean(dim=(1, 2))
            kl = (m * l_kl).sum() / (real_rows & p["z_ok"]).float().sum().clamp_min(1.0)
            bar_row, viol = barrier_terms(wpt_bar, p["sdf"], args.sdf_half, args.sdf_cell, p["L_eff"], p["tier_bar"],
                                          args.barrier_subpoints, per_waypoint=args.barrier_norm == "waypoints",
                                          goal_xy=p["goal_phys"], goal_clr=p["bar_gclr"])
            alpha2 = sde.marginal_alpha(t) ** 2
            bar = (alpha2 * bar_row * p["z_ok"].float()).sum() / B
            loss = sup + args.lambda_kl * kl + args.lambda_bar * bar
            if theta0 is not None:
                loss = loss + args.lambda_sp * sum(((q - q0) ** 2).sum() for q, q0 in zip(model.parameters(), theta0))
            if not _all_ranks_finite(torch.isfinite(loss), device, distributed):
                optimizer.zero_grad(set_to_none=True)
                continue
            if (args.log_grad_split_every and not distributed and step % args.log_grad_split_every == 0):
                params = [q for q in model.parameters() if q.requires_grad]
                norms = {}
                for name, term in (("sup", sup), ("kl", args.lambda_kl * kl), ("bar", args.lambda_bar * bar)):
                    gr = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
                    norms[name] = float(torch.sqrt(sum((gg.float() ** 2).sum() for gg in gr if gg is not None)))
                live_print(f"[V2-GRAD] step {step} sup {norms['sup']:.4f} kl {norms['kl']:.4f} bar {norms['bar']:.4f}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            state["global_step"] += 1
            sums["loss"] += float(loss)
            sums["sup"] += float(sup)
            sums["kl"] += float(kl)
            sums["bar"] += float(bar)
            sums["viol_pred"] += float(viol.float().mean())
            sums["kl_mask_off"] += float(kl_off.float().sum()) / max(1, int(real_rows.sum()))
            sums["n_syn"] += float(is_syn.sum())
            sums["n_real"] += float(real_rows.sum())
            sums["syn_kink"] += float(p["syn_kink"].sum())
            sums["goal_in_buf"] += float((p["goal_in_buf"] & real_rows).sum())
            sums["map_err"] += float(p["map_err"].sum())
            sums["cur_l1"] += float((is_syn & (p["cur_level"] == 1)).sum())
            sums["cur_l2"] += float((is_syn & (p["cur_level"] == 2)).sum())
            if is_main and step % 50 == 0:
                live_print(f"[V2] ep {epoch + 1} step {step}/{steps_in_epoch} loss {sums['loss'] / step:.4f} sup "
                           f"{sums['sup'] / step:.4f} kl {sums['kl'] / step:.4f} bar {sums['bar'] / step:.5f} "
                           f"x0hat-viol {sums['viol_pred'] / step:.3f} kl-masked {sums['kl_mask_off'] / step:.3f} "
                           f"lr {lr:.2e} {step / (time.time() - t0):.2f} it/s")
        n = max(1, min(step, steps_in_epoch))
        state["syn_draws"] += draws if not args.max_steps_per_epoch else sums["n_syn"] * world
        train_rec = {k: sums[k] / n for k in ("loss", "sup", "kl", "bar", "viol_pred", "kl_mask_off")}
        train_rec.update(epoch=epoch + 1, syn_share=sums["n_syn"] / max(1.0, sums["n_syn"] + sums["n_real"]),
                         syn_kink_dropped=sums["syn_kink"] / max(1.0, sums["n_syn"]),
                         real_goal_in_buffer=sums["goal_in_buf"] / max(1.0, sums["n_real"]),
                         real_map_error_dropped=sums["map_err"] / max(1.0, sums["n_real"]))
        if cur_e is not None:
            train_rec.update(cur_level1_share=sums["cur_l1"] / max(1.0, sums["n_syn"]),
                             cur_level2_share=sums["cur_l2"] / max(1.0, sums["n_syn"]),
                             cur_w=[float(v) for v in cur_weights(torch.tensor([0.0, 1.0, 2.0]), cur_clock(epoch) + 1.0)],
                             cur_clock=cur_clock(epoch))
        state["history"].append(train_rec)
        state["epoch"] = epoch + 1
        val = None
        stop = torch.zeros(1, device=device)
        if is_main:
            val = validate()
            if es_metric == "safe_reach":
                score = -val.get("select", {}).get("safe_reach", float("-inf"))
            else:
                score = val.get("syn", {}).get("ade_m" if es_metric == "ade" else "x0_mse", float("inf"))
            if args.curriculum_gate and cur_e is not None:
                ct = float(state["cur_t"])
                fr = 0 if ct < cur_e[0] else (1 if ct < cur_e[1] else 2)
                sv = val.get("syn", {})
                n_fr = sv.get(f"n_L{fr}", 0)
                passed = n_fr == 0 or sv.get(f"viol_L{fr}", 1.0) <= sv.get(f"viol_ref_L{fr}", 0.0) + args.gate_tol
                state["cur_t"] = ct + (1.0 if passed else args.gate_creep)
                live_print(f"[V2] curriculum gate: frontier level {fr} (n={n_fr}) viol {sv.get(f'viol_L{fr}', float('nan')):.4f}"
                           f" vs base {sv.get(f'viol_ref_L{fr}', float('nan')):.4f} -> {'pass' if passed else 'hold'}, "
                           f"clock {ct:.2f} -> {state['cur_t']:.2f}")
            else:
                state["cur_t"] = float(epoch + 1)
            if score < state["best_val"] - 1e-5:
                state["best_val"], state["best_epoch"], state["bad_epochs"] = score, epoch + 1, 0
            else:
                state["bad_epochs"] += 1
            live_print(f"[V2] END epoch {epoch + 1}: train {json.dumps(train_rec)} | val {json.dumps(val)} | "
                       f"syn passes {state['syn_draws'] / max(n_syn_train, 1):.2f} | real pass "
                       f"{(epoch + 1) * args.epoch_size * (1 - args.syn_frac) / max(len(real.index_map), 1):.3f} | best epoch "
                       f"{state['best_epoch']} (patience {state['bad_epochs']}/{args.patience})")
            gate_done = not args.curriculum_gate or cur_e is None or state["cur_t"] >= cur_e[1] + 5
            if args.patience and epoch + 1 >= args.min_epochs and gate_done and state["bad_epochs"] >= args.patience:
                stop[0] = 1
                state["early_stopped"] = epoch + 1      # persisted by save(): a resubmitted chain part must not train on
        save(epoch + 1, val)
        if distributed:
            dist.broadcast(stop, src=0)
            ct_t = torch.tensor([float(state["cur_t"])], device=device)
            dist.broadcast(ct_t, src=0)                     # competence clock: rank 0 decides, all ranks follow
            state["cur_t"] = float(ct_t.item())
            dist.barrier()
        if stop.item():
            if is_main:
                live_print(f"[V2] early stop at epoch {epoch + 1}: syn-val did not improve for {args.patience} epochs; "
                           f"best epoch {state['best_epoch']} (snapshot checkpoint_best.pt)")
                torch.save(standard_ckpt(epoch + 1), os.path.join(snap_dir, f"checkpoint_epoch_{epoch + 1}.pt"))
            break
    if is_main:
        live_print("[V2] done")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
