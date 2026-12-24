#!/usr/bin/env python3
"""Model-rollout synthetic detours (2026-12-20).

Curates a SEPARATE dataset of land detours driven by the base diffusion model itself, following the
roadmap logic of avoid_cheap/inference_apf_astar.py (A* + APF route, model gets the A* waypoint as an
intermediate goal, receding horizon, unsafe transitions rejected and the route replanned):

  1. seed = a real AIS window (15 real history frames) whose history is clear of land (half-beam margin)
     and whose start is in water (buffer-rule tier > 0);
  2. far goal BEHIND LAND: the straight line anchor -> goal crosses raw land, the goal is in open water
     (clear of hull radius + rule buffer + 20 m) and A* (CoastlineGraphPlanner, APF edge cost, built with
     the teacher buffer) finds a route.  Goals come first from the ship's own later track (real detours),
     then from random bearings/distances;
  3. closed loop: every ``--action-horizon`` steps the model is conditioned on the next A* waypoint
     (farthest visible route node within ``--route-lookahead`` m, capped at ``--local-goal-m``), samples 15
     actions in the fixed anchor frame, and the first ``--action-horizon`` are executed.  A step that breaks
     the buffer rule (hull-radius + B of the start tier) is rejected: the route is replanned from the current
     position and the model resamples.  Optional backward-step projection (``--route-progress``), as in
     inference_apf_astar, is counted;
  4. a rollout is kept only if it reaches the goal, never breaks the buffer rule, touches no ship, stays
     within the step budget and needs few projections.

Output (``--out-dir``): rollouts_<prefix>.jsonl, one accepted rollout per line:
  src, ego, start (index into the ego's ordered states; frames start..start+14 = real history), dt, L, W, L_eff,
  tier, rule_B, goal, goal_kind, route (A* at the start), traj (rows x, y, orientation, velocity, velocityY,
  yawRate in the scenario's stored nautical convention, like synth_apf_astar ``fut``), stage_targets (A* target
  per executed step), stats.  Training windows are slid over [real history] + traj later; both the far goal and
  the per-step A* target are stored so the trainer can choose.
stats_<prefix>.json: counters of every rejection reason.
"""
import argparse
import json
import math
import os
import random
import sys
import time
import zlib

import numpy as np
import torch

from .astar_planner import CoastlineGraphPlanner
from .buffer_rule import K_CONF, effective_length, effective_width, hull_radius, required_buffer, \
    tier_from_start_clearance
from .checkpoint_contract import SCENARIO_SWAY_SIGN, SCENARIO_YAW_RATE_SIGN
from .inference_direct import (_build_scene_tensors, _load_model, _make_state, _state_at_time,
                               check_collisions_at_step, get_ship_polygon, transform_to_egocentric,
                               transform_to_world)
from .preparedataset import (AISScenarioDataset, _obstacle_geometry, _ordered_states, _state_time_step,
                             history_crosses_land, history_margin_m)
from .synth_apf_astar import cropped_scenario, is_holdout
from .utils import clamp_normalized_goal, normalize_xy

OBS, PRED = 15, 15


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _r(v, n=2):
    return round(float(v), n)


class RouteGuide:
    """A* route + waypoint selection, ported from avoid_cheap roadmap_inference._VisibilityRoadmapGuidance
    (policy of inference_apf_astar: no turn-room target, lookahead to the farthest visible route node)."""

    def __init__(self, planner, start, goal, lookahead_m, tol_m, fallback=None):
        self.planner, self.goal = planner, np.asarray(goal, float)
        self.lookahead, self.tol = float(lookahead_m), float(tol_m)
        self.path, self.idx, self.replans = None, 1, 0
        self.fallback, self.fallback_used = fallback, False     # callable -> planner at the rule buffer B
        if not self._plan(start):
            raise ValueError("no route")
        self.initial = [list(map(float, p)) for p in self.path]

    def _use_fallback(self):
        if self.fallback is None or self.fallback_used:
            return False
        try:
            self.planner = self.fallback()
        except Exception:
            return False
        self.fallback_used = True
        return True

    def _plan(self, pos):
        path = self.planner.plan(np.asarray(pos, float), self.goal)
        if path is None:
            return False
        path = [np.asarray(p, float) for p in path]
        if any(not self.planner.transition_is_clear(a, b) for a, b in zip(path, path[1:])):
            return False
        self.path, self.idx = path, min(1, len(path) - 1)
        return True

    def replan(self, pos):
        """Reconnect from ``pos``; when the ship is inside the (1+extra) B teacher buffer the teacher planner has
        no start node, so switch once to the planner built at the rule buffer B."""
        ok = self._plan(pos) or (self._use_fallback() and self._plan(pos))
        self.replans += int(ok)
        return ok

    def carrot(self, pos, tgt, dist):
        """Point ``dist`` along pos -> tgt -> later route nodes (the goal itself if closer): the model goal."""
        pos, tgt = np.asarray(pos, float), np.asarray(tgt, float)
        if float(np.linalg.norm(self.goal - pos)) <= dist:
            return self.goal.copy()
        chain = [pos, tgt]
        k = next((j for j in range(len(self.path)) if np.allclose(self.path[j], tgt)), None)
        if k is not None:
            chain += [np.asarray(p, float) for p in self.path[k + 1:]]
        left = float(dist)
        for a, b in zip(chain, chain[1:]):
            seg = float(np.linalg.norm(b - a))
            if seg >= left and seg > 1e-9:
                return a + (b - a) * (left / seg)
            left -= seg
        return chain[-1].copy()

    def target(self, pos):
        """Route target (unclamped) for the model, or None when the route is lost and cannot be rebuilt."""
        pos = np.asarray(pos, float)
        pts = self.path
        if len(pts) <= 1:
            return self.goal.copy()
        while self.idx < len(pts) - 1:
            prev, wp = pts[max(0, self.idx - 1)], pts[self.idx]
            d = wp - prev
            passed = bool(np.dot(pos - wp, d) >= 0.0) if np.linalg.norm(d) > 1e-9 else False
            if np.linalg.norm(wp - pos) <= self.tol or passed:
                self.idx += 1
                continue
            break
        tgt, vis, acc = pts[self.idx], None, 0.0
        for j in range(self.idx, len(pts)):
            acc += float(np.linalg.norm(pts[j] - (pos if j == self.idx else pts[j - 1])))
            if j > self.idx and acc > self.lookahead:
                break
            if self.planner.segment_is_clear(pos, pts[j]):
                vis = pts[j]
        if vis is not None:
            tgt = vis
        if not self.planner.segment_is_clear(pos, tgt):
            if not self.replan(pos):
                return None
            tgt = self.path[self.idx]
        return np.asarray(tgt, float).copy()


def land_obstacle(scenario, ring):
    """A CommonOcean land StaticObstacle from a polygon ring (inserted training-only island)."""
    from commonocean.scenario.obstacle import ObstacleType, StaticObstacle
    from commonroad.geometry.shape import Polygon as CrPolygon
    from commonroad.scenario.state import CustomState
    ring = np.asarray(ring, float)
    if np.linalg.norm(ring[0] - ring[-1]) > 1e-6:
        ring = np.vstack([ring, ring[:1]])
    return StaticObstacle(scenario.generate_object_id(), ObstacleType.LAND, CrPolygon(ring),
                          CustomState(time_step=0, position=ring[:-1].mean(axis=0), orientation=0.0))


def kink_steps(path, headings, dt, max_jump_deg, max_slip_deg):
    """Steps with a one-step course change > max_jump or a course-heading gap > max_slip (moving steps, >= 1 m/s).
    path: (N, 2) positions, headings: (N,) heading at each position.  Same convention as build_rollout_pool:
    step i (i -> i+1) is compared with the heading at i, jumps between consecutive moving steps."""
    stp = np.diff(np.asarray(path, float), axis=0)
    moving = np.linalg.norm(stp, axis=1) / dt >= 1.0
    cog = np.arctan2(stp[:, 1], stp[:, 0])
    slip = np.degrees(np.abs(wrap(cog - np.asarray(headings, float)[:-1]))) * moving
    jump = np.r_[0.0, np.degrees(np.abs(wrap(np.diff(cog)))) * (moving[1:] & moving[:-1])]
    return (slip > max_slip_deg) | (jump > max_jump_deg)


def island_ahead(rng, anchor, course, hist, L_eff, B, start_B, agents, real_land, args):
    """Training-only island across the ship's current course (plan v2, 2026-12-21): a goal 1.2-2.5 km ahead on the
    course +- jitter, synth_apf_astar.make_island across the anchor -> goal line, and in addition: the straight
    constant-course line (to the goal's distance, capped at 1.5 km) must reach at least half the buffer into the
    island, the island is mostly water (< 20 % overlap with real land) and the goal is clear of real land.
    Returns (polygon, goal, reason)."""
    from shapely.geometry import LineString, Point
    from .synth_apf_astar import make_island
    r_h = hull_radius(L_eff)
    reason = "island_none"
    for _ in range(args.island_tries):
        D = rng.uniform(args.island_goal_min_m, args.island_goal_max_m)
        b = course + math.radians(rng.uniform(-args.island_jitter_deg, args.island_jitter_deg))
        goal = np.asarray(anchor, float) + D * np.array([math.cos(b), math.sin(b)])
        if real_land is not None and float(real_land.distance(Point(*goal))) < r_h + B + 20.0:
            reason = "island_goal_land"
            continue
        poly, why = make_island(rng, anchor, goal, hist, L_eff, B, agents, tries=8, start_B=start_B)
        if poly is None:
            reason = "island_" + why
            continue
        straight = LineString([tuple(anchor), tuple(np.asarray(anchor, float) + min(D, 1500.0)
                                                   * np.array([math.cos(course), math.sin(course)]))])
        if poly.distance(straight) - r_h > 0.5 * B:
            reason = "island_not_ahead"
            continue
        if real_land is not None and poly.intersects(real_land) and \
                poly.intersection(real_land).area > 0.2 * poly.area:
            reason = "island_on_land"
            continue
        return poly, goal, "ok"
    return None, None, reason


DOT_SEEN_M = 449.0       # the trainer clamps goals to norm 4.5 x 100 m: the model never sees a goal farther than this


def dot_island(rng, anchor, course, hist, L_eff, B, start_B, agents, real_land, Lw, args):
    """Plan v3 (2026-12-22): a small training-only island ON the straight line from the ship to its goal, close
    enough that the goal AS THE MODEL SEES IT (the far goal clamped to DOT_SEEN_M on the same bearing) lies in free
    water behind the island: the line start -> seen goal crosses land and the ship has to go round it.
    Goal bearing = course + delta (|delta| <= --dot-max-delta; |delta| >= 25 deg: the bow does not point at the
    island).  Island: radius U(--dot-r-min, --dot-r-max) m, elongation 1-2, smooth star-shaped outline; its near edge
    >= (1 + teacher_extra) B + r_h + 15 m from the ship (the A* start clearance) and its far edge such that the seen
    goal is >= B + r_h + 15 m from it.  Only small rule buffers fit (2.5 B + 2 r_h + 2 r + 30 <= DOT_SEEN_M, i.e.
    B ~ 100-130 m), else 'dot_infeasible'; the ship must reach the island inside one window (15 v dt >= centre
    distance + r).  The far (A*) goal continues on the bearing to --dot-goal-min/max-m (just past the island).  History / other ships
    off the island, < 20 % on real land, goals clear of real land.  Returns (polygon, far_goal, reason, info)."""
    from shapely.geometry import LineString, MultiPoint, Point, Polygon
    r_h = hull_radius(L_eff)
    off = B + r_h
    near = (1.0 + args.teacher_extra) * B + r_h + 15.0
    room = DOT_SEEN_M - (off + 15.0) - near                 # line length available for the island
    if room < 2.0 * args.dot_r_min:
        return None, None, "dot_infeasible", None
    hist_geom = LineString([tuple(p) for p in hist]) if len(hist) > 1 else Point(*hist[0])
    agent_geom = MultiPoint([tuple(p) for p in agents]) if len(agents) else None
    reason = "dot_none"
    a0 = np.asarray(anchor, float)
    phi = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    for _ in range(args.island_tries):
        r = rng.uniform(args.dot_r_min, min(args.dot_r_max, room / 2.0))
        d_c = rng.uniform(near + r, DOT_SEEN_M - off - 15.0 - r)
        if Lw < d_c + r:
            reason = "dot_too_slow"
            continue
        delta = math.radians(rng.uniform(-args.dot_max_delta, args.dot_max_delta))
        b = course + delta
        u = np.array([math.cos(b), math.sin(b)])
        seen = a0 + DOT_SEEN_M * u
        far = a0 + rng.uniform(args.dot_goal_min_m, args.dot_goal_max_m) * u
        c = a0 + d_c * u
        elong, psi = rng.uniform(1.0, 2.0), rng.uniform(0.0, math.pi)
        k1, k2, p1, p2 = rng.uniform(0, 0.12), rng.uniform(0, 0.08), rng.uniform(0, 6.3), rng.uniform(0, 6.3)
        rad = 1.0 + k1 * np.cos(3 * phi + p1) + k2 * np.cos(5 * phi + p2)
        ex, ey = r * math.sqrt(elong) * rad * np.cos(phi), r / math.sqrt(elong) * rad * np.sin(phi)
        cp, sp = math.cos(psi), math.sin(psi)
        poly = Polygon(np.c_[c[0] + cp * ex - sp * ey, c[1] + sp * ex + cp * ey])
        if not poly.is_valid or poly.is_empty:
            reason = "dot_invalid"
            continue
        if poly.distance(Point(*a0)) < near:
            reason = "dot_start_close"
            continue
        if poly.distance(Point(*seen)) < off + 15.0:
            reason = "dot_goal_close"
            continue
        if not poly.intersects(LineString([tuple(a0), tuple(seen)])):
            reason = "dot_off_line"
            continue
        if poly.distance(hist_geom) < r_h + 15.0 or (agent_geom is not None and poly.distance(agent_geom) < 30.0):
            reason = "dot_hits_traffic"
            continue
        if real_land is not None:
            if poly.intersects(real_land) and poly.intersection(real_land).area > 0.2 * poly.area:
                reason = "dot_on_land"
                continue
            if min(float(real_land.distance(Point(*seen))), float(real_land.distance(Point(*far)))) < off + 20.0:
                reason = "dot_goal_land"
                continue
        return poly, far, "ok", {"r": round(r, 1), "delta_deg": round(math.degrees(delta), 1), "d_c": round(d_c, 1),
                                 "seen_goal": [round(float(seen[0]), 1), round(float(seen[1]), 1)],
                                 "Lw": round(Lw, 1), "bow_clear_geom": bool(abs(math.degrees(delta)) >= 25.0)}
    return None, None, reason, None


def body_state_row(pos, theta, v_world):
    """(x, y, orientation, velocity, velocityY, yawRate-placeholder) with body velocities in the stored
    nautical convention (sway +starboard) from a world velocity and CCW heading."""
    c, s = math.cos(theta), math.sin(theta)
    u = c * v_world[0] + s * v_world[1]
    v = -s * v_world[0] + c * v_world[1]
    return u, SCENARIO_SWAY_SIGN * v


def land_on_line_m(land, a, b):
    from shapely.geometry import LineString
    try:
        return float(land.intersection(LineString([tuple(a), tuple(b)])).length)
    except Exception:
        return 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--use-ema", type=int, default=0, help="load the EMA shadow of a full checkpoint")
    ap.add_argument("--index-cache", default=None)
    ap.add_argument("--seed-keys", default=None, help="JSON list of [file, ego, start] or 'real:file:ego:start'")
    ap.add_argument("--exclude-files", default=None, help="text file of scenario basenames to skip")
    ap.add_argument("--shard-after-filter", type=int, default=0,
                    help="1: split windows into shards after the file-partition / window-stride filters (round-robin on the "
                         "filtered list). 0 (legacy): shard by index_map position first, which with --window-stride and an "
                         "even --num-shards leaves some shards with no seed windows")
    ap.add_argument("--file-mod", type=int, default=0, help="with --file-rem: keep files with md5(name) %% mod == rem")
    ap.add_argument("--file-rem", type=int, default=0)
    ap.add_argument("--file-rems", default=None,
                    help="with --file-mod: a set of remainders, e.g. '2,4,6-10' (island runs: never the bench rems)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--name-prefix", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-frac", type=float, default=0.3, help="same file hold-out as synth_apf_astar")
    ap.add_argument("--max-rollouts", type=int, default=10 ** 9, help="accepted rollouts per shard")
    ap.add_argument("--max-windows", type=int, default=10 ** 9, help="seed windows tried per shard")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--window-stride", type=int, default=30, help="use 1 window per this many frames per ego")
    ap.add_argument("--window-offset", type=int, default=0,
                    help="keep windows with start_frame %% stride == offset (top-up runs on windows a first run skipped)")
    ap.add_argument("--goals-per-window", type=int, default=1, help="accepted rollouts per seed window")
    ap.add_argument("--goal-tries", type=int, default=3, help="model rollouts per seed window")
    ap.add_argument("--max-plans", type=int, default=8, help="A* goal candidates planned per seed window")
    ap.add_argument("--goal-min-m", type=float, default=1200.0)
    ap.add_argument("--goal-max-m", type=float, default=5000.0)
    ap.add_argument("--real-goal-min-m", type=float, default=500.0, help="min distance of a real-track goal")
    ap.add_argument("--min-land-on-line-m", type=float, default=20.0)
    ap.add_argument("--real-goal-offsets", default="45,60,90,120,180,240",
                    help="frames after the anchor whose real position is tried as a goal first")
    ap.add_argument("--random-goal-samples", type=int, default=40)
    ap.add_argument("--max-bearing-deg", type=float, default=100.0, help="random goal bearing vs course")
    ap.add_argument("--max-route-ratio", type=float, default=2.0,
                    help="reject a goal whose A* route is longer than this x the straight distance (loops)")
    ap.add_argument("--teacher-extra", type=float, default=0.5, help="A* buffer = (1+x) * rule B")
    ap.add_argument("--route-lookahead", type=float, default=1250.0)
    ap.add_argument("--local-goal-m", type=float, default=450.0,
                    help="cap of the model goal distance (= 15 x dt x real history speed); training clamp 450 m")
    ap.add_argument("--action-horizon", type=int, default=5)
    ap.add_argument("--diffusion-steps", type=int, default=6)
    ap.add_argument("--arrival-m", type=float, default=200.0)
    ap.add_argument("--route-progress", type=int, default=1, help="project backward steps (inference_apf_astar)")
    ap.add_argument("--max-progress-frac", type=float, default=0.1)
    ap.add_argument("--max-consecutive-rejects", type=int, default=8)
    ap.add_argument("--max-drift-deg", type=float, default=60.0, help="heading vs course limit for the flip check")
    ap.add_argument("--max-dspeed", type=float, default=3.0, help="max speed change per step (m/s)")
    ap.add_argument("--slow-factor", type=float, default=0.6, help="model goal distance x this after a rejected step")
    ap.add_argument("--start-slack-steps", type=float, default=2.0,
                    help="skip seeds whose start clearance beyond hull + B is under this many steps of travel")
    ap.add_argument("--budget-factor", type=float, default=2.5, help="step budget = factor x route / real speed")
    ap.add_argument("--insert-island", type=int, default=0,
                    help="1: insert a training-only island across the ship's course and plan around it (plan v2); "
                         "2: a small 'dot' island on the line to a window-scale goal so the goal is blocked inside "
                         "one window (plan v3)")
    ap.add_argument("--dot-r-min", type=float, default=30.0, help="--insert-island 2: island radius range (m)")
    ap.add_argument("--dot-r-max", type=float, default=120.0)
    ap.add_argument("--dot-goal-min-m", type=float, default=600.0, help="--insert-island 2: far goal distance range")
    ap.add_argument("--dot-goal-max-m", type=float, default=900.0)
    ap.add_argument("--dot-max-delta", type=float, default=70.0, help="--insert-island 2: max goal bearing vs course")
    ap.add_argument("--island-tries", type=int, default=12)
    ap.add_argument("--island-goal-min-m", type=float, default=1200.0)
    ap.add_argument("--island-goal-max-m", type=float, default=2500.0)
    ap.add_argument("--island-jitter-deg", type=float, default=10.0, help="goal bearing vs current course")
    ap.add_argument("--max-jump", type=float, default=30.0, help="reject rollouts with a one-step course change > this")
    ap.add_argument("--max-slip", type=float, default=60.0, help="reject rollouts with a course-heading gap > this")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quiet", type=int, default=1)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    prefix = args.name_prefix or f"shard{args.shard:03d}"
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()) if args.quiet else contextlib.nullcontext():
        model, config, snorm, mnorm, sde, _ = _load_model(args.checkpoint, device, use_ema=bool(args.use_ema))
    if model.has_land_map:
        raise SystemExit("clearance-map checkpoints are not supported here (use the base model)")
    torch.manual_seed(args.seed * 1000 + args.shard)
    rng = random.Random(args.seed * 7919 + args.shard)

    ds = AISScenarioDataset(scenario_dir=args.scenario_dir, obs_frames=OBS, pred_frames=PRED, max_agents=10,
                            max_polylines=20, index_cache_file=args.index_cache)
    order = (list(range(len(ds.index_map))) if args.shard_after_filter
             else list(range(args.shard, len(ds.index_map), args.num_shards)))
    keyset = None
    if args.seed_keys:
        keyset = set()
        for k in json.load(open(args.seed_keys)):
            if isinstance(k, str):
                parts = k.split(":")
                k = parts[-3:]
            keyset.add((os.path.basename(str(k[0])), int(k[1]), int(k[2])))
        order = [i for i in order if (os.path.basename(str(ds.index_map[i]["file_path"])),
                                      int(ds.index_map[i]["ego_id"]), int(ds.index_map[i]["start_frame"])) in keyset]
    if args.exclude_files:  # scenario files another cluster's run already uses (disjoint datasets for merging)
        with open(args.exclude_files) as fh:
            excl = {os.path.basename(x.strip()) for x in fh if x.strip()}
        n0 = len(order)
        order = [i for i in order if os.path.basename(str(ds.index_map[i]["file_path"])) not in excl]
        print(f"[{prefix}] excluded {n0 - len(order)} windows from {len(excl)} listed files", flush=True)
    if args.file_mod > 1:   # deterministic file partition (md5, independent of the crc32 hold-out): disjoint runs
        import hashlib
        def _part(fp):
            return int(hashlib.md5(os.path.basename(str(fp)).encode()).hexdigest(), 16) % args.file_mod
        n0 = len(order)
        rems = {args.file_rem}
        if args.file_rems:
            rems = set()
            for tok in args.file_rems.split(","):
                lo_, _, hi_ = tok.strip().partition("-")
                rems.update(range(int(lo_), int(hi_ or lo_) + 1))
        order = [i for i in order if _part(ds.index_map[i]["file_path"]) in rems]
        print(f"[{prefix}] file partition {sorted(rems)}/{args.file_mod}: {len(order)} of {n0} windows", flush=True)
    if keyset is None:      # thin the overlapping windows: one start per --window-stride frames per (file, ego)
        order = [i for i in order if int(ds.index_map[i]["start_frame"]) % args.window_stride == args.window_offset]
    if args.shard_after_filter:
        order = order[args.shard::args.num_shards]
    rng.shuffle(order)
    print(f"[{prefix}] seed windows: {len(order)}", flush=True)

    S = {k: 0 for k in ("windows", "holdout", "bad_window", "history_on_land", "start_unclear", "start_near_buffer", "no_land",
                        "no_goal", "attempts", "rollouts", "no_route", "route_too_long", "accepted", "lost_route", "reject_stall",
                        "budget", "ship_contact", "too_many_projections", "speed_jump", "heading_flip", "goal_kind_real", "goal_kind_random",
                        "accepted_real", "accepted_random", "steps_rejected", "gens", "kink", "goal_kind_island",
                        "accepted_island")}
    out_f = open(os.path.join(args.out_dir, f"rollouts_{prefix}.jsonl"), "a")
    fail_f = open(os.path.join(args.out_dir, f"failed_{prefix}.jsonl"), "a")
    t0 = time.time()
    last_file, scenario = None, None
    n_acc = 0
    offsets = [int(v) for v in args.real_goal_offsets.split(",") if v.strip()]

    import shapely
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    from commonocean.common.file_reader import CommonOceanFileReader

    island_ob = None
    for i in order:
        if island_ob is not None:                     # training-only island of the previous seed window
            scenario.remove_obstacle(island_ob)
            island_ob = None
        if n_acc >= args.max_rollouts or S["windows"] >= args.max_windows:
            break
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            break
        m = ds.index_map[i]
        S["windows"] += 1
        if keyset is None and is_holdout(m["file_path"], args.holdout_frac):
            S["holdout"] += 1
            continue
        try:
            if m["file_path"] != last_file:
                scenario, _ = CommonOceanFileReader(m["file_path"]).open()
                last_file = m["file_path"]
                file_land = [g for g in (_obstacle_geometry(o) for o in getattr(scenario, "static_obstacles", []) or [])
                             if g is not None and not g.is_empty]
            dt = float(scenario.dt)
            ego = scenario.obstacle_by_id(m["ego_id"])
            all_states = _ordered_states(ego)
            s0 = int(m["start_frame"])
            hist = all_states[s0:s0 + OBS]
            if len(hist) != OBS:
                raise ValueError("short")
            times = [_state_time_step(s, k) for k, s in enumerate(hist)]
            if any(b - a != 1 for a, b in zip(times, times[1:])):
                raise ValueError("gap")
            P = np.array([s.position[:2] for s in hist], float)
        except Exception:
            S["bad_window"] += 1
            continue
        if not file_land:
            S["no_land"] += 1
            continue
        if history_crosses_land(P, file_land, margin_m=history_margin_m(getattr(ego.obstacle_shape, "width", 0.0))):
            S["history_on_land"] += 1
            continue
        anchor = P[-1]
        step_v = np.linalg.norm(np.diff(P, axis=0), axis=1) / dt
        v_ref = float(np.median(step_v))
        if not np.isfinite(v_ref) or v_ref < 1.0 or v_ref > 20.0:
            S["bad_window"] += 1
            continue
        L = float(getattr(ego.obstacle_shape, "length", 50.0) or 50.0)
        W = float(getattr(ego.obstacle_shape, "width", 10.0) or 10.0)
        L_eff = float(effective_length(L))
        W_eff = effective_width(W, L_eff)
        r_h = hull_radius(L_eff)
        course = math.atan2(*(P[-1] - P[-2])[::-1]) if np.linalg.norm(P[-1] - P[-2]) > 1.0 else \
            float(getattr(hist[-1], "orientation", 0.0))
        island_ring, island_goal = None, None
        dot_info = None
        if args.insert_island:
            near = [g for g in file_land if g.distance(Point(*anchor)) < args.island_goal_max_m + 3000.0]
            real_land = unary_union(near) if near else None
            c_real = float(real_land.distance(Point(*anchor))) if real_land is not None else 1e9
            tier_r = float(tier_from_start_clearance(c_real, L_eff)) if real_land is not None else 4.0
            if tier_r <= 0.0:
                S["start_unclear"] += 1
                continue
            B_i = float(required_buffer(L_eff, tier_r))
            t_a = int(_state_time_step(hist[-1], OBS - 1))
            agents = []
            for ob in scenario.dynamic_obstacles:
                if ob.obstacle_id == ego.obstacle_id:
                    continue
                for st_ in _ordered_states(ob):
                    if t_a - OBS < int(getattr(st_, "time_step", -10 ** 9)) <= t_a + 120:
                        agents.append(np.asarray(st_.position[:2], float))
            start_B = (1.0 + args.teacher_extra) * B_i + args.start_slack_steps * v_ref * dt
            if args.insert_island == 2:
                poly, island_goal, why, dot_info = dot_island(rng, anchor, course, P, L_eff, B_i, start_B,
                                                              np.asarray(agents).reshape(-1, 2), real_land,
                                                              PRED * v_ref * dt, args)
            else:
                poly, island_goal, why = island_ahead(rng, anchor, course, P, L_eff, B_i, start_B,
                                                      np.asarray(agents).reshape(-1, 2), real_land, args)
            if poly is None:
                S[why] = S.get(why, 0) + 1
                continue
            island_ring = [[_r(x, 1), _r(y, 1)] for x, y in np.asarray(poly.exterior.coords)]
            island_ob = land_obstacle(scenario, island_ring)
            scenario.add_objects(island_ob)
        crop = cropped_scenario(scenario, anchor, args.goal_max_m + 3000.0)
        geoms = [g for g in (_obstacle_geometry(o) for o in crop.static_obstacles) if g is not None and not g.is_empty]
        if not geoms:
            S["no_land"] += 1
            continue
        land = unary_union(geoms)
        shapely.prepare(land)
        c0 = float(land.distance(Point(*anchor)))
        tier = float(tier_from_start_clearance(c0, L_eff))
        if tier <= 0.0:
            S["start_unclear"] += 1
            continue
        B = float(required_buffer(L_eff, tier))
        if c0 - r_h - B < args.start_slack_steps * v_ref * dt:   # start at its buffer edge: no room to manoeuvre
            S["start_near_buffer"] += 1
            continue
        B_teach = max(B, min((1.0 + args.teacher_extra) * B, c0 - r_h - 5.0))
        need_goal = r_h + B + 20.0

        # ---- candidate far goals behind land (island mode: the goal behind the inserted island)
        cands = []
        if island_goal is not None:
            cands.append(("island", island_goal, None))
        last_j = len(all_states) - 1
        for off in ([] if island_goal is not None else offsets + [last_j - (s0 + OBS - 1)]):  # ... + track end
            j = s0 + OBS - 1 + off
            if OBS <= off and j <= last_j:
                g = np.asarray(all_states[j].position[:2], float)
                cands.append(("real", g, off))
        for _ in range(0 if island_goal is not None else args.random_goal_samples):
            d = rng.uniform(args.goal_min_m, args.goal_max_m)
            b = course + math.radians(rng.uniform(-args.max_bearing_deg, args.max_bearing_deg))
            cands.append(("random", anchor + d * np.array([math.cos(b), math.sin(b)]), None))
        goals = []
        for kind, g, off in cands:
            d = float(np.linalg.norm(g - anchor))
            if kind != "island" and not ((args.real_goal_min_m if kind == "real" else args.goal_min_m) <= d
                                         <= args.goal_max_m):
                continue
            if float(land.distance(Point(*g))) < need_goal:
                continue
            lol = land_on_line_m(land, anchor, g)
            if lol < args.min_land_on_line_m:
                continue
            goals.append((kind, g, off, d, lol))
        if not goals:
            S["no_goal"] += 1
            continue
        isl_g = [x for x in goals if x[0] == "island"]
        real_g = [x for x in goals if x[0] == "real"]
        rand_g = [x for x in goals if x[0] == "random"]
        rng.shuffle(rand_g)
        goals = isl_g + real_g[:1] + rand_g  # one real-track goal first (the ship's own detour), then random

        n_win, n_roll, n_plan = 0, 0, 0
        for kind, goal, off, gdist, lol in goals:
            if n_win >= args.goals_per_window or n_acc >= args.max_rollouts or n_roll >= args.goal_tries \
                    or n_plan >= args.max_plans:
                break
            n_plan += 1
            S["attempts"] += 1
            S[f"goal_kind_{kind}"] += 1
            rec = {"src": os.path.basename(str(m["file_path"])), "ego": int(m["ego_id"]), "start": s0,
                   "goal": [_r(goal[0], 1), _r(goal[1], 1)], "goal_kind": kind, "goal_offset": off,
                   "goal_dist_m": _r(gdist, 1), "land_on_line_m": _r(lol, 1), "tier": tier, "rule_B": _r(B, 1),
                   "L": L, "W": W, "L_eff": _r(L_eff, 1), "dt": dt}
            if island_ring is not None:
                rec["inserted_island"] = True
                rec["inserted_land"] = [island_ring]
                if dot_info is not None:
                    rec["dot_island"] = dot_info
            try:
                pl = CoastlineGraphPlanner(min_clearance=B_teach, edge_clearance=0.0, ego_length=L_eff,
                                           ego_width=W_eff, use_reward_hull_buffer=True)
                pl.build_graph(crop, start_position=anchor, goal_position=goal)

                def _fb(_crop=crop, _goal=goal):
                    p2 = CoastlineGraphPlanner(min_clearance=B, edge_clearance=0.0, ego_length=L_eff,
                                               ego_width=W_eff, use_reward_hull_buffer=True)
                    p2.build_graph(_crop, start_position=anchor, goal_position=_goal)
                    return p2
                guide = RouteGuide(pl, anchor, goal, args.route_lookahead, max(50.0, L_eff), fallback=_fb)
            except Exception:
                S["no_route"] += 1
                fail_f.write(json.dumps({**rec, "fail": "no_route"}) + "\n")
                continue
            route_len = float(np.linalg.norm(np.diff(np.asarray(guide.initial), axis=0), axis=1).sum())
            # 2026-12-21: turn the route demands at the start (history course vs route direction 300 m ahead),
            # for the closed-loop benchmark's per-turn buckets (bench_rollouts.py)
            _ri = np.asarray(guide.initial, float)
            _far = np.flatnonzero(np.linalg.norm(_ri - anchor, axis=1) >= 300.0)
            _p = _ri[_far[0]] if _far.size else _ri[-1]
            rec["start_turn_deg"] = _r(abs(math.degrees(math.atan2(math.sin(math.atan2(_p[1] - anchor[1], _p[0] - anchor[0])
                                                                                - course),
                                                                       math.cos(math.atan2(_p[1] - anchor[1], _p[0] - anchor[0])
                                                                                - course)))), 1)
            if route_len > args.max_route_ratio * gdist:
                S["route_too_long"] += 1
                continue
            # model goal distance: in training the goal is the 15-step endpoint, so its distance encodes the
            # speed (a fixed 400 m goal made every ship sail at 400 m / 150 s = 2.7 m/s); use the real ship's
            # 15-step distance at its history speed, clamped like training (4.5 sigma = 450 m)
            d_goal = float(np.clip(PRED * dt * v_ref, 100.0, args.local_goal_m)) if args.local_goal_m > 0 else 450.0
            d_cur = d_goal
            n_roll += 1
            S["rollouts"] += 1
            budget = int(math.ceil(args.budget_factor * route_len / max(v_ref, 1.0) / dt)) + 30

            def rule_margin(a, b):
                fr = np.linspace(0.0, 1.0, 6)
                pts = a[None] + fr[:, None] * (b - a)[None]
                return float(np.min(shapely.distance(land, shapely.points(pts)))) - r_h - B

            others = {}
            for ob in scenario.dynamic_obstacles:
                if ob.obstacle_id != ego.obstacle_id:
                    sl = _ordered_states(ob)
                    others[ob.obstacle_id] = (sl, int(_state_time_step(sl[-1], len(sl) - 1)),
                                              float(getattr(ob.obstacle_shape, "length", 120.0)),
                                              float(getattr(ob.obstacle_shape, "width", 22.0)))
            states = list(hist)
            rows, targets = [], []
            min_margin, projections, rejects, consec, gens = 1e9, 0, 0, 0, 0
            fail = None
            while True:
                last = states[-1]
                pos = np.asarray(last.position[:2], float)
                if np.linalg.norm(goal - pos) <= args.arrival_m:
                    break
                if len(rows) >= budget:
                    fail = "budget"
                    break
                tgt = guide.target(pos)
                if tgt is None:
                    fail = "lost_route"
                    break
                theta = float(getattr(last, "orientation", 0.0))
                mg = guide.carrot(pos, tgt, d_cur)
                ego_n, ag_n, map_n, am, mm, pm, _ = _build_scene_tensors(
                    scenario, ego.obstacle_id, states, pos[0], pos[1], theta, snorm, mnorm, device,
                    map_mode=config.map_mode, map_crop_radius_m=config.map_crop_radius_m,
                    map_tile_m=config.map_tile_m)
                proprio = torch.cat([ego_n[:, -1, :], torch.zeros((1, max(0, config.dim_y - ego_n.shape[-1])),
                                                                  device=device)], dim=-1)[:, :config.dim_y]
                gx, gy, _, _, _ = transform_to_egocentric(mg[0], mg[1], 0.0, 0.0, 0.0, pos[0], pos[1], theta)
                g_t = clamp_normalized_goal(normalize_xy(torch.tensor([[gx, gy]], dtype=torch.float32, device=device),
                                                         snorm), max_norm=4.5)
                with torch.no_grad():
                    enc = model.fallback_encoder(ego_n, ag_n, map_n, am, mm, goal=g_t, map_point_mask=pm)
                    act = model.generate(diffusion_sde=sde, encoder_hidden_states=enc.last_hidden_state,
                                         proprio=proprio, attention_mask=enc.attention_mask,
                                         steps=max(2, args.diffusion_steps))
                gens += 1
                a_mean = snorm.mean[2:6].to(device=device, dtype=act.dtype)
                a_std = snorm.std[2:6].to(device=device, dtype=act.dtype)
                A = (act * (a_std + float(getattr(snorm, "eps", 0.0))) + a_mean)[0].detach().cpu().numpy()
                committed = 0
                rej0 = rejects
                prev_pos = pos
                for k in range(min(args.action_horizon, A.shape[0])):
                    vxa, vya, rel_h, yaw = map(float, A[k])
                    dx, dy = transform_to_world(vxa * dt, vya * dt, theta)
                    nxt = prev_pos + np.array([dx, dy])
                    projected = False
                    if args.route_progress:
                        rd = tgt - prev_pos
                        rn = float(np.linalg.norm(rd))
                        stp = nxt - prev_pos
                        if rn > 1e-9 and float(np.linalg.norm(stp)) > 1e-9:
                            u_ = rd / rn
                            fwd = float(np.dot(stp, u_))
                            if fwd < 0.0:
                                nxt = prev_pos + min(-fwd, rn) * u_ + (stp - fwd * u_)
                                projected = True
                    marg = rule_margin(prev_pos, nxt)
                    if marg < 0.0:
                        rejects += 1
                        S["steps_rejected"] += 1
                        guide.replan(prev_pos)
                        d_cur = max(100.0, args.slow_factor * d_cur)      # slow down near land, like a real ship
                        break
                    heading = wrap(theta + rel_h)
                    v_world = (nxt - prev_pos) / dt
                    u, vy_store = body_state_row(nxt, heading, v_world)
                    yaw_store = SCENARIO_YAW_RATE_SIGN * yaw
                    t_next = int(getattr(states[-1], "time_step", len(states) - 1)) + 1
                    st = _make_state(nxt, heading, u, vy_store, yaw_store, t_next, template=states[-1])
                    # ship contact while the other ship is still in its recorded track
                    poly = get_ship_polygon(nxt[0], nxt[1], heading, length=L, width=W)
                    dyn = {}
                    for oid, (sl, t_end, ol, ow) in others.items():
                        if t_next > t_end:
                            continue
                        s_, _ = _state_at_time(sl, t_next, after_horizon="none")
                        if s_ is not None:
                            dyn[oid] = (np.asarray(s_.position[:2], float), float(getattr(s_, "orientation", 0.0)), ol, ow)
                    _, dc = check_collisions_at_step(poly, [], dyn, ego.obstacle_id)
                    if dc:
                        fail = "ship_contact"
                        break
                    states.append(st)
                    rows.append([_r(nxt[0], 2), _r(nxt[1], 2), round(heading, 5), round(u, 4), round(vy_store, 4),
                                 round(yaw_store, 6)])
                    targets.append([_r(tgt[0], 1), _r(tgt[1], 1)])
                    projections += int(projected)
                    min_margin = min(min_margin, marg)
                    committed += 1
                    prev_pos = nxt
                    if np.linalg.norm(goal - nxt) <= args.arrival_m:
                        break
                if fail:
                    break
                if committed and rejects == rej0:
                    d_cur = min(d_goal, d_cur * 1.25)
                consec = 0 if committed else consec + 1
                if consec >= args.max_consecutive_rejects:
                    fail = "reject_stall"
                    break
            S["gens"] += gens
            if fail is None and projections > args.max_progress_frac * max(1, len(rows)):
                fail = "too_many_projections"
            if fail is None and len(rows) >= 2:       # sharp speed change (real AIS 99.9th pct 4.5 m/s per step)
                spd = np.linalg.norm(np.diff(np.asarray([anchor] + [r_[:2] for r_ in rows]), axis=0), axis=1) / dt
                if float(np.abs(np.diff(spd)).max()) > args.max_dspeed:
                    fail = "speed_jump"
            if fail is None and rows:   # 2026-12-21 kinks: one-step course jump / course-heading gap on ANY moving step
                pp = np.asarray([P[-2], anchor] + [r_[:2] for r_ in rows])
                hh = np.asarray([float(getattr(hist[-2], "orientation", 0.0)), float(getattr(hist[-1], "orientation", 0.0))]
                                + [r_[2] for r_ in rows])
                if kink_steps(pp, hh, dt, args.max_jump, args.max_slip).any():
                    fail = "kink"
            info = {"steps": len(rows), "gens": gens, "rejected_steps": rejects, "replans": guide.replans,
                    "projections": projections, "min_rule_margin_m": _r(min_margin, 1), "route_len_m": _r(route_len, 1), "goal_dist_model_m": _r(d_goal, 1),
                    "v_hist": _r(v_ref, 2),
                    "budget": budget}
            if fail is not None:
                S[fail] += 1
                fail_f.write(json.dumps({**rec, "fail": fail, **info, "route": [[_r(a, 1), _r(b, 1)] for a, b in guide.initial],
                                         "traj": [r_[:2] for r_ in rows]}) + "\n")
                fail_f.flush()
                continue
            path = np.asarray([anchor] + [r_[:2] for r_ in rows])
            seglen = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            rec.update(info)
            rec.update({"id": f"{prefix}_{n_acc:06d}", "path_ratio": _r(seglen / max(gdist, 1.0), 3),
                        "route": [[_r(a, 1), _r(b, 1)] for a, b in guide.initial], "traj": rows,
                        "stage_targets": targets})
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            S["accepted"] += 1
            S[f"accepted_{kind}"] += 1
            n_acc += 1
            n_win += 1
        if S["windows"] % 20 == 0:
            print(f"[{prefix}] {time.time() - t0:7.0f}s windows {S['windows']} attempts {S['attempts']} "
                  f"accepted {S['accepted']}", flush=True)
    S["seconds"] = round(time.time() - t0, 1)
    json.dump(S, open(os.path.join(args.out_dir, f"stats_{prefix}.json"), "w"), indent=1)
    print(f"[{prefix}] done: {json.dumps(S)}", flush=True)


if __name__ == "__main__":
    main()
