"""Artificial land-avoiding training windows from real starts, routed by the A*/APF coastline planner.

For each sampled real TRAINING window (held-out files are never used):
  * the ego's real 15-frame history is kept exactly,
  * the goal is the real 15-frame-ahead position (or, for extra detour starts, that same distance
    rotated by +-30/+-60 deg, accepted only when it lies in water but behind land),
  * detours (straight line to the goal blocked by hull-buffered land) are routed with
    CoastlineGraphPlanner (A* over a coastline + open-water lattice with a potential-field edge cost,
    the planner used by inference_apf_astar.py), open windows go straight,
  * the 15 future frames follow the route with ship kinematics matched to the real ship:
    per-frame speed = the real ship's future speed, course steered to the farthest visible route
    point with a turn-rate cap, heading = course - the real drift profile (clipped), every step
    checked continuously against buffered land,
  * the scenario is written back as a trimmed CommonOcean XML: ego = 30 states (one window), other
    vessels keep only the 15 history frames (no extra windows), static land unchanged.
States are written in the scenario files' own NAUTICAL sign convention (velocityY +starboard,
yawRate +clockwise), exactly like scenerio_gen, so the contract-6 reader treats them like real data.

    python -m avoid_fixed.synth_apf_astar --scenario-dir ... --out-dir ... --shard 0 --num-shards 32 \
        --detour 1400 --open 600
"""
import argparse
import copy
import json
import math
import os
import random
import time
import types
import xml.etree.ElementTree as ET
import zlib

import numpy as np

from .astar_planner import CoastlineGraphPlanner
from .buffer_rule import (K_CONF, K_OPEN, K_PORT, corridor_required, effective_length, effective_width, hull_radius,
                          required_buffer, tier_from_start_clearance)
from .checkpoint_contract import SCENARIO_SWAY_SIGN, SCENARIO_YAW_RATE_SIGN
from .preparedataset import AISScenarioDataset, _ordered_states, _state_time_step, _obstacle_geometry, history_crosses_land, HISTORY_MARGIN_BEAM_FRAC, history_margin_m

OBS, PRED = 15, 15
WIN = OBS + PRED


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def is_holdout(file_path, frac):
    return (zlib.crc32(os.path.basename(str(file_path)).encode("utf-8")) % 10000) < int(round(frac * 10000))


def cropped_scenario(scenario, center, radius):
    """Lightweight scenario holding only land clipped to a box around ``center`` (fast, robust planning)."""
    x, y = center
    parts = []
    for ob in getattr(scenario, "static_obstacles", ()) or ():
        geom = _obstacle_geometry(ob)
        if geom is None or geom.is_empty:
            continue
        try:
            from shapely.ops import clip_by_rect
            clip = clip_by_rect(geom, x - radius, y - radius, x + radius, y + radius)
        except Exception:
            continue
        for p in getattr(clip, "geoms", [clip]):
            if p.geom_type == "Polygon" and not p.is_empty and p.area > 1.0:
                parts.append(types.SimpleNamespace(obstacle_shape=types.SimpleNamespace(shapely_object=p)))
    return types.SimpleNamespace(static_obstacles=parts, dynamic_obstacles=[], planning_problem_set=None)


class _TraceStats(dict):
    """stats dict that, with --trace-file, also logs every counter increment with the current candidate context
    (one json line per event), so each seed window / goal candidate's fate can be followed.  No file = plain dict."""

    def __init__(self, *a, fh=None, **k):
        super().__init__(*a, **k)
        self.fh, self.ctx = fh, None

    def __setitem__(self, key, value):
        if self.fh is not None and self.ctx is not None and value > self.get(key, 0):
            self.fh.write(json.dumps({**self.ctx, "event": key}) + "\n")
        super().__setitem__(key, value)

    def log(self, **kw):
        if self.fh is not None and self.ctx is not None:
            self.fh.write(json.dumps({**self.ctx, **kw}) + "\n")


def scenario_land(scenario):
    """Raw land geometries of the scenario (list; NOT unioned or repaired: constructive GEOS calls on large invalid
    coastline polygons are unbounded in cost, see preparedataset._obstacle_geometry)."""
    out = []
    for ob in getattr(scenario, "static_obstacles", None) or ():
        g = _obstacle_geometry(ob)
        if g is not None and not g.is_empty:
            out.append(g)
    return out


def make_island(rng, anchor, goal, hist, L_eff, B, agents, tries=40, start_B=None):
    """Training-only synthetic land: a random island / headland (smooth star-shaped ellipse, 32 vertices, cross-track
    elongation 1-2.5x, +-25 deg skew) placed across the straight anchor -> goal line, so an open-water window becomes
    a winnable detour.  Constraints (hull-edge clearances): start and goal >= B + 10 m (they stay outside the
    buffer), the straight line intrudes at least half the buffer (a real detour), the ego history and every other
    vessel in the window stay off the island (+ margin).  Returns (polygon or None, reason)."""
    from shapely.geometry import LineString, MultiPoint, Point, Polygon
    r_h = 0.5 * L_eff
    d_vec = np.asarray(goal, float) - np.asarray(anchor, float)
    D = float(np.linalg.norm(d_vec))
    if D < 1.0:
        return None, "short"
    u = d_vec / D
    n = np.array([-u[1], u[0]])
    seg = LineString([tuple(anchor), tuple(goal)])
    hist_geom = LineString([tuple(p) for p in hist]) if len(hist) > 1 else Point(*hist[0])
    agent_geom = MultiPoint([tuple(p) for p in agents]) if len(agents) else None
    start_B = B if start_B is None else start_B          # start keeps the teacher's planning margin, not just B
    need = max(B, start_B) + r_h + 15.0
    reason = "short"
    phi = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    for _ in range(tries):
        s = rng.uniform(0.35, 0.65)
        a_max = min(s, 1.0 - s) * D - need
        a_al = rng.uniform(25.0, min(max(a_max, 25.0), 400.0))
        a_cr = min(a_al * rng.uniform(1.0, 2.5), 600.0)
        psi = math.radians(rng.uniform(-25.0, 25.0))
        if a_max >= 25.0 and rng.random() < 0.5:
            off = rng.uniform(-0.5, 0.5) * a_cr                   # across the line (island / headland ahead)
        else:                                                    # beside the line: the path clips its buffer
            off = (a_cr + r_h + rng.uniform(-0.2, 0.45) * B) * (1.0 if rng.random() < 0.5 else -1.0)
        c = np.asarray(anchor, float) + s * D * u + off * n
        rad = 1.0 + sum(rng.uniform(0.0, 0.12) * np.cos(h * phi + rng.uniform(0.0, 2 * math.pi)) for h in (2, 3, 4))
        ex, ey = a_al * np.cos(phi) * rad, a_cr * np.sin(phi) * rad
        lx, ly = ex * math.cos(psi) - ey * math.sin(psi), ex * math.sin(psi) + ey * math.cos(psi)
        poly = Polygon(c[None] + lx[:, None] * u[None] + ly[:, None] * n[None])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon":
            reason = "invalid"
            continue
        if poly.distance(Point(*anchor)) - r_h < start_B + 10.0:
            reason = "start"
            continue
        if poly.distance(Point(*goal)) - r_h < B + 10.0:
            reason = "goal"
            continue
        if poly.distance(seg) - r_h > 0.5 * B:
            reason = "no_block"
            continue
        if poly.distance(hist_geom) - r_h < 10.0:
            reason = "history"
            continue
        if agent_geom is not None and poly.buffer(30.0).intersects(agent_geom):
            reason = "agents"
            continue
        return poly, "ok"
    return None, reason


def snap_to_water(planner, goal, step=10.0, max_m=1500.0):
    """Nearest clear point to ``goal`` (goal inside buffered land -> pushed out along the boundary normal)."""
    if planner.point_is_clear(goal):
        return np.asarray(goal, float)
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    land = planner.unified_land
    b = nearest_points(land.boundary, Point(*goal))[0]
    p = np.array([b.x, b.y])
    d = p - np.asarray(goal, float)
    n = d / (np.linalg.norm(d) + 1e-9)
    for k in range(1, int(max_m / step)):
        q = p + n * step * k
        if planner.point_is_clear(q):
            return q
    return None


def follow_route(planner, start, course0, route, speeds, dt, max_turn, lookahead, jitter=None, gain=0.6,
                 step_ok=None, max_dturn=None, dc0=0.0, trace_out=None):
    """Kinematic rollout along ``route``; returns (positions[PRED], step_directions[PRED]) or None if unsafe.

    Steering is proportional (``gain`` x heading error, capped at ``max_turn`` per frame) so turns ramp
    in and out like a real helmsman instead of bang-bang at the cap.  ``jitter`` (rad, per frame) is the
    real ship's AIS course noise, added to the direction of each step (not to the steered course).
    ``max_dturn`` (rad per frame, --steer smooth): the course change itself may change by at most this much from
    one frame to the next (rudder / rate-of-turn build-up), starting from the real ship's last turn ``dc0``."""
    pts = np.asarray(route, float)
    pos = np.asarray(start, float)
    course = course0
    out_p, out_c = [], []
    idx = 1
    prev_dc = max(-max_turn, min(max_turn, float(dc0)))
    for k in range(PRED):
        # advance past reached/passed waypoints
        while idx < len(pts) - 1:
            seg = pts[idx] - pts[idx - 1]
            if np.linalg.norm(pts[idx] - pos) < 30.0 or np.dot(pos - pts[idx], seg) >= 0.0:
                idx += 1
            else:
                break
        # farthest visible route point within the lookahead (string pulling)
        target, acc = pts[min(idx, len(pts) - 1)], 0.0
        for j in range(idx, len(pts)):
            acc += np.linalg.norm(pts[j] - (pts[j - 1] if j > idx else pos))
            if j > idx and acc > lookahead:
                break
            if planner.segment_is_clear(pos, pts[j]):
                target = pts[j]
        want = math.atan2(target[1] - pos[1], target[0] - pos[0])
        dc = max(-max_turn, min(max_turn, gain * wrap(want - course)))
        if max_dturn is not None:
            dc = max(prev_dc - max_dturn, min(prev_dc + max_dturn, dc))
            prev_dc = dc
        new_course = wrap(course + dc)
        step_dir = wrap(course + 0.5 * dc + (float(jitter[k]) if jitter is not None else 0.0))
        nxt = pos + speeds[k] * dt * np.array([math.cos(step_dir), math.sin(step_dir)])
        if trace_out is not None:
            trace_out.setdefault("targets", []).append([round(float(target[0]), 1), round(float(target[1]), 1)])
        if not (step_ok(pos, nxt) if step_ok is not None else planner.transition_is_clear(pos, nxt)):
            if trace_out is not None:
                trace_out["partial"] = [[round(float(q[0]), 1), round(float(q[1]), 1)] for q in out_p + [nxt]]
                trace_out["fail_step"] = k
            return None
        out_p.append(nxt)
        out_c.append(step_dir)
        pos, course = nxt, new_course
    return np.asarray(out_p), np.asarray(out_c)


# ---------------------------------------------------------------------------- XML writing
def _f(v):
    return f"{float(v):.4f}"


def _set_state(st_el, t, x, y, theta, u, v_naut, r_naut):
    st_el.find("time/exact").text = str(int(t))
    st_el.find("position/point/x").text = _f(x)
    st_el.find("position/point/y").text = _f(y)
    for tag, val in (("orientation", theta), ("velocity", u), ("velocityY", v_naut), ("yawRate", r_naut)):
        e = st_el.find(f"{tag}/exact")
        if e is not None:
            e.text = _f(val)


def _obstacle_states(ob_el):
    init = ob_el.find("initialState")
    traj = ob_el.find("trajectory")
    states = [init] + (list(traj) if traj is not None else [])
    return init, traj, states


def write_xml(src_path, out_path, ego_id, t_lo, ego_future):
    """Trim the source scenario to the window and replace the ego's 15 future states.

    ``ego_future``: list of 15 dicts with x, y, theta, u, v_naut, r_naut (nautical sign convention).
    Times are shifted so the window starts at 0."""
    tree = ET.parse(src_path)
    root = tree.getroot()
    for pp in root.findall("planningProblem"):
        root.remove(pp)
    t_hist_hi, t_hi = t_lo + OBS - 1, t_lo + WIN - 1
    for ob in list(root.findall("dynamicObstacle")):
        init, traj, states = _obstacle_states(ob)
        is_ego = int(ob.get("id")) == int(ego_id)
        hi = t_hi if is_ego else t_hist_hi
        keep = [s for s in states if t_lo <= int(s.find("time/exact").text) <= hi]
        if not keep:
            root.remove(ob)
            continue
        new_init = copy.deepcopy(keep[0])
        new_init.tag = "initialState"
        rest = [copy.deepcopy(s) for s in keep[1:]]
        for s in rest:
            s.tag = "state"
        for s in [new_init] + rest:
            s.find("time/exact").text = str(int(s.find("time/exact").text) - t_lo)
        if is_ego:
            if len(rest) != WIN - 1:
                raise ValueError("ego window not contiguous in the XML")
            for k, f in enumerate(ego_future):
                _set_state(rest[OBS - 1 + k], OBS + k, f["x"], f["y"], f["theta"], f["u"], f["v_naut"], f["r_naut"])
        ob.remove(init)
        if traj is not None:
            ob.remove(traj)
        children = list(ob)
        pos = [c.tag for c in children].index("shape") + 1 if any(c.tag == "shape" for c in children) else len(children)
        ob.insert(pos, new_init)
        if rest:
            tr = ET.Element("trajectory")
            tr.extend(rest)
            ob.insert(pos + 1, tr)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--detour", type=int, default=100, help="detour windows to write in this shard")
    ap.add_argument("--open", type=int, default=50, help="near-coast open windows to write in this shard")
    ap.add_argument("--holdout-frac", type=float, default=0.3, help="files held out for eval (never used)")
    ap.add_argument("--margin-m", type=float, default=50.0, help="extra water margin around the hull buffer")
    ap.add_argument("--near-coast-m", type=float, default=2000.0, help="open windows must start this close to land")
    ap.add_argument("--max-turn-deg", type=float, default=10.0,
                    help="cap on the course change per frame; the per-ship cap is dt*v/(radius_L*L) clipped to [3, this]")
    ap.add_argument("--retry-turn-deg", type=float, default=15.0, help="cap for the second, tighter attempt")
    ap.add_argument("--radius-l", type=str, default="3,2",
                    help="turning radius in ship lengths for the first / retry attempt")
    ap.add_argument("--open-rotations", type=str, default="0:0.6,10:0.1,-10:0.1,20:0.06,-20:0.06,30:0.03,-30:0.03,45:0.01,-45:0.01",
                    help="deg:prob goal rotations for OPEN windows (curved goal-seeking paths in open water); "
                         "default tuned so open-window course change matches real open windows (v2 check: 40%% "
                         "rotated over-turned, median total course change 24 vs 7.6 deg)")
    ap.add_argument("--steer", choices=("legacy", "smooth"), default="smooth",
                    help="smooth (default from 2026-12-18 / coastal batch 3; legacy = all pools up to b2: turns sat at "
                         "the 10/15 deg caps in most windows, heading rate 8x real).  smooth: per-window turning radius "
                         "drawn log-uniform from "
                         "--radius-l-range ship lengths, turn-rate build-up limited by --turn-ramp, retries at half "
                         "that radius and finally 2 L (hard cap --hard-cap-deg) so detours stay feasible")
    ap.add_argument("--radius-l-range", type=str, default="6,20",
                    help="smooth: lo,hi (or lo:hi) turning radius in ship lengths (6-20 matched the real per-step "
                         "course change best in the 2026-12-18 test; 4-14 turned harder)")
    ap.add_argument("--turn-ramp", type=float, default=0.35,
                    help="smooth: max change of the per-frame course change, as a fraction of the turn cap")
    ap.add_argument("--hard-cap-deg", type=float, default=15.0, help="smooth: absolute cap on course change per frame")
    ap.add_argument("--lookahead-m", type=float, default=1500.0)
    ap.add_argument("--rotations", type=str, default="20,-20,40,-40,60,-60,90,-90,120,-120",
                    help="extra goal rotations (deg) tried to create detour starts near coast")
    ap.add_argument("--scaled-real-goals", type=str, default="",
                    help="2026-12-16: also try the REAL heading (rotation 0) with the goal distance scaled by these "
                         "factors (e.g. 0.7,0.85,1.15,1.3): more true-coastline detours per seed window, not rotated, so "
                         "not limited by --max-rot-frac.  goal_scale is stored in every record and is part of the "
                         "--exclude-existing key (records without it count as scale 1.0)")
    ap.add_argument("--goal-scales", type=str, default="1.0,1.5",
                    help="distance multipliers for the rotated seed goals (speeds stay the real ship's)")
    ap.add_argument("--max-drift-deg", type=float, default=180.0,
                    help="larger real drift is replaced by 0 (default 180 = always copy the real drift)")
    ap.add_argument("--buffer-rule", choices=("legacy", "4L"), default="legacy",
                    help="4L: plan with the user's buffer rule (buffer_rule.py): hull-edge clearance "
                         "(1 + --teacher-extra) * max(4 L, 100 m), falling back to max(2 L, 100 m) when the start or "
                         "the route cannot satisfy 4L (ports / narrow channels); --margin-m is then ignored")
    ap.add_argument("--teacher-extra", type=float, default=0.25,
                    help="4L rule: extra teacher margin as a fraction of the buffer (imitation error headroom)")
    ap.add_argument("--gain-range", type=str, default="0.6,0.6",
                    help="lo,hi of the helmsman steering gain, drawn per variant (diversity)")
    ap.add_argument("--lookahead-range", type=str, default="",
                    help="lo,hi of the string-pulling lookahead (m), drawn per variant; empty = --lookahead-m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="stop after this long (0 = no limit)")
    ap.add_argument("--index-cache", type=str, default=None,
                    help="explicit index cache for --scenario-dir (overrides AIS_INDEX_CACHE; use for a fresh dir)")
    ap.add_argument("--name-prefix", type=str, default=None, help="output file prefix (default syn_s<shard>)")
    ap.add_argument("--open-ratio", type=float, default=0.0,
                    help=">0: ignore --open and keep open windows at this ratio to detours written so far "
                         "(0.43 -> 70/30 detour/open)")
    ap.add_argument("--variants-per-window", type=int, default=1,
                    help="max synthetic windows from one real window (distinct detour goals; open counts once)")
    ap.add_argument("--ref-mode", action="store_true",
                    help="write compact reference records (source file + ego + start frame + the 15 synthetic "
                         "future states) to refs_<prefix>.jsonl instead of trimmed XML copies (~2 KB vs ~600 KB); "
                         "only for sources that stay on disk (e.g. generated_scenarios)")
    ap.add_argument("--exclude-existing", action="store_true",
                    help="skip (source, ego, start frame, goal rotation) combinations already present in "
                         "refs_*.jsonl / meta_*.jsonl of --out-dir, so a second pass with another --seed only adds "
                         "NEW goal variants of each real window (no duplicate samples)")
    ap.add_argument("--seed-keys", type=str, default=None,
                    help="json [[file basename, ego_id, start_frame], ...]: process ONLY these real windows (e.g. the "
                         "screened real detours of the training files), so real coastlines + real goals drive the pool")
    ap.add_argument("--max-rot-frac", type=float, default=1.0,
                    help="cap on the share of detours made from ROTATED goals (1 = no cap, the v3 behaviour)")
    ap.add_argument("--labels-from-path", type=int, default=0,
                    help="1: write u / v / yaw rate computed from the teacher path and heading (backward difference, "
                         "exactly consistent with the positions) instead of the real ship's AIS values; also drops the "
                         "AIS course jitter and smooths the drift (clean teacher)")
    ap.add_argument("--rule-verify", type=int, default=0,
                    help="1 (v5): tier = the eval rule's tier from the RAW start clearance (4 / 2 / 1), plan at that "
                         "tier aiming for (1 + teacher_extra) B but never more than the start allows, roll out with a "
                         "land-contact check only, then accept the window only if the whole path satisfies the rule "
                         "(buffer_rule, with the approach corridor when the endpoint is inside the buffer)")
    ap.add_argument("--conf-tier", type=int, default=0, help="1: allow the confined tier B_1 = max(L, 30 m)")
    ap.add_argument("--goal-corridor", type=int, default=0,
                    help="1: goals inside the buffer are approached through the corridor (route to the nearest clear "
                         "point, then on to the real goal) instead of being replaced by that clear point")
    ap.add_argument("--rule-margin-m", type=float, default=0.0,
                    help="--rule-verify: keep the path this far beyond the required clearance (tapering to 0 inside "
                         "the goal's approach corridor), so it also passes on the trainer's 25 m clearance raster")
    ap.add_argument("--history-land-check", type=int, default=1,
                    help="1 (default, 2026-12-20): reject seed windows whose REAL 15-frame history crosses land "
                         "(any history point inside a scenario land polygon or any part of the history polyline "
                         "inside land).  The history is kept as recorded AIS in every synthetic window, so a history "
                         "through piers / mis-mapped harbours teaches the model that land polygons can be sailed "
                         "through (mix8 audit: 7.3%% of windows).  0 = old behaviour")
    ap.add_argument("--history-margin-beam", type=float, default=HISTORY_MARGIN_BEAM_FRAC,
                    help="--history-land-check hull margin as a fraction of the ship's beam (default 0.5 = half "
                         "beam: the history may not come closer to land than the hull side); 0 = centre line only")
    ap.add_argument("--trace-file", type=str, default=None,
                    help="debug: write one json line per counter event / written window with the seed window and goal "
                         "candidate (whether the straight line to the candidate goal crosses raw land), to follow why "
                         "candidates are rejected")
    ap.add_argument("--insert-land", type=int, default=0,
                    help="1: training-only land insertion - every seed window gets a random synthetic island across "
                         "its straight line to the real goal (make_island); only resulting detours are written, with "
                         "the polygon in the reference record ('inserted_land').  Needs --ref-mode and --rule-verify. "
                         "Write to a separate --out-dir and mix as a controlled minority; never used for evaluation "
                         "(eval reads real held-out scenarios only, and holdout files are skipped here)")
    args = ap.parse_args()
    if args.insert_land and not (args.ref_mode and args.rule_verify):
        ap.error("--insert-land needs --ref-mode 1 and --rule-verify 1")

    os.makedirs(args.out_dir, exist_ok=True)
    seen = set()
    if args.exclude_existing:
        for fn in os.listdir(args.out_dir):
            if (fn.startswith("refs_") or fn.startswith("meta_")) and fn.endswith(".jsonl"):
                with open(os.path.join(args.out_dir, fn)) as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                            seen.add((os.path.basename(r["src"]), int(r["ego"]), int(r["start_frame"]),
                                      round(float(r.get("rot_deg", 0.0)), 1), round(float(r.get("goal_scale", 1.0)), 2)))
                        except (ValueError, KeyError):
                            continue                          # a half-written last line from a running writer
        print(f"[shard {args.shard}] excluding {len(seen)} existing (window, rotation) combinations", flush=True)
    ds = AISScenarioDataset(scenario_dir=args.scenario_dir, obs_frames=OBS, pred_frames=PRED, max_agents=10, max_polylines=20,
                            index_cache_file=args.index_cache)
    rng = random.Random(args.seed * 7919 + args.shard)
    order = list(range(args.shard, len(ds.index_map), args.num_shards))
    if args.seed_keys:
        with open(args.seed_keys) as fh:
            keyset = {(str(k[0]), int(k[1]), int(k[2])) for k in json.load(fh)}
        order = [i for i in order if (os.path.basename(str(ds.index_map[i]["file_path"])), int(ds.index_map[i]["ego_id"]),
                                      int(ds.index_map[i]["start_frame"])) in keyset]
        print(f"[shard {args.shard}] seed windows in this shard: {len(order)} (of {len(keyset)} keys)", flush=True)
    rng.shuffle(order)
    have_rot = 0
    rots = [math.radians(float(r)) for r in args.rotations.replace(";", ",").split(",") if r.strip()]
    open_rots = [(math.radians(float(a)), float(p)) for a, p in (x.split(":") for x in args.open_rotations.split(",") if x.strip())]
    radius_l = [float(v) for v in args.radius_l.split(",")]
    want = {"detour": args.detour, "open": args.open}
    have = {"detour": 0, "open": 0}
    stats = {"scanned": 0, "holdout": 0, "bad_window": 0, "start_unclear": 0, "far_from_coast": 0, "no_route": 0,
             "unsafe_follow": 0, "write_fail": 0, "rotated_detours": 0, "quota_full": 0, "already_have": 0}
    stats = _TraceStats(stats, fh=open(args.trace_file, "a") if args.trace_file else None)
    meta_f = open(os.path.join(args.out_dir, f"meta_{args.name_prefix or f'shard{args.shard:03d}'}.jsonl"), "a")
    ref_f = open(os.path.join(args.out_dir, f"refs_{args.name_prefix or f'shard{args.shard:03d}'}.jsonl"), "a") \
        if args.ref_mode else None
    t0 = time.time()
    last_file, scenario = None, None
    hist_land_file, hist_land = None, None
    for i in order:
        if have["detour"] >= want["detour"] and (args.open_ratio > 0.0 or have["open"] >= want["open"]):
            break
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            break
        m = ds.index_map[i]
        stats.ctx = {"src": os.path.basename(str(m["file_path"])), "ego": int(m["ego_id"]), "start": int(m["start_frame"]),
                     "level": "window"} if stats.fh is not None else None
        stats["scanned"] += 1
        if is_holdout(m["file_path"], args.holdout_frac):
            stats["holdout"] += 1
            continue
        try:
            if m["file_path"] != last_file:
                from commonocean.common.file_reader import CommonOceanFileReader
                scenario, _ = CommonOceanFileReader(m["file_path"]).open()
                last_file = m["file_path"]
            dt = float(scenario.dt)
            ego = scenario.obstacle_by_id(m["ego_id"])
            st = _ordered_states(ego)[m["start_frame"]:m["start_frame"] + WIN]
            if len(st) != WIN:
                raise ValueError("short window")
            P = np.array([s.position[:2] for s in st], float)
            TH = np.array([float(getattr(s, "orientation", 0.0)) for s in st])
            # raw (nautical, as stored) body motion of the real future frames: copied onto the synthetic
            # trajectory, which keeps the real AIS noise / velocity-position inconsistency / missing ROT
            U_raw = np.array([float(getattr(s, "velocity", 0.0) or 0.0) for s in st[OBS:]])
            V_raw = np.array([float(getattr(s, "velocity_y", 0.0) or 0.0) for s in st[OBS:]])
            R_raw = np.array([float(getattr(s, "yaw_rate", 0.0) or 0.0) for s in st[OBS:]])
            times = [_state_time_step(s, k) for k, s in enumerate(st)]
            if any(b - a != 1 for a, b in zip(times, times[1:])):
                raise ValueError("time gap")
        except Exception:
            stats["bad_window"] += 1
            continue
        if not args.insert_land and not (getattr(scenario, "static_obstacles", None)):
            stats["far_from_coast"] += 1
            continue
        if args.history_land_check:
            if m["file_path"] != hist_land_file:            # raw land of the whole scenario, once per file
                hist_land, hist_land_file = scenario_land(scenario), m["file_path"]
            if history_crosses_land(P[:OBS], hist_land, margin_m=history_margin_m(
                    getattr(ego.obstacle_shape, "width", 0.0), args.history_margin_beam)):
                stats["history_on_land"] = stats.get("history_on_land", 0) + 1
                continue
        anchor = P[OBS - 1]
        real_goal = P[-1]
        steps = np.diff(P[OBS - 1:], axis=0)                       # 15 real future steps
        speeds = np.linalg.norm(steps, axis=1) / dt
        if not np.all(np.isfinite(speeds)) or speeds.max() > 25.0 or speeds.mean() < 0.5:
            stats["bad_window"] += 1
            continue
        cog = np.arctan2(steps[:, 1], steps[:, 0])
        drift = np.array([wrap(c - h) for c, h in zip(cog, TH[OBS:])])
        # AIS course jitter: real step direction minus its 3-frame (length-weighted) circular mean
        sm = np.array([math.atan2(steps[max(0, k - 1):k + 2, 1].sum(), steps[max(0, k - 1):k + 2, 0].sum())
                       for k in range(PRED)])
        jitter = np.array([wrap(c - m_) for c, m_ in zip(cog, sm)])
        dth_real = np.array([wrap(TH[OBS + k] - TH[OBS - 1 + k]) for k in range(PRED)])
        drift_ok = not np.abs(drift).max() > math.radians(args.max_drift_deg)
        if not drift_ok:
            drift = np.zeros_like(drift)                           # unreliable AIS heading: no drift
        if args.labels_from_path and args.steer == "smooth":
            # clean teacher, smooth steering: one crab angle for the window (circular mean of the real drift).  The
            # 3-frame mean below still carries the real AIS course noise into the heading label (heading = course -
            # drift): synthetic heading rate median 0.6-0.73 deg/s vs real 0.13 (audit synth_audit_steer2).
            d_mean = math.atan2(np.sin(drift).sum(), np.cos(drift).sum())
            # ... blended over the first 4 frames from the drift the real ship shows AT the anchor (history course -
            # heading), so the heading label continues the real heading: with a constant crab angle the first frame
            # was the largest heading jump in 39% of windows (synth_audit_steer3)
            d_hist = 0.0
            if drift_ok and np.linalg.norm(P[OBS - 1] - P[OBS - 2]) > 1.0:
                d_hist = wrap(math.atan2(*(P[OBS - 1] - P[OBS - 2])[::-1]) - TH[OBS - 1])
                if abs(d_hist) > math.radians(args.max_drift_deg):
                    d_hist = d_mean
            else:
                d_hist = d_mean
            w = np.clip(1.0 - np.arange(PRED) / 4.0, 0.0, 1.0)
            drift = np.array([wrap(d_mean + w_ * wrap(d_hist - d_mean)) for w_ in w])
            jitter = None
        elif args.labels_from_path:                                # clean teacher: smooth drift, no course noise
            drift = np.array([math.atan2(np.sin(drift[max(0, k - 1):k + 2]).sum(), np.cos(drift[max(0, k - 1):k + 2]).sum())
                              for k in range(PRED)])
            jitter = None
        hist_cog = math.atan2(*(P[OBS - 1] - P[OBS - 2])[::-1]) if np.linalg.norm(P[OBS - 1] - P[OBS - 2]) > 1.0 else TH[OBS - 1]
        L = float(getattr(ego.obstacle_shape, "length", 50.0) or 50.0)
        W = float(getattr(ego.obstacle_shape, "width", 10.0) or 10.0)
        dist = float(np.linalg.norm(real_goal - anchor))
        L_eff, W_eff, tier_buf = L, W, None
        if args.buffer_rule == "4L":
            L_eff = float(effective_length(L))
            W_eff = effective_width(W, L_eff)
        tiers = [(None, args.margin_m)] if args.buffer_rule == "legacy" else \
            [(k, (1.0 + args.teacher_extra) * required_buffer(L_eff, k)) for k in (K_OPEN, K_PORT)]
        radius = max(4000.0, dist + 3000.0 + max(m for _, m in tiers))
        try:
            crop = cropped_scenario(scenario, anchor, radius)
        except Exception:
            stats["no_route"] += 1
            continue
        island = None
        if args.insert_land:
            agents = []
            for ob in getattr(scenario, "dynamic_obstacles", ()) or ():
                if ob.obstacle_id == m["ego_id"]:
                    continue
                for k_, s_ in enumerate(_ordered_states(ob)):
                    if times[0] <= _state_time_step(s_, k_) <= times[-1]:
                        agents.append(np.asarray(s_.position[:2], float))
            b4_ = float(required_buffer(L_eff, K_OPEN))
            island, why = make_island(rng, anchor, real_goal, P[:OBS], L_eff, b4_, agents,
                                      start_B=(1.0 + args.teacher_extra) * b4_)
            if island is None:
                stats[f"insert_{why}"] = stats.get(f"insert_{why}", 0) + 1
                continue
            crop.static_obstacles.append(types.SimpleNamespace(obstacle_shape=types.SimpleNamespace(
                shapely_object=island)))
        if not crop.static_obstacles:
            stats["far_from_coast"] += 1
            continue
        land_raw, r_h, rule_B = None, hull_radius(L_eff), None
        if args.rule_verify:
            import shapely
            from shapely.geometry import Point
            from shapely.ops import unary_union
            geoms = [g for g in (_obstacle_geometry(o) for o in crop.static_obstacles) if g is not None and not g.is_empty]
            land_raw = unary_union(geoms) if geoms else None
            if land_raw is None or land_raw.is_empty:
                stats["far_from_coast"] += 1
                continue
            shapely.prepare(land_raw)
            c0 = float(land_raw.distance(Point(*anchor))) - r_h
            rt = float(tier_from_start_clearance(c0 + r_h, L_eff))
            if rt <= 0.0 or (rt == K_CONF and not args.conf_tier):
                stats["start_unclear"] += 1
                continue
            rule_B = float(required_buffer(L_eff, rt))
            tiers = [(rt, max(rule_B, min((1.0 + args.teacher_extra) * rule_B, c0 - 5.0)))]

            def step_ok(a, b, _land=land_raw, _r=r_h):
                return _land.distance(shapely.LineString([tuple(a), tuple(b)])) >= _r

            def rule_ok(path, _land=land_raw, _r=r_h, _B=rule_B):
                pts = np.vstack([anchor[None], path])
                fr = np.linspace(0.0, 1.0, 6)[1:]
                sub = (pts[:-1, None] + fr[None, :, None] * (pts[1:] - pts[:-1])[:, None]).reshape(-1, 2)
                sub = np.vstack([anchor[None], sub])
                d = shapely.distance(_land, shapely.points(sub)) - _r
                gc = float(_land.distance(Point(*path[-1]))) - _r
                dist_end = np.linalg.norm(sub - path[-1], axis=1)
                if args.goal_corridor and gc < _B:
                    req = corridor_required(dist_end, _B, gc)
                    T = max(2.0 * _B, 200.0)
                    req = req + args.rule_margin_m * np.clip(dist_end / T - 0.5, 0.0, 0.5) * 2.0  # 0 near the goal
                else:
                    req = _B + args.rule_margin_m
                return bool(np.all(d >= req - 1e-6)), float(np.min(d - req))
        planners = []                     # [(tier, buffer, planner)] whose start is clear, strictest first
        for k_, margin_ in tiers:
            try:
                pl_ = CoastlineGraphPlanner(min_clearance=margin_, edge_clearance=0.0, ego_length=L_eff,
                                            ego_width=W_eff, use_reward_hull_buffer=True)
                pl_.build_graph(crop, start_position=anchor, goal_position=real_goal)
            except Exception:
                continue
            if pl_.point_is_clear(anchor) or args.rule_verify:
                planners.append((k_, margin_, pl_))
        if not planners:
            stats["start_unclear"] += 1
            continue
        planner = planners[0][2]
        # candidate goals: the real one first, then rotations (extra detour starts near coast)
        candidates = [(0.0, real_goal, 1.0)]
        rel0 = real_goal - anchor
        a_open = rng.choices([a for a, _ in open_rots], weights=[p for _, p in open_rots])[0]
        if a_open != 0.0:                       # curved open-water goal seeking (falls back to the real goal)
            c, s = math.cos(a_open), math.sin(a_open)
            g_open = anchor + np.array([c * rel0[0] - s * rel0[1], s * rel0[0] + c * rel0[1]])
            if planner.point_is_clear(g_open) and planner.segment_is_clear(anchor, g_open):
                candidates = [("open", a_open, g_open, 1.0), (0.0, real_goal, 1.0)]
        candidates = [c if len(c) == 4 else (None, c[0], c[1], c[2]) for c in candidates]
        if have["detour"] < want["detour"] and args.scaled_real_goals:
            rel_ = real_goal - anchor
            sc_list = [float(v) for v in args.scaled_real_goals.replace(";", ",").split(",") if v.strip()]
            rng.shuffle(sc_list)
            candidates += [(None, 0.0, anchor + sc_ * rel_, sc_) for sc_ in sc_list]
        if have["detour"] < want["detour"]:
            rel = real_goal - anchor
            extra = [(sc_, a) for sc_ in [float(v) for v in args.goal_scales.split(",") if v.strip()] for a in rots]
            rng.shuffle(extra)                       # no bias toward the first-listed (small) rotations
            for sc_, a in extra:
                c, s = math.cos(a), math.sin(a)
                candidates.append((None, a, anchor + sc_ * np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]]),
                                   sc_))
        if args.insert_land:
            candidates = [(None, 0.0, real_goal, 1.0)]     # the inserted island makes the REAL goal a detour
        n_here, open_here = 0, False
        v_mean = float(speeds.mean())
        g_lo, g_hi = (float(v) for v in args.gain_range.split(","))
        la_lo, la_hi = ((float(v) for v in args.lookahead_range.split(",")) if args.lookahead_range
                        else (args.lookahead_m, args.lookahead_m))
        for tag_, rot, goal, gsc in candidates:
            if n_here >= args.variants_per_window:
                break
            if seen and (os.path.basename(str(m["file_path"])), int(m["ego_id"]), int(m["start_frame"]),
                         round(math.degrees(rot), 1), round(float(gsc), 2)) in seen:
                stats["already_have"] += 1
                continue
            if stats.fh is not None:
                from shapely.geometry import LineString as _LS, Point as _Pt
                _lr = land_raw
                if _lr is None:
                    from shapely.ops import unary_union as _uu
                    _gs = [g_ for g_ in (_obstacle_geometry(o_) for o_ in crop.static_obstacles) if g_ is not None]
                    _lr = _uu(_gs) if _gs else None
                _seg = _LS([tuple(anchor), tuple(goal)])
                stats.ctx = {"src": os.path.basename(str(m["file_path"])), "ego": int(m["ego_id"]),
                             "start": int(m["start_frame"]), "level": "candidate", "tag": tag_,
                             "rot_deg": round(math.degrees(rot), 1), "goal_scale": round(float(gsc), 2),
                             "goal_dist_m": round(float(np.linalg.norm(goal - anchor)), 1),
                             "goal_line_crosses_land": bool(_lr is not None and _lr.intersects(_seg)),
                             "goal_line_clear_m": round(float(_lr.distance(_seg)) - r_h, 1) if _lr is not None else None,
                             "goal_on_land": bool(_lr is not None and _lr.contains(_Pt(*goal))) if _lr is not None else False}
            gain_ = rng.uniform(g_lo, g_hi)
            look_ = rng.uniform(la_lo, la_hi)
            if args.steer == "smooth":
                r_lo, r_hi = (float(v) for v in args.radius_l_range.replace(":", ",").split(","))
                R_ = math.exp(rng.uniform(math.log(r_lo), math.log(r_hi)))
                attempts = []
                for rl_ in (R_, max(0.5 * R_, 2.0), 2.0):
                    if rl_ not in [a[0] for a in attempts]:
                        attempts.append((rl_, args.hard_cap_deg))
                turn_floor = math.radians(1.5)
                # the real ship's last heading change seeds the turn-rate state (AIS course is noisy, heading is not).
                # The start course stays the real history course: starting from heading + drift made 0.3% of windows
                # turn > 25 deg at the first frame and did not lower the heading rate (audit synth_audit_steer2).
                dc_hist = wrap(TH[OBS - 1] - TH[OBS - 2]) if drift_ok else 0.0
                course_start = hist_cog
            else:
                attempts = list(zip(radius_l, (args.max_turn_deg, args.retry_turn_deg)))
                turn_floor = math.radians(3.0)
                dc_hist = 0.0
                course_start = hist_cog
            used_rl = None
            res = None
            for tier_k, tier_m, planner in planners:        # strictest feasible tier first (4L, then 2L fallback)
                goal_blocked = not planner.segment_is_clear(anchor, goal)
                if tag_ == "open":
                    if goal_blocked:
                        continue
                elif rot != 0.0 and (not goal_blocked or not planner.point_is_clear(goal)
                                     or have["detour"] >= want["detour"]):
                    continue                                        # rotations only seed in-water detours
                if goal_blocked:
                    g = snap_to_water(planner, goal)
                    route = planner.plan(anchor, g) if g is not None else None
                    if route is None:
                        stats["no_route"] += 1
                        continue
                    if (args.goal_corridor and land_raw is not None and not planner.point_is_clear(goal)
                            and float(land_raw.distance(Point(*goal))) - r_h > 0.0
                            and np.linalg.norm(np.asarray(route[-1], float) - goal) > 1.0):
                        route = list(route) + [np.asarray(goal, float)]        # final approach into the goal
                        stats["corridor_routes"] = stats.get("corridor_routes", 0) + 1
                else:
                    route = [anchor, goal]
                for rl, cap in attempts:                                                 # gentle first, then tighter
                    turn = min(math.radians(cap), max(turn_floor, dt * v_mean / (rl * L_eff)))
                    _tr = {} if stats.fh is not None else None
                    res = follow_route(planner, anchor, course_start, route, speeds, dt, turn, look_, jitter=jitter,
                                       gain=gain_, step_ok=step_ok if args.rule_verify else None,
                                       max_dturn=(args.turn_ramp * turn if args.steer == "smooth" else None),
                                       dc0=dc_hist, trace_out=_tr)
                    used_rl = rl
                    _rule = None
                    if res is not None and args.rule_verify and stats.fh is not None:
                        _rule = rule_ok(res[0])
                    if stats.fh is not None:
                        stats.log(event="ATTEMPT", anchor=[round(float(anchor[0]), 1), round(float(anchor[1]), 1)],
                                  goal=[round(float(goal[0]), 1), round(float(goal[1]), 1)],
                                  route=[[round(float(q[0]), 1), round(float(q[1]), 1)] for q in route],
                                  goal_blocked=bool(goal_blocked), radius_L=round(float(rl), 2), L=round(float(L_eff), 1),
                                  turn_cap_deg=round(math.degrees(turn), 2), lookahead_m=round(float(look_), 1),
                                  gain=round(float(gain_), 3), travel_m=round(float(speeds.sum() * dt), 1),
                                  result=("unsafe_step" if res is None else ("ok" if _rule is None or _rule[0] else "rule_fail")),
                                  rule_margin_m=(round(float(_rule[1]), 1) if _rule is not None else None),
                                  fail_step=_tr.get("fail_step"), targets=_tr.get("targets"),
                                  path=([[round(float(q[0]), 1), round(float(q[1]), 1)] for q in res[0]] if res is not None
                                        else _tr.get("partial")))
                    if res is not None and args.rule_verify:
                        ok_, _ = rule_ok(res[0])
                        if not ok_:
                            stats["rule_fail"] = stats.get("rule_fail", 0) + 1
                            res = None
                    if res is not None:
                        break
                if res is not None:
                    tier_buf = (tier_k, tier_m)
                    break
                stats["unsafe_follow"] += 1
            if res is None:
                continue
            pos, course = res
            # Label like the real data: a detour is a window whose OWN endpoint (the training goal)
            # is not reachable in a straight line, i.e. the 15 frames really bend around land.
            kind = "open" if planner.segment_is_clear(anchor, pos[-1]) else "detour"
            if args.rule_verify:
                # the eval rule's definition (exact land, plain buffer B): detour <=> the straight line to the window's
                # own endpoint (the training goal) enters the buffer.  The planner's inflated (1 + teacher_extra) B
                # geometry labelled ~half of the v5 "detours" whose straight line actually keeps B.
                seg_pts = anchor[None] + np.linspace(0.0, 1.0, 41)[:, None] * (pos[-1] - anchor)[None]
                c_line = shapely.distance(land_raw, shapely.points(seg_pts)) - r_h
                kind = "detour" if float(np.min(c_line)) < rule_B else "open"
            if args.insert_land and kind != "detour":
                stats["insert_not_detour"] = stats.get("insert_not_detour", 0) + 1
                continue
            if kind == "open" and open_here:
                continue
            if tag_ != "open" and rot != 0.0 and kind != "detour":
                stats["rotated_not_detour"] = stats.get("rotated_not_detour", 0) + 1
                continue
            if tag_ != "open" and rot != 0.0 and have_rot >= args.max_rot_frac * (have["detour"] + 1):
                stats["rot_cap"] = stats.get("rot_cap", 0) + 1
                continue
            if kind == "open" and args.open_ratio > 0.0:
                if have["open"] >= args.open_ratio * (have["detour"] + 1):
                    stats["quota_full"] += 1
                    continue
            elif have[kind] >= want[kind]:
                stats["quota_full"] += 1
                continue
            if kind == "open":
                from shapely.geometry import Point
                if planner.unified_land.distance(Point(*anchor)) > args.near_coast_m:
                    stats["far_from_coast"] += 1
                    continue
            # heading = synthetic step direction - real drift; body velocities are the real ones (speeds are
            # the real per-step speeds, so the whole real velocity/heading/course geometry is just rotated);
            # yaw rate = synthetic heading rate + the real (state - heading-rate) residual, or 0 where the
            # real ship reports no ROT at all.
            theta = np.array([wrap(c - d) for c, d in zip(course, drift)])
            prev_theta = np.concatenate([[TH[OBS - 1]], theta[:-1]])
            no_rot = bool(np.all(np.abs(R_raw) < 1e-9))
            fut = []
            prev_pos = np.vstack([anchor[None], pos[:-1]])
            for k in range(PRED):
                dth_syn = wrap(theta[k] - prev_theta[k])
                if args.labels_from_path:
                    vx, vy = (pos[k] - prev_pos[k]) / dt                       # world step velocity (consistent)
                    c_, s_ = math.cos(theta[k]), math.sin(theta[k])
                    u_k, v_ccw = vx * c_ + vy * s_, -vx * s_ + vy * c_
                    fut.append({"x": pos[k, 0], "y": pos[k, 1], "theta": theta[k], "u": u_k,
                                "v_naut": SCENARIO_SWAY_SIGN * v_ccw, "r_naut": SCENARIO_YAW_RATE_SIGN * dth_syn / dt})
                    continue
                r_naut = 0.0 if no_rot else R_raw[k] - (dth_syn - dth_real[k]) / dt   # nautical: +clockwise
                fut.append({"x": pos[k, 0], "y": pos[k, 1], "theta": theta[k], "u": U_raw[k],
                            "v_naut": V_raw[k], "r_naut": r_naut})
            prefix = args.name_prefix or f"syn_s{args.shard:03d}"
            name = f"{prefix}_{have['detour'] + have['open']:06d}" + ("" if args.ref_mode else ".xml")
            try:
                if args.ref_mode:
                    ref_f.write(json.dumps({
                        "id": name, "src": os.path.abspath(str(m["file_path"])), "ego": int(m["ego_id"]),
                        "start_frame": int(m["start_frame"]), "kind": kind, "speed_mean": round(v_mean, 3),
                        "rot_deg": round(math.degrees(rot), 1), "goal_scale": round(float(gsc), 2),
                        "tier": tier_buf[0], "teacher_buffer_m": round(float(tier_buf[1]), 1),
                        "L_eff": round(L_eff, 1), "gain": round(gain_, 3), "lookahead_m": round(look_, 1),
                        "steer": args.steer, "radius_l": round(float(used_rl), 2) if used_rl is not None else None,
                        "fut": [[round(float(f[k]), 5) for k in ("x", "y", "theta", "u", "v_naut", "r_naut")]
                                for f in fut],
                        **({"inserted_land": [[[round(float(x_), 2), round(float(y_), 2)]
                                               for x_, y_ in island.exterior.coords]]} if island is not None else {})})
                        + "\n")
                    ref_f.flush()
                else:
                    tmp = os.path.join(args.out_dir, name + ".tmp")          # atomic: readers never see half a file
                    write_xml(m["file_path"], tmp, m["ego_id"], times[0], fut)
                    os.replace(tmp, os.path.join(args.out_dir, name))
            except Exception as exc:
                stats["write_fail"] += 1
                continue
            have[kind] += 1
            if stats.fh is not None:
                _end_seg = _LS([tuple(anchor), tuple(pos[-1])])
                stats.log(event="WRITTEN", kind=kind, id=name,
                          endpoint_line_crosses_land=bool(_lr is not None and _lr.intersects(_end_seg)),
                          endpoint_dist_m=round(float(np.linalg.norm(pos[-1] - anchor)), 1),
                          endpoint_to_goal_m=round(float(np.linalg.norm(pos[-1] - goal)), 1))
            stats["rotated_detours"] += int(rot != 0.0)
            have_rot += int(tag_ != "open" and rot != 0.0)
            n_here += 1
            open_here = open_here or kind == "open"
            path_len = float(np.sum(np.linalg.norm(np.diff(np.vstack([anchor, pos]), axis=0), axis=1)))
            meta_f.write(json.dumps({"file": name, "src": os.path.basename(m["file_path"]), "ego": int(m["ego_id"]),
                                     "start_frame": int(m["start_frame"]), "kind": kind, "rot_deg": round(math.degrees(rot), 1), "goal_scale": round(float(gsc), 2),
                                     "speed_mean": round(v_mean, 3), "ship_len": round(L, 1),
                                     "path_m": round(path_len, 1), "chord_m": round(float(np.linalg.norm(pos[-1] - anchor)), 1),
                                     "route_nodes": len(route), "inserted": island is not None}) + "\n")
            meta_f.flush()
        if stats["scanned"] % 200 == 0:
            print(f"[shard {args.shard}] scanned {stats['scanned']} have {have} {time.time() - t0:.0f}s {stats}", flush=True)
    meta_f.close()
    if ref_f is not None:
        ref_f.close()
    print(f"[shard {args.shard}] DONE have {have} in {time.time() - t0:.0f}s {stats}", flush=True)


if __name__ == "__main__":
    main()
