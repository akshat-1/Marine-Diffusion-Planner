#!/usr/bin/env python3
"""Convert synth_rollout.py records (rollouts_*.jsonl) into CommonOcean scenario XMLs (2026-12-20).

One XML per rollout: the source scenario with the ego's track replaced by [15 real history states] + [rollout
states] (time steps continue the history), the far goal as the planning problem's goal region, and a metadata
comment (<!-- synth_rollout:{...} -->) with id, source, goal, goal kind, A* route and per-step A* targets.
Other ships, land and dt are the source's.  Every written file is read back and the ego track compared with the
record (max position error must be < 0.05 m); mismatches are deleted and counted.

  python -m avoid_fixed.rollouts_to_xml --rollouts 'DIR/rollouts_*.jsonl' --sources SRC_DIR --out-dir OUT
Output: OUT/<id>.xml, OUT/index_<shard>.jsonl (id, xml, src, ego, steps, goal), OUT/convert_<shard>.json (counts).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from .inference_direct import _make_state
from .preparedataset import _ordered_states

OBS = 15


def write_rollout_xml(rec, src_path, out_path):
    from commonocean.common.file_reader import CommonOceanFileReader
    from commonocean.common.file_writer import CommonOceanFileWriter, OverwriteExistingFile
    from commonocean.planning.planning_problem import GoalRegion, PlanningProblem, PlanningProblemSet
    from commonocean.prediction.prediction import TrajectoryPrediction
    from commonocean.scenario.obstacle import DynamicObstacle
    from commonocean.scenario.trajectory import Trajectory
    from commonroad.common.util import Interval
    from commonroad.geometry.shape import Rectangle
    from commonroad.scenario.state import CustomState as State

    scenario, _ = CommonOceanFileReader(src_path).open()
    ego = scenario.obstacle_by_id(int(rec["ego"]))
    hist = _ordered_states(ego)[int(rec["start"]):int(rec["start"]) + OBS]
    if len(hist) != OBS:
        raise ValueError("source history shorter than 15 states")
    t0 = int(getattr(hist[-1], "time_step"))
    pred = [_make_state(np.array(r[:2], float), float(r[2]), float(r[3]), float(r[4]), float(r[5]), t0 + 1 + k,
                        template=hist[-1]) for k, r in enumerate(rec["traj"])]
    states = list(hist) + pred
    shape = getattr(ego, "obstacle_shape", None)
    if not hasattr(shape, "length") or float(getattr(shape, "length", 0.0)) <= 1.0:
        shape = Rectangle(length=float(rec["L"]), width=float(rec["W"]))      # the size the rollout was checked with
    new_ego = DynamicObstacle(
        obstacle_id=ego.obstacle_id, obstacle_type=ego.obstacle_type, obstacle_shape=shape,
        initial_state=states[0],
        prediction=TrajectoryPrediction(trajectory=Trajectory(initial_time_step=int(states[1].time_step),
                                                              state_list=states[1:]), shape=shape))
    scenario.remove_obstacle(ego)
    scenario.add_objects(new_ego)
    for ring in rec.get("inserted_land") or []:          # training-only island the rollout was planned around
        from .synth_rollout import land_obstacle
        scenario.add_objects(land_obstacle(scenario, ring))
    goal = np.array(rec["goal"], float)
    pp = PlanningProblem(planning_problem_id=ego.obstacle_id, initial_state=states[0], goal_region=GoalRegion([State(
        position=Rectangle(length=400.0, width=400.0, center=goal),          # arrival radius 200 m
        time_step=Interval(int(states[0].time_step), int(states[-1].time_step)))]))
    pps = PlanningProblemSet()
    pps.add_planning_problem(pp)
    CommonOceanFileWriter(scenario, pps, author="Marine Diffusion Planner",
                          source="synth_rollout (base ep100 EMA, A* waypoint rollout)").write_to_file(
        out_path, OverwriteExistingFile.ALWAYS)
    meta = {k: rec.get(k) for k in ("id", "src", "ego", "start", "goal", "goal_kind", "goal_dist_m", "land_on_line_m",
                                    "tier", "rule_B", "L_eff", "min_rule_margin_m", "path_ratio", "route",
                                    "stage_targets", "inserted_island", "inserted_land", "start_turn_deg", "dot_island")}
    meta["history_states"] = OBS
    meta["rollout_states"] = len(pred)
    with open(out_path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    txt = txt.replace("</commonOcean>", f"<!-- synth_rollout:{json.dumps(meta, separators=(',', ':'))} -->\n"
                                        "</commonOcean>", 1)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(txt)
    return [np.asarray(s.position[:2], float) for s in hist[-1:] + pred]


def read_back_error(out_path, rec):
    from commonocean.common.file_reader import CommonOceanFileReader
    sc, pps = CommonOceanFileReader(out_path).open()
    st = _ordered_states(sc.obstacle_by_id(int(rec["ego"])))
    if len(st) != OBS + len(rec["traj"]):
        return float("inf")
    P = np.array([s.position[:2] for s in st[OBS:]], float)
    return float(np.abs(P - np.array([r[:2] for r in rec["traj"]], float)).max())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", required=True, help="glob of rollouts_*.jsonl")
    ap.add_argument("--sources", required=True, help="directory with the source scenario XMLs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(args.rollouts))
    recs = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass                       # a half-written last line of a running writer
    recs.sort(key=lambda r: r["id"])
    recs = recs[args.shard::args.num_shards]
    if args.max:
        recs = recs[:args.max]
    C = {"records": len(recs), "written": 0, "skipped_existing": 0, "missing_source": 0, "error": 0,
         "readback_mismatch": 0}
    idx = open(os.path.join(args.out_dir, f"index_{args.shard:03d}.jsonl"), "a")
    for n, r in enumerate(recs):
        out = os.path.join(args.out_dir, f"{r['id']}.xml")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            C["skipped_existing"] += 1
            continue
        src = os.path.join(args.sources, r["src"])
        if not os.path.exists(src):
            C["missing_source"] += 1
            continue
        tmp = out + ".tmp"
        try:
            write_rollout_xml(r, src, tmp)
            err = read_back_error(tmp, r)
        except Exception as e:                     # noqa: BLE001
            C["error"] += 1
            print(f"error {r['id']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            if os.path.exists(tmp):
                os.remove(tmp)
            continue
        if not err < 0.05:
            C["readback_mismatch"] += 1
            os.remove(tmp)
            continue
        os.replace(tmp, out)
        C["written"] += 1
        idx.write(json.dumps({"id": r["id"], "xml": os.path.basename(out), "src": r["src"], "ego": r["ego"],
                              "start": r["start"], "rollout_steps": len(r["traj"]), "goal": r["goal"],
                              "goal_kind": r.get("goal_kind")}) + "\n")
        idx.flush()
        if (n + 1) % 100 == 0:
            print(f"[shard {args.shard}] {n + 1}/{len(recs)} {json.dumps(C)}", flush=True)
    json.dump(C, open(os.path.join(args.out_dir, f"convert_{args.shard:03d}.json"), "w"), indent=1)
    print(f"[shard {args.shard}] done {json.dumps(C)}", flush=True)


if __name__ == "__main__":
    main()
