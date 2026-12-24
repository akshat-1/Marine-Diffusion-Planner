#!/usr/bin/env python3
"""
Multi-Goal Benchmark Runner.

For each scenario, generates THREE goal positions that force turning behavior
relative to the Ego vessel's initial heading, then runs goal-conditioned
diffusion inference for each goal:

  1. forward:   along initial heading, far away (default 10 km)
  2. perp:      perpendicular (90 deg) to initial heading, far away (default 10 km)
  3. opposite:  directly against initial heading, medium distance (default 3 km)

NOTE ON DISTANCE: A literal ">1000 km" goal is physically unreachable for a
vessel benchmark and far out-of-distribution for the diffusion model. The far
goals default to 10 km, matching the maximum 10 km continuous-inference scale
already validated in this project (see CONTEXT.md).

Usage:
  python3 run_multi_goal_eval.py --limit 3
  python3 run_multi_goal_eval.py --xml downloaded_scenarios/scenario_004872.xml
  python3 run_multi_goal_eval.py --limit 5 --modes forward,perp,opposite --max-frames 1200
"""

import os
import sys
import glob
import time
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INFERENCE_SCRIPT = os.path.join(SCRIPT_DIR, "inference.py")
PYTHON_EXEC = sys.executable  # run with the same interpreter invoking this script

import time
import logging
from evaluation_contract import (
    build_evaluation_metadata,
    derived_run_seed,
    evaluation_source_files,
    save_results_with_metadata,
    validate_checkpoint_file,
)

# Force unbuffered stdout/stderr streams
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

RUN_MULTI_LIVE_LOG_PATH = os.path.join(SCRIPT_DIR, "run_multi_goal_eval.log")

def live_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    msg = sep.join(map(str, args))
    timestamp = time.strftime("[%H:%M:%S]")
    line = f"{timestamp}[INFO] {msg}"

    sys.stdout.write(line + end)
    sys.stdout.flush()
    try:
        with open(RUN_MULTI_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + end)
            f.flush()
    except Exception:
        pass

import builtins
builtins.print = live_print

# Configure logging
class UnbufferedFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

logger = logging.getLogger("run_multi_goal_eval")
logger.setLevel(logging.INFO)
file_h = UnbufferedFileHandler(RUN_MULTI_LIVE_LOG_PATH, mode="a", encoding="utf-8")
file_h.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
console_h = logging.StreamHandler(sys.stdout)
console_h.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
logger.addHandler(file_h)
logger.addHandler(console_h)


def build_cmd(xml_path, mode, args, out_path):
    cmd = [
        PYTHON_EXEC, INFERENCE_SCRIPT,
        "--xml", xml_path,
        "--goal-mode", mode,
        "--max-frames", str(args.max_frames),
        "--arrival-dist", str(args.arrival_dist),
        "--perp-side", args.perp_side,
        "--goal-forward-dist", str(args.goal_forward_dist),
        "--goal-perp-dist", str(args.goal_perp_dist),
        "--goal-opposite-dist", str(args.goal_opposite_dist),
        "--output", out_path,
    ]
    if args.checkpoint:
        cmd += ["--checkpoint", args.checkpoint]
    if args.ego_id is not None:
        cmd += ["--ego-id", str(args.ego_id)]
    if args.random_ego:
        cmd += ["--random-ego"]
    if args.seed is not None:
        cmd += ["--seed", str(derived_run_seed(args.seed, xml_path, mode))]
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Run 3-goal (forward/perp/opposite) benchmark inference per scenario")
    parser.add_argument("--xml", type=str, default=None, help="Single scenario XML to process")
    parser.add_argument("--scenario-dir", type=str, default=os.path.join(SCRIPT_DIR, "downloaded_scenarios"))
    parser.add_argument("--limit", type=int, default=3, help="Number of scenarios to process (from sorted dir listing)")
    parser.add_argument("--out-dir", type=str, default=os.path.join(SCRIPT_DIR, "multi_goal_results"))
    parser.add_argument("--modes", type=str, default="forward,perp,opposite", help="Comma-separated goal modes to run")
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--stages", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--arrival-dist", type=float, default=200.0)
    parser.add_argument("--perp-side", type=str, default="right", choices=["left", "right"])
    parser.add_argument("--goal-forward-dist", type=float, default=10000.0)
    parser.add_argument("--goal-perp-dist", type=float, default=10000.0)
    parser.add_argument("--goal-opposite-dist", type=float, default=3000.0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--ego-id", type=int, default=None)
    parser.add_argument("--random-ego", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-legacy-checkpoint", action="store_true", help="Explicitly allow checkpoints without schema-2 metadata")
    args = parser.parse_args()

    if args.stages is not None:
        print("--stages is deprecated for the multi-goal runner and is ignored; inference uses its configured horizon.")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    if args.xml:
        xml_files = [args.xml]
    else:
        xml_files = sorted(glob.glob(os.path.join(args.scenario_dir, "*.xml")))[:args.limit]
    if not xml_files:
        print(f"No scenario XMLs found (xml={args.xml}, dir={args.scenario_dir})")
        return 1

    if args.checkpoint:
        try:
            validate_checkpoint_file(
                args.checkpoint, allow_legacy=args.allow_legacy_checkpoint
            )
        except Exception as exc:
            print(f"Checkpoint validation failed: {exc}")
            return 1

    summary = []
    for xml_path in xml_files:
        base = os.path.splitext(os.path.basename(xml_path))[0]
        print(f"\n{'='*70}\nSCENARIO: {os.path.basename(xml_path)}\n{'='*70}")
        for mode in modes:
            out_path = os.path.join(args.out_dir, f"predicted_{base}_{mode}.xml")
            cmd = build_cmd(xml_path, mode, args, out_path)
            print(f"\n>>> GOAL MODE: {mode}  ->  {os.path.basename(out_path)}")
            t0 = time.time()
            # A previous XML must not turn a failed subprocess into a false success.
            if os.path.exists(out_path):
                os.remove(out_path)
            try:
                proc = subprocess.run(cmd, cwd=SCRIPT_DIR)
                command_error = None
            except Exception as exc:
                proc = None
                command_error = exc
            elapsed = time.time() - t0
            ok = proc is not None and (proc.returncode == 0) and os.path.exists(out_path)
            failure = None
            if not ok:
                if command_error is not None:
                    failure = str(command_error)
                elif proc is not None and proc.returncode != 0:
                    failure = f"inference exited with return code {proc.returncode}"
                else:
                    failure = "inference produced no output XML"
            summary.append(dict(scenario=os.path.basename(xml_path), mode=mode,
                                output=out_path, ok=ok,
                                status="success" if ok else "failed",
                                processing_failed=not ok,
                                evaluation_failed=not ok,
                                error=failure,
                                seconds=round(elapsed, 1)))
            print(f"<<< {mode}: {'OK' if ok else 'FAILED'} ({elapsed:.1f}s)")

    summary_path = os.path.join(args.out_dir, "multi_goal_summary.json")
    summary_metadata = build_evaluation_metadata(
        checkpoint_path=args.checkpoint,
        scenario_paths=xml_files,
        config={
            "runner": "multi_goal",
            "modes": modes,
            "max_frames": args.max_frames,
            "arrival_dist": args.arrival_dist,
            "perp_side": args.perp_side,
            "goal_forward_dist": args.goal_forward_dist,
            "goal_perp_dist": args.goal_perp_dist,
            "goal_opposite_dist": args.goal_opposite_dist,
            "ego_id": args.ego_id,
            "random_ego": args.random_ego,
        },
        seed=args.seed,
        use_ema=False,
        source_files=evaluation_source_files(__file__),
        repo_root=SCRIPT_DIR,
    )
    save_results_with_metadata(
        summary_path,
        summary_path + ".meta.json",
        summary,
        summary_metadata,
    )

    print(f"\n{'='*70}\nMULTI-GOAL BENCHMARK SUMMARY ({summary_path})\n{'='*70}")
    for s in summary:
        status = "OK" if s["ok"] else "FAILED"
        print(f"  [{status:6s}] {s['scenario']:26s} {s['mode']:9s} {s['seconds']:8.1f}s  {os.path.basename(s['output'])}")
    n_ok = sum(1 for s in summary if s["ok"])
    print(f"\n{n_ok}/{len(summary)} runs succeeded.")
    return 1 if n_ok != len(summary) else 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
