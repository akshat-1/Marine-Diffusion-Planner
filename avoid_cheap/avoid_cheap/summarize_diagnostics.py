#!/usr/bin/env python3
"""Summarise the output directory written by ``train_job_4gpu_rl_diag.cmd``.

Reads (stdlib only, no torch / numpy):

* ``eval_<label>_seed<S>_<mode>.node0.log``  -- rank-0 stdout of one eval-only run.
  Parsed lines: ``📏 EVAL (...)``, ``📏 EVAL-BLOCKED ...`` and
  ``📏 EVAL-ANCHOR-REASONS(all)=... | (blocked)=...``.  ``label`` is ``base`` or
  ``rl`` (or anything alphanumeric); ``mode`` is ``raw`` or ``ema``.
* ``anchor_diagnostic.json`` -- output of ``anchor_diagnostic.py``.

The ``*_feasible`` metrics are intentionally not shown: "feasible" was defined as
"an anchor exists", which excludes exactly the scenes where the anchor builder
fails, so those numbers are selection-biased.  Look at the blocked / open split
instead.

Note on statistics: each log line is an average over the scenes seen by rank 0
only.  The "~1SE" column is a rough binomial bound over rank-0 blocked scenes; it
ignores that base and RL are evaluated on the same scenes (pairing makes the
real error smaller) and that per-scene crossing is a mean of G correlated
samples.  Use several seeds (``EVAL_SEEDS="0 1 2"``) for a proper across-seed SE.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

RUN_RE = re.compile(
    r"^eval_(?P<label>[A-Za-z0-9]+)_seed(?P<seed>\d+)_(?P<mode>raw|ema)\.node0\.log$"
)
NUM = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf|-inf)"
KV_RE = re.compile(r"([A-Za-z_]+)=" + NUM)
REASONS_RE = re.compile(
    r"EVAL-ANCHOR-REASONS\(all\)=(?P<all>.*?) \| \(blocked\)=(?P<blocked>.*?)"
    r"(?: \| \(detour\)=(?P<detour>.*))?$"
)

# (key, label, higher_is_better or None)
HEADLINE: List[Tuple[str, str, Optional[bool]]] = [
    ("policy_crossing_detour", "crossing | DETOUR scenes (routing)", False),
    ("policy_crossing_detour_expert_clear", "crossing | DETOUR & expert clear (clean)", False),
    ("policy_crossing_blocked", "crossing | blocked incl. start-in-land", False),
    ("policy_crossing_open", "crossing | open scenes", False),
    ("policy_crossing_all", "crossing | all scenes", False),
    ("policy_crossing_when_start_in_land", "crossing | start in buffered land", None),
    ("policy_reward", "mean reward | all scenes", True),
    ("spread_m", "sample spread (m)", None),
    ("blocked_fraction", "fraction blocked", None),
    ("start_in_buffered_land", "fraction start in buffered land", None),
    ("goal_in_buffered_land", "fraction goal in buffered land", None),
    ("detour_fraction", "fraction detour (blocked, start clear)", None),
    ("detour_expert_clear_fraction", "fraction detour & expert clear", None),
    ("expert_clear_fraction", "fraction expert path clear (raster)", None),
    ("anchor_exists_detour", "anchor exists | detour", None),
    ("anchor_exists_blocked", "anchor exists | blocked", None),
]

DERIVED_NOTE = (
    "* derived from older log lines: detour = blocked minus start-in-land; "
    "crossing_detour = (cross_blocked*blocked - cross_start*start) / (blocked - start); "
    "accurate to about +-1 scene of rounding"
)


def add_derived(metrics: Dict[str, object]) -> None:
    """Older logs have no *_detour keys.  'blocked' includes start-in-land scenes (its first
    sample is the start) and those scenes are ~100% crossing by construction, so recover the
    detour-only numbers algebraically."""
    if "policy_crossing_detour" in metrics:
        return
    bf = metrics.get("blocked_fraction")
    sf = metrics.get("start_in_buffered_land")
    cb = metrics.get("policy_crossing_blocked")
    cs = metrics.get("policy_crossing_when_start_in_land")
    if None in (bf, sf, cb, cs) or bf - sf <= 1e-9:
        return
    df = bf - sf
    metrics["detour_fraction"] = df
    metrics["policy_crossing_detour"] = (cb * bf - cs * sf) / df
    ae = metrics.get("anchor_exists_blocked")
    if ae is not None:
        metrics["anchor_exists_detour"] = ae * bf / df     # no anchor ever exists when the start is unclear
    metrics["_derived"] = {"policy_crossing_detour", "detour_fraction", "anchor_exists_detour"}


def _num(text: str) -> float:
    return float(text)


def parse_eval_log(path: Path) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "📏 EVAL-ANCHOR-REASONS" in line:
            m = REASONS_RE.search(line)
            if m:
                for key in ("all", "blocked", "detour"):
                    if m.group(key) is None:
                        continue
                    out[f"reasons_{key}"] = {
                        name: float(val)
                        for name, val in (
                            item.split(":", 1) for item in m.group(key).split(",") if ":" in item
                        )
                    }
        elif "📏 EVAL-BLOCKED" in line or "📏 EVAL (" in line:
            for key, val in KV_RE.findall(line):
                out[key] = _num(val)
            m = re.search(r"EVAL \((\d+) batches", line)
            if m:
                out["batches_rank0"] = float(m.group(1))
    add_derived(out)
    return out


def collect_runs(directory: Path) -> Dict[Tuple[str, int, str], Dict[str, object]]:
    runs: Dict[Tuple[str, int, str], Dict[str, object]] = {}
    for path in sorted(directory.glob("eval_*.node0.log")):
        m = RUN_RE.match(path.name)
        if not m:
            continue
        parsed = parse_eval_log(path)
        if "policy_crossing_all" in parsed:
            runs[(m["label"], int(m["seed"]), m["mode"])] = parsed
        else:
            print(f"[warn] {path.name}: no EVAL line found (run failed or still running?)")
    return runs


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "   n/a"
    return f"{value:.{digits}f}"


def _binom_se(p: float, n: float) -> Optional[float]:
    if n <= 0 or math.isnan(p):
        return None
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


def print_pair_table(runs, seed: int, mode: str, labels: List[str]) -> None:
    print(f"\n--- seed {seed} | weights: {mode} ---")
    cols = [lab for lab in labels if (lab, seed, mode) in runs]
    if not cols:
        return
    head = f"{'metric':42s}" + "".join(f"{lab:>12s}" for lab in cols)
    if len(cols) == 2:
        head += f"{'delta':>12s}{'~1SE':>9s}"
    print(head)
    for key, label, _better in HEADLINE:
        vals = [runs[(lab, seed, mode)].get(key) for lab in cols]
        if all(v is None for v in vals):
            continue
        derived = any(key in runs[(lab, seed, mode)].get("_derived", ()) for lab in cols)
        row = f"{label + (' *' if derived else ''):42s}" + "".join(f"{_fmt(v):>12s}" for v in vals)
        if len(cols) == 2 and None not in vals:
            row += f"{_fmt(vals[1] - vals[0]):>12s}"
            if key in ("policy_crossing_detour", "policy_crossing_blocked", "policy_crossing_detour_expert_clear"):
                r = runs[(cols[1], seed, mode)]
                frac_key = {"policy_crossing_detour": "detour_fraction",
                            "policy_crossing_blocked": "blocked_fraction",
                            "policy_crossing_detour_expert_clear": "detour_expert_clear_fraction"}[key]
                n_pop = r.get("scenes", 0.0) * r.get(frac_key, 0.0)
                row += f"{_fmt(_binom_se(vals[1], n_pop)):>9s}"
        print(row)
    first = runs[(cols[0], seed, mode)]
    scenes = first.get("scenes")
    if scenes:
        n_blocked = scenes * first.get("blocked_fraction", 0.0)
        n_start = scenes * first.get("start_in_buffered_land", 0.0)
        n_detour = scenes * first.get("detour_fraction", 0.0)
        print(f"(rank-0 scenes: {int(scenes)} | blocked: {int(round(n_blocked))} = "
              f"start-in-land {int(round(n_start))} + detour {int(round(n_detour))})")
    if any("_derived" in runs[(lab, seed, mode)] for lab in cols):
        print(DERIVED_NOTE)
    for lab in cols:
        r = runs[(lab, seed, mode)]
        need = ("policy_crossing_when_start_in_land", "start_in_buffered_land", "policy_crossing_detour",
                "detour_fraction", "policy_crossing_open", "blocked_fraction", "policy_crossing_all")
        if all(k in r for k in need):
            a = r["start_in_buffered_land"] * r["policy_crossing_when_start_in_land"]
            b = r["detour_fraction"] * r["policy_crossing_detour"]
            c = (1.0 - r["blocked_fraction"]) * r["policy_crossing_open"]
            tot = a + b + c
            if tot > 0:
                print(f"crossing decomposition [{lab}]: all={r['policy_crossing_all']:.4f} ~ "
                      f"start-in-land {a:.4f} ({100*a/tot:.0f}%) + detour {b:.4f} ({100*b/tot:.0f}%) "
                      f"+ open {c:.4f} ({100*c/tot:.0f}%)")
    for lab in cols:
        for key in ("blocked", "detour"):
            reasons = runs[(lab, seed, mode)].get(f"reasons_{key}")
            if reasons:
                shown = ", ".join(f"{k}={v:.3f}" for k, v in reasons.items() if v > 0)
                print(f"anchor reasons | {key} [{lab}]: {shown}")


def print_across_seeds(runs, mode: str, labels: List[str]) -> None:
    seeds = sorted({s for (lab, s, m) in runs if m == mode and lab in labels})
    if len(seeds) < 2 or len(labels) < 2:
        return
    base, other = labels[0], labels[1]
    paired = [s for s in seeds if (base, s, mode) in runs and (other, s, mode) in runs]
    if len(paired) < 2:
        return
    print(f"\n=== across {len(paired)} seeds (paired {other} - {base}) | weights: {mode} ===")
    print(f"{'metric':42s}{'mean delta':>12s}{'SE':>10s}{'t':>8s}")
    for key, label, _ in HEADLINE[:6]:
        deltas = [
            runs[(other, s, mode)][key] - runs[(base, s, mode)][key]
            for s in paired
            if key in runs[(other, s, mode)] and key in runs[(base, s, mode)]
        ]
        if len(deltas) < 2:
            continue
        mean = sum(deltas) / len(deltas)
        var = sum((d - mean) ** 2 for d in deltas) / (len(deltas) - 1)
        se = math.sqrt(var / len(deltas))
        t = mean / se if se > 0 else float("nan")
        print(f"{label:42s}{mean:>12.4f}{se:>10.4f}{t:>8.2f}")


def print_anchor_json(path: Path) -> None:
    print("\n=== anchor_diagnostic (CPU, real scenes) ===")
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", data)
    print(f"windows: {summary.get('windows')} | parse_failures: {summary.get('parse_failures')}")
    print(
        f"legacy anchor exists: {summary.get('anchor_exists_fraction', float('nan')):.3f} | "
        f"goal_valid: {summary.get('goal_valid_fraction', float('nan')):.3f}"
    )
    hard = summary.get("hardened")
    if hard:
        for key, title in (("all", "ALL windows"), ("straight_blocked", "BLOCKED windows")):
            b = hard.get(key, {})
            print(
                f"[{title}] n={b.get('windows')} | legacy={b.get('legacy_anchor_exists_fraction', float('nan')):.3f}"
                f" -> hardened={b.get('hardened_anchor_exists_fraction', float('nan')):.3f}"
            )
            reasons = {k: v for k, v in b.get("hardened_reasons", {}).items() if v}
            print(f"    hardened reasons: {reasons}")
        print(
            f"straight_blocked_fraction={hard.get('straight_blocked_fraction', float('nan')):.3f} | "
            f"start_in_buffered_land={hard.get('start_in_buffered_land_exact_fraction', float('nan')):.3f} | "
            f"goal_in_buffered_land={hard.get('goal_in_buffered_land_exact_fraction', float('nan')):.3f}"
        )
    stages = {k: v for k, v in summary.get("failure_stages", {}).items() if v}
    print(f"legacy failure stages: {stages}")


def _q(values: List[float], ps=(10, 50, 90)) -> List[float]:
    xs = sorted(values)
    return [round(xs[min(len(xs) - 1, int(p / 100 * (len(xs) - 1)))], 1) for p in ps] if xs else []


def _pct(rows: List[dict], key: str) -> str:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return f"{100 * sum(bool(v) for v in vals) / len(vals):5.0f}%" if vals else "   n/a"


def print_exact_geometry(rows: List[dict]) -> None:
    """Does the EXPERT itself pass the reward's buffer?  Uses exact shapely geometry (no raster)."""
    needed = {"expert_hits_buffered_exact", "expert_hits_land_exact", "straight_hits_land_exact",
              "hull_radius_m"}
    if not rows or not needed <= set(rows[0]):
        return
    clear_start = [r for r in rows if r["hardened_reason"] != "start_not_clear"]
    populations = [
        ("all windows", rows),
        ("start not clear", [r for r in rows if r["hardened_reason"] == "start_not_clear"]),
        ("start clear, straight line open", [r for r in clear_start if not r["straight_blocked"]]),
        ("DETOUR (blocked, start clear)", [r for r in clear_start if r["straight_blocked"]]),
        ("  of which no route in raster",
         [r for r in clear_start if r["straight_blocked"]
          and r["hardened_reason"] in ("descent_failed", "polyline_not_clear")]),
    ]
    print("\n=== exact geometry, no raster: does the EXPERT pass the reward's buffer? ===")
    print(f"{'population':34s}{'n':>6s}{'w/land':>8s}{'expert>buffer':>15s}{'expert>REAL land':>18s}"
          f"{'straight>REAL land':>20s}{'expert dist/R':>15s}")
    for name, grp in populations:
        if not grp:
            continue
        ratios = [r["expert_min_land_distance_m"] / r["hull_radius_m"] for r in grp
                  if r.get("expert_min_land_distance_m") is not None and r["hull_radius_m"] > 0]
        med = f"{sorted(ratios)[len(ratios) // 2]:.2f}" if ratios else "n/a"
        n_land = sum(1 for r in grp if r.get("expert_hits_land_exact") is not None)
        print(f"{name:34s}{len(grp):>6d}{n_land:>8d}{_pct(grp, 'expert_hits_buffered_exact'):>15s}"
              f"{_pct(grp, 'expert_hits_land_exact'):>18s}{_pct(grp, 'straight_hits_land_exact'):>20s}"
              f"{med:>15s}")
    print("w/land: windows that have any land polygon in range; ALL percentages are over those windows only "
          "(windows with no land nearby cannot hit it).")
    print("expert>buffer: the expert's own 15-waypoint path enters the hull-buffered land (radius "
          "0.5*max(L,W)+margin) the reward forbids;\nexpert>REAL land: it intersects the raw coastline "
          "polygon; expert dist/R: median nearest approach to real land divided by that radius (<1 = inside the buffer).")


def print_records_breakdown(path: Path) -> None:
    """Per-window breakdown from anchor_diagnostic_records.jsonl (stdlib only)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    needed = {"straight_blocked", "hardened_reason", "start_in_buffered_land_exact", "start_sdf_m"}
    if not rows or not needed <= set(rows[0]):
        print("\n(records file lacks hardened fields; rerun the anchor stage with the updated package)")
        return
    n = len(rows)
    blocked = [r for r in rows if r["straight_blocked"]]
    unclear = [r for r in rows if r["hardened_reason"] == "start_not_clear"]
    detour = [r for r in blocked if r["hardened_reason"] != "start_not_clear"]
    print("\n=== window breakdown from records (CPU, real scenes) ===")
    print(f"windows={n} | blocked={len(blocked)} ({100*len(blocked)/n:.1f}%) = "
          f"start-in-land {len([r for r in blocked if r['hardened_reason']=='start_not_clear'])} "
          f"+ DETOUR {len(detour)} ({100*len(detour)/n:.1f}% of windows)")
    if detour:
        h = sum(bool(r["hardened_anchor_exists"]) for r in detour)
        l = sum(bool(r["anchor_exists"]) for r in detour)
        reasons = {}
        for r in detour:
            reasons[r["hardened_reason"]] = reasons.get(r["hardened_reason"], 0) + 1
        print(f"anchor success in DETOUR windows: legacy {l}/{len(detour)} ({100*l/len(detour):.0f}%) -> "
              f"hardened {h}/{len(detour)} ({100*h/len(detour):.0f}%)  reasons={reasons}")
        print(f"detour straight-line penetration into buffered land (m, p10/p50/p90): "
              f"{_q([-r['straight_min_clearance_m'] for r in detour])}")
        print(f"detour goal distance (m, p10/p50/p90): {_q([r['goal_distance_m'] for r in detour])}")
    if unclear:
        exact = [r for r in unclear if r["start_in_buffered_land_exact"]]
        raster = [r for r in unclear if not r["start_in_buffered_land_exact"]]
        print(f"start-not-clear: {len(unclear)} ({100*len(unclear)/n:.1f}% of windows) = "
              f"exact-inside {len(exact)} + raster-only artifact {len(raster)}")
        for name, grp in (("exact-inside", exact), ("raster-only", raster)):
            if not grp:
                continue
            d = [r["start_sdf_m"] for r in grp]
            near = sum(1 for x in d if x >= -75.01) / len(d)
            adj = sum(1 for x in d if x >= -25.01) / len(d)
            deep = sum(1 for x in d if x < -300) / len(d)
            print(f"  {name:12s} n={len(grp):3d} | one cell from land {adj:.2f} | within 75 m {near:.2f} "
                  f"| deeper than 300 m {deep:.2f}")
        moving = sum(1 for r in unclear if r["goal_distance_m"] >= 100) / len(unclear)
        print(f"  expert travels >=100 m in 150 s in {100*moving:.0f}% of them (not berthed ships); "
              f"goal also inside buffered land in "
              f"{100*sum(bool(r['goal_in_buffered_land_exact']) for r in unclear)/len(unclear):.0f}%")
    print_exact_geometry(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="diagnostics output directory")
    parser.add_argument("--labels", default="base,rl", help="comma-separated run labels, reference first")
    args = parser.parse_args(argv)
    directory = Path(args.dir)
    labels = [x for x in args.labels.split(",") if x]

    print("=" * 78)
    print(f"DIAGNOSTIC SUMMARY  ({directory})")
    print("=" * 78)

    anchor_json = directory / "anchor_diagnostic.json"
    if anchor_json.is_file():
        try:
            print_anchor_json(anchor_json)
        except Exception as exc:  # keep the eval section even if this file is odd
            print(f"[warn] could not read {anchor_json.name}: {exc}")
    else:
        print("\n(no anchor_diagnostic.json: stage skipped or failed)")
    records_path = directory / "anchor_diagnostic_records.jsonl"
    if records_path.is_file():
        try:
            print_records_breakdown(records_path)
        except Exception as exc:
            print(f"[warn] could not read {records_path.name}: {exc}")

    runs = collect_runs(directory)
    if not runs:
        print("\n(no eval logs found)")
        return 0
    print("\n=== eval-only (policy rollouts on identical scenes per seed) ===")
    by_mode_seed: Dict[str, set] = defaultdict(set)
    for (_lab, seed, mode) in runs:
        by_mode_seed[mode].add(seed)
    for mode in sorted(by_mode_seed, key=lambda m: (m != "raw", m)):   # raw first
        for seed in sorted(by_mode_seed[mode]):
            print_pair_table(runs, seed, mode, labels)
        print_across_seeds(runs, mode, labels)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
