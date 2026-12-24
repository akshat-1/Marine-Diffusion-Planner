"""Measure WHAT the expert's own path crosses, obstacle by obstacle (exact geometry, no raster).

For each window of the chosen categories the scenario is re-opened and the expert path (start
state + the pred_frames future states, world frame) is intersected with every static obstacle
polygon.  Per crossed obstacle it reports its declared type, how thin it is, and how much of the
path lies inside it; per window it assigns ONE class (first match wins):

  inside_land        the expert path lies mostly inside one land polygon (>= INSIDE_FRACTION of its
                     length, or >= INSIDE_MIN_M): the polygon covers water the ship really sails on
  ends_on_land_edge  the last waypoint is inside / on the polygon and only a short stretch overlaps
                     (<= SHORT_OVERLAP_M): the ship ends at the shore (berth, pier, landing)
  thin_crossing      short overlap (<= SHORT_OVERLAP_M) of a thin polygon (thin index <= THIN_M):
                     the ship crosses a strip-like feature (pier, jetty, dike, bridge-like band)
  other_crossing     anything else that intersects land
  none               the path does not touch any static obstacle

``thin index`` = 2*area/perimeter: about the strip width for long thin shapes, about half the width
for compact ones, so small values mean "strip or outline", large values mean "landmass".

Example:
  python -m avoid_fixed.anchor_inspect --scenario-dir DIR --records anchor_diagnostic_records.jsonl \\
      --categories "expert_land no_route start_inside margin_only" --out inspect_out
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import anchor_diagnostic as _diag
from .anchor_visualize import CATEGORIES, category_of, find_window

INSIDE_FRACTION = 0.5       # path fraction inside one polygon => inside_land
INSIDE_MIN_M = 200.0        # ... or at least this many metres inside
SHORT_OVERLAP_M = 100.0     # overlap at most this long counts as a "crossing" / "touch"
THIN_M = 80.0               # thin index at most this => strip-like feature
CLASSES = ("inside_land", "ends_on_land_edge", "thin_crossing", "other_crossing", "none")


def expert_world_path(window: Sequence[Any], obs_frames: int, pred_frames: int) -> np.ndarray:
    """Start state + the future states in the world frame, shape ``[pred_frames + 1, 2]``."""
    return np.vstack([np.asarray(window[i].position, dtype=np.float64)
                      for i in range(obs_frames - 1, obs_frames + pred_frames)])


def _type_name(obstacle: Any) -> str:
    t = getattr(obstacle, "obstacle_type", None)
    if t is None:
        return "unknown"
    return str(getattr(t, "name", None) or t)


def crossed_obstacles(static_obstacles: Sequence[Any], path_xy: np.ndarray) -> list[dict[str, Any]]:
    """Metrics for every static obstacle the path touches (empty list if none)."""
    from shapely.geometry import LineString, Point

    path = np.asarray(path_xy, dtype=np.float64)
    if len(np.unique(np.round(path, 6), axis=0)) < 2:
        line = Point(float(path[0, 0]), float(path[0, 1]))
    else:
        line = LineString(path.tolist())
    end = Point(float(path[-1, 0]), float(path[-1, 1]))
    start = Point(float(path[0, 0]), float(path[0, 1]))
    path_len = float(line.length)
    rows = []
    for k, obstacle in enumerate(static_obstacles):
        shp = getattr(getattr(obstacle, "obstacle_shape", None), "shapely_object", None)
        if shp is None or getattr(shp, "is_empty", True):
            continue
        try:
            if not line.intersects(shp):
                continue
            overlap = float(line.intersection(shp).length)
        except Exception:                                   # invalid geometry: repair once
            try:
                shp = shp.buffer(0)
                if not line.intersects(shp):
                    continue
                overlap = float(line.intersection(shp).length)
            except Exception:
                continue
        area, perimeter = float(shp.area), float(shp.length)
        rows.append({
            "obstacle_index": k,
            "obstacle_id": getattr(obstacle, "obstacle_id", None),
            "obstacle_type": _type_name(obstacle),
            "area_m2": area,
            "perimeter_m": perimeter,
            "thin_index_m": (2.0 * area / perimeter) if perimeter > 0 else 0.0,
            "n_parts": len(shp.geoms) if hasattr(shp, "geoms") else 1,
            "n_holes": sum(len(p.interiors) for p in (shp.geoms if hasattr(shp, "geoms") else [shp])
                           if hasattr(p, "interiors")),
            "overlap_m": overlap,
            "path_len_m": path_len,
            "overlap_fraction": overlap / path_len if path_len > 0 else 1.0,
            "end_dist_m": float(shp.distance(end)),
            "start_dist_m": float(shp.distance(start)),
        })
    return rows


def classify_window(rows: Sequence[Mapping[str, Any]]) -> tuple[str, Optional[Mapping[str, Any]]]:
    """(class, the obstacle that decides it) from ``crossed_obstacles`` output."""
    if not rows:
        return "none", None
    for r in sorted(rows, key=lambda r: -r["overlap_m"]):
        if r["overlap_fraction"] >= INSIDE_FRACTION or r["overlap_m"] >= INSIDE_MIN_M:
            return "inside_land", r
    ending = [r for r in rows if r["end_dist_m"] <= 1.0 and r["overlap_m"] <= SHORT_OVERLAP_M]
    if ending:
        return "ends_on_land_edge", max(ending, key=lambda r: r["overlap_m"])
    thin = [r for r in rows if r["overlap_m"] <= SHORT_OVERLAP_M and r["thin_index_m"] <= THIN_M]
    if thin:
        return "thin_crossing", min(thin, key=lambda r: r["thin_index_m"])
    return "other_crossing", max(rows, key=lambda r: r["overlap_m"])


def summarize(window_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts per (record category, class) plus medians and obstacle-type counts."""
    by_cat: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    types: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    thin: dict[str, list] = collections.defaultdict(list)
    overlap: dict[str, list] = collections.defaultdict(list)
    for w in window_rows:
        by_cat[w["category"]][w["class"]] += 1
        d = w.get("decisive")
        if d:
            types[w["category"]][d["obstacle_type"]] += 1
            thin[w["category"]].append(d["thin_index_m"])
            overlap[w["category"]].append(d["overlap_m"])
    out: dict[str, Any] = {}
    for cat, counter in by_cat.items():
        n = sum(counter.values())
        out[cat] = {
            "windows": n,
            "classes": {c: counter.get(c, 0) for c in CLASSES},
            "class_fractions": {c: counter.get(c, 0) / n for c in CLASSES},
            "decisive_obstacle_types": dict(types[cat]),
            "decisive_thin_index_m_median": statistics.median(thin[cat]) if thin[cat] else None,
            "decisive_overlap_m_median": statistics.median(overlap[cat]) if overlap[cat] else None,
        }
    return out


def format_summary(summary: Mapping[str, Any]) -> str:
    lines = [f"{'category':16s}{'n':>5s}" + "".join(f"{c:>20s}" for c in CLASSES)]
    for cat in sorted(summary):
        s = summary[cat]
        lines.append(f"{cat:16s}{s['windows']:>5d}" + "".join(
            f"{s['classes'][c]:>13d} ({100 * s['class_fractions'][c]:3.0f}%)" for c in CLASSES))
    lines.append("")
    for cat in sorted(summary):
        s = summary[cat]
        med_t, med_o = s["decisive_thin_index_m_median"], s["decisive_overlap_m_median"]
        lines.append(f"{cat}: decisive obstacle types {s['decisive_obstacle_types']} | "
                     f"median thin index {'n/a' if med_t is None else f'{med_t:.0f} m'} | "
                     f"median path overlap {'n/a' if med_o is None else f'{med_o:.0f} m'}")
    lines.append(f"(thresholds: inside >= {INSIDE_FRACTION:.0%} of path or {INSIDE_MIN_M:.0f} m; short overlap <= "
                 f"{SHORT_OVERLAP_M:.0f} m; thin index <= {THIN_M:.0f} m)")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    base = _diag._parser().parse_args(["--scenario-dir", "."])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--records", required=True, help="anchor_diagnostic_records.jsonl")
    p.add_argument("--categories", default="expert_land no_route start_inside margin_only",
                   help="space/comma separated record categories (%s)" % ", ".join(CATEGORIES))
    p.add_argument("--max-per-category", type=int, default=200)
    p.add_argument("--out", default=None, help="output directory (default: <records dir>/inspect)")
    p.add_argument("--obs-frames", type=int, default=base.obs_frames)
    p.add_argument("--pred-frames", type=int, default=base.pred_frames)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    cats = [c for c in args.categories.replace(",", " ").split() if c]
    bad = [c for c in cats if c not in CATEGORIES]
    if bad:
        print(f"[ERROR] unknown categories {bad}; choose from {CATEGORIES}", file=sys.stderr)
        return 2
    records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    out = Path(args.out) if args.out else Path(args.records).resolve().parent / "inspect"
    out.mkdir(parents=True, exist_ok=True)

    todo = []
    for cat in cats:
        todo.extend([r for r in records if category_of(r) == cat][: args.max_per_category])
    print(f"records: {len(records)} | inspecting {len(todo)} windows in {cats}")
    window_rows, skipped = [], 0
    cache: dict[str, Any] = {}
    for n, record in enumerate(todo, 1):
        path = Path(args.scenario_dir) / record["file"]
        try:
            if record["file"] not in cache:
                cache[record["file"]] = _diag.CommonOceanFileReader(str(path)).open()[0]
            scenario = cache[record["file"]]
        except Exception as exc:
            print(f"[WARN] cannot open {path.name}: {exc}")
            skipped += 1
            continue
        found = find_window(scenario, record["ego_id"], record["start_frame"], args.obs_frames, args.pred_frames)
        if found is None:
            print(f"[WARN] window not found: {path.name} ego={record['ego_id']} f={record['start_frame']}")
            skipped += 1
            continue
        _ship, _frame, window = found
        rows = crossed_obstacles(scenario.static_obstacles,
                                 expert_world_path(window, args.obs_frames, args.pred_frames))
        cls, decisive = classify_window(rows)
        window_rows.append({
            "file": record["file"], "ego_id": record["ego_id"], "start_frame": record["start_frame"],
            "category": category_of(record), "class": cls, "decisive": decisive, "crossed": rows,
            "goal_distance_m": record.get("goal_distance_m"),
        })
        d = decisive or {}
        print(f"[{n}/{len(todo)}] {path.name} ego={record['ego_id']} {category_of(record):16s} -> {cls:18s} "
              f"type={d.get('obstacle_type', '-')} thin={d.get('thin_index_m', float('nan')):.0f} m "
              f"overlap={d.get('overlap_m', float('nan')):.0f} m end_dist={d.get('end_dist_m', float('nan')):.0f} m")
    if not window_rows:
        print("[ERROR] nothing inspected")
        return 1
    summary = summarize(window_rows)
    text = format_summary(summary)
    print("\n" + text)
    (out / "inspect_windows.jsonl").write_text(
        "\n".join(json.dumps(w, default=float) for w in window_rows) + "\n", encoding="utf-8")
    (out / "inspect_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (out / "inspect_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nwrote {out}  (skipped {skipped})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
