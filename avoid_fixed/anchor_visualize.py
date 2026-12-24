"""Render real scenario windows so the expert/land conflict can be inspected by eye.

Reads ``anchor_diagnostic_records.jsonl`` (written by ``anchor_diagnostic``), picks windows
of one category, re-opens each scenario file, re-runs the SAME ``diagnose_window`` code with a
debug hook, and draws, in the ship's local frame (start at the origin):

* raw land polygons (dark)           - what the coastline data says
* exact hull-buffered land (red)     - radius 0.5*max(L,W)+margin, what the exact check uses
* raster forbidden cells (orange)    - the 50 m cells the reward / SDF actually uses
* expert path (blue, dots = 10 s)    - the dataset's own trajectory (what the policy imitates)
* straight line start->goal (dashed) - what "blocked" is measured on
* DP anchor path (green)             - the shortest legal route, when one exists
* start (green dot), goal (red star), hull radius (dotted circle at the start)

Primary categories (mutually exclusive, first match wins):

  raster_artifact  start not clear on the raster, but exact geometry says it is clear
  start_inside     ship starts inside exact buffered land
  no_route         start clear, straight line blocked, no legal route in the raster
  expert_land      start clear, straight line blocked, expert path hits REAL land
  margin_only      ... expert path enters the buffer but not real land
  went_around      ... expert path never enters the buffer (a true detour demonstration)
  open             straight line not blocked

Example:
  python -m avoid_fixed.anchor_visualize --scenario-dir DIR \\
      --records diagnostics/<job>/anchor_diagnostic_records.jsonl \\
      --category expert_land --n 9 --out viz_expert_land
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import anchor_diagnostic as _diag

CATEGORIES = (
    "raster_artifact", "start_inside", "no_route", "expert_land", "margin_only", "went_around", "open",
)


def category_of(record: Mapping[str, Any]) -> str:
    """Primary category of one diagnostic record (see module docstring)."""
    if record.get("hardened_reason") == "start_not_clear":
        return "start_inside" if record.get("start_in_buffered_land_exact") else "raster_artifact"
    if not record.get("straight_blocked"):
        return "open"
    if record.get("hardened_reason") in ("descent_failed", "polyline_not_clear", "goal_invalid"):
        return "no_route"
    if record.get("expert_hits_land_exact"):
        return "expert_land"
    if record.get("expert_hits_buffered_exact"):
        return "margin_only"
    return "went_around"


def select_records(records: Sequence[Mapping[str, Any]], category: str, n: int, seed: int = 0) -> list:
    """Deterministic sample of ``n`` records of ``category``, preferring distinct files."""
    pool = [r for r in records if category_of(r) == category]
    random.Random(seed).shuffle(pool)
    chosen, seen_files = [], set()
    for r in pool:                      # first pass: one window per file
        if len(chosen) >= n:
            break
        if r.get("file") not in seen_files:
            chosen.append(r)
            seen_files.add(r.get("file"))
    for r in pool:                      # second pass: fill up with repeats
        if len(chosen) >= n:
            break
        if r not in chosen:
            chosen.append(r)
    return chosen


def find_window(scenario: Any, ego_id: int, start_frame: int, obs_frames: int, pred_frames: int):
    for ship, frame, window in _diag.iter_valid_windows(scenario, obs_frames=obs_frames, pred_frames=pred_frames):
        if int(ship.obstacle_id) == int(ego_id) and int(frame) == int(start_frame):
            return ship, frame, window
    return None


# ── drawing (matplotlib imported lazily so the module imports without it) ────
def _polygons(geom: Any):
    if geom is None or getattr(geom, "is_empty", True):
        return
    kind = getattr(geom, "geom_type", "")
    if kind == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from _polygons(part)


def _patch(poly: Any, **kwargs):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath
    from shapely.geometry.polygon import orient

    poly = orient(poly, 1.0)                                 # exterior CCW, holes CW -> holes render as holes
    verts, codes = [], []
    for ring in [poly.exterior, *poly.interiors]:
        pts = np.asarray(ring.coords)
        verts.extend(pts.tolist())
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(pts) - 2) + [MplPath.CLOSEPOLY])
    return PathPatch(MplPath(verts, codes), **kwargs)


def _clip(geom: Any, box_bounds: Sequence[float]):
    if geom is None or getattr(geom, "is_empty", True):
        return None
    from shapely.geometry import box
    try:
        return geom.intersection(box(*box_bounds))
    except Exception:
        try:
            return geom.buffer(0).intersection(box(*box_bounds))
        except Exception:
            return None


def crop_bounds(dbg: Mapping[str, Any], min_half_m: float = 250.0, pad_frac: float = 0.35) -> tuple:
    """Square view around everything that matters (start, expert, goal, anchor)."""
    pts = [np.zeros((1, 2)), np.asarray(dbg["expert_path"]), np.asarray(dbg["goal_xy"])[None, :]]
    if dbg.get("anchor_path") is not None:
        pts.append(np.asarray(dbg["anchor_path"]))
    allp = np.vstack(pts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    center = 0.5 * (lo + hi)
    half = max(0.5 * float((hi - lo).max()) * (1.0 + pad_frac), min_half_m)
    return (center[0] - half, center[1] - half, center[0] + half, center[1] + half)


def draw_window(ax: Any, dbg: Mapping[str, Any], record: Mapping[str, Any], *, title_prefix: str = "") -> None:
    """Draw one window on a matplotlib axis (no I/O)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    x0, y0, x1, y1 = bounds = crop_bounds(dbg)
    # raster cells the reward actually forbids
    mask, org, cell = dbg.get("raster_land_mask"), dbg.get("raster_origin_xy"), dbg.get("raster_cell_m")
    if mask is not None and org is not None and cell:
        h, w = mask.shape
        ax.imshow(
            np.ma.masked_where(~mask, np.ones(mask.shape)), origin="lower", cmap="Oranges", vmin=0, vmax=2,
            alpha=0.55, interpolation="nearest", zorder=1,
            extent=(org[0] - cell / 2, org[0] + (w - 0.5) * cell, org[1] - cell / 2, org[1] + (h - 0.5) * cell),
        )
    for poly in _polygons(_clip(dbg.get("forbidden"), bounds)):
        ax.add_patch(_patch(poly, facecolor="#e41a1c", edgecolor="#e41a1c", alpha=0.18, linewidth=1.0, zorder=2))
    for poly in _polygons(_clip(dbg.get("local_land"), bounds)):
        ax.add_patch(_patch(poly, facecolor="#2b2b2b", edgecolor="black", alpha=0.85, linewidth=0.8, zorder=3))

    expert = np.asarray(dbg["expert_path"])
    ax.plot(expert[:, 0], expert[:, 1], "-", color="#1f77b4", linewidth=1.8, zorder=5)
    ax.plot(expert[1:, 0], expert[1:, 1], "o", color="#1f77b4", markersize=3.2, zorder=6)
    goal = np.asarray(dbg["goal_xy"])
    ax.plot([0, goal[0]], [0, goal[1]], "--", color="black", linewidth=1.0, zorder=4)
    if dbg.get("anchor_path") is not None:
        a = np.asarray(dbg["anchor_path"])
        ax.plot(a[:, 0], a[:, 1], "-", color="#2ca02c", linewidth=2.0, zorder=7)
    ax.plot([0], [0], "o", color="#2ca02c", markeredgecolor="black", markersize=8, zorder=9)
    ax.plot([goal[0]], [goal[1]], "*", color="#d62728", markeredgecolor="black", markersize=13, zorder=9)
    ax.add_patch(Circle((0, 0), float(dbg["hull_radius_m"]), fill=False, linestyle=":", edgecolor="gray",
                        linewidth=1.0, zorder=8))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", linewidth=0.5, zorder=0)
    ax.tick_params(labelsize=6)
    d = record.get("expert_min_land_distance_m")
    flags = (f"expert>buf={record.get('expert_hits_buffered_exact')} "
             f"expert>land={record.get('expert_hits_land_exact')} "
             f"anchor={record.get('hardened_reason')}")
    ax.set_title(
        f"{title_prefix}{record.get('file')} ego {record.get('ego_id')} f{record.get('start_frame')}\n"
        f"R={dbg['hull_radius_m']:.0f} m  goal={record.get('goal_distance_m', float('nan')):.0f} m  "
        f"expert-land dist={'n/a' if d is None else f'{d:.0f} m'}\n{flags}",
        fontsize=6.5,
    )
    ax._viz_legend = [  # noqa: SLF001 - consumed by render_sheet
        Line2D([0], [0], color="#2b2b2b", lw=6, label="real land"),
        Line2D([0], [0], color="#e41a1c", lw=6, alpha=0.35, label="exact buffer"),
        Line2D([0], [0], color="#ff9a3c", lw=6, alpha=0.6, label="raster forbidden cells"),
        Line2D([0], [0], color="#1f77b4", marker="o", lw=1.8, label="expert (10 s dots)"),
        Line2D([0], [0], color="black", ls="--", lw=1, label="straight to goal"),
        Line2D([0], [0], color="#2ca02c", lw=2, label="DP anchor"),
    ]


def render_sheet(items: Sequence[tuple], path: str, *, cols: int = 3, dpi: int = 110, title: str = "") -> str:
    """Contact sheet of ``(debug, record)`` pairs as one PNG; returns the path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(1, len(items))
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.9 * rows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k < len(items):
            draw_window(ax, items[k][0], items[k][1], title_prefix=f"[{k + 1}] ")
        else:
            ax.axis("off")
    legend = next((getattr(a, "_viz_legend", None) for a in axes.ravel() if hasattr(a, "_viz_legend")), None)
    if legend:
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.07 if rows == 1 else 0.045, 1, 0.97 if title else 1.0))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────
def _parser() -> argparse.ArgumentParser:
    base = _diag._parser().parse_args(["--scenario-dir", "."])          # reuse the diagnostic's defaults
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario-dir", required=True)
    p.add_argument("--records", required=True, help="anchor_diagnostic_records.jsonl")
    p.add_argument("--category", choices=CATEGORIES, default="expert_land")
    p.add_argument("--n", type=int, default=9)
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output directory (default: <records dir>/viz_<category>)")
    p.add_argument("--individual", action="store_true", help="also write one PNG per window")
    p.add_argument("--dpi", type=int, default=110)
    for name in ("obs_frames", "pred_frames", "cell_size_m", "half_extent_m", "land_margin_m",
                 "anchor_speed_max", "anchor_jitter_m"):
        flag = "--" + name.replace("_", "-")
        p.add_argument(flag, type=type(getattr(base, name)), default=getattr(base, name))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        print("[ERROR] matplotlib is required for rendering: pip install matplotlib", file=sys.stderr)
        return 2
    records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen = select_records(records, args.category, args.n, args.seed)
    out = Path(args.out) if args.out else Path(args.records).resolve().parent / f"viz_{args.category}"
    out.mkdir(parents=True, exist_ok=True)
    counts = {c: sum(category_of(r) == c for r in records) for c in CATEGORIES}
    print(f"records: {len(records)} | category counts: {counts}")
    if not chosen:
        print(f"[WARN] no records in category '{args.category}'")
        return 1

    from .maritime_raster import RasterFieldSpec
    spec = RasterFieldSpec(args.cell_size_m, args.half_extent_m)
    rng = np.random.default_rng(args.seed + 12345)
    items = []
    for record in chosen:
        path = Path(args.scenario_dir) / record["file"]
        try:
            scenario, _ = _diag.CommonOceanFileReader(str(path)).open()
        except Exception as exc:
            print(f"[WARN] cannot open {path.name}: {exc}")
            continue
        found = find_window(scenario, record["ego_id"], record["start_frame"], args.obs_frames, args.pred_frames)
        if found is None:
            print(f"[WARN] window not found: {path.name} ego={record['ego_id']} f={record['start_frame']}")
            continue
        ship, frame, window = found
        dbg: dict = {}
        fresh = _diag.diagnose_window(
            scenario, ship, frame, window, obs_frames=args.obs_frames, pred_frames=args.pred_frames,
            spec=spec, land_margin_m=args.land_margin_m, anchor_speed_max=args.anchor_speed_max,
            anchor_jitter_m=args.anchor_jitter_m, rng=rng, debug=dbg,
        )
        fresh["file"] = record["file"]
        if category_of(fresh) != args.category:
            print(f"[WARN] {path.name} ego={record['ego_id']} re-classified as '{category_of(fresh)}' "
                  f"(records may come from a different diagnostic version/settings)")
        items.append((dbg, fresh))
        print(f"[{len(items)}/{len(chosen)}] {path.name} ego={record['ego_id']} f={frame} -> {category_of(fresh)}")
    if not items:
        print("[ERROR] nothing rendered")
        return 1
    sheet = render_sheet(items, str(out / f"sheet_{args.category}.png"), cols=args.cols, dpi=args.dpi,
                         title=f"category: {args.category} ({len(items)} windows, local frame, metres)")
    print(f"wrote {sheet}")
    if args.individual:
        for k, pair in enumerate(items, 1):
            render_sheet([pair], str(out / f"{args.category}_{k:02d}.png"), cols=1, dpi=args.dpi)
        print(f"wrote {len(items)} individual PNGs to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
