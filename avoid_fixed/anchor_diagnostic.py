#!/usr/bin/env python3
"""Bounded CPU-only diagnostics for raster-derived anchor trajectories.

The RL evaluator historically reported ``anchor_failed_but_geodesic_valid``.
That name is easy to over-interpret: ``reward_geodesic_valid`` only says that
an in-bounds goal was snapped to some free raster cell. It says nothing about
whether the ego origin is outside hull-buffered land, belongs to the goal's
free-space component, or can be converted into clear finite-horizon actions.

This module separates those cases on a deterministic, bounded sample of XML
files and sliding windows. It does not load a checkpoint, use CUDA, create a
full dataset index, or write a raster cache.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import zlib
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np
from commonocean.common.file_reader import CommonOceanFileReader

from .anchor_planner import (
    ANCHOR_REASONS,
    _jitter,
    _smooth,
    _subsample,
    build_anchor_actions,
    geodesic_descent_path,
    path_is_clear,
    resample_to_actions,
    sample_grid,
    segment_min_clearance,
)
from .maritime_raster import (
    conservative_hull_radius,
    DEFAULT_CELL_SIZE_M,
    DEFAULT_HALF_EXTENT_M,
    RasterFieldSpec,
    _nearest_free_cell,
    build_navigation_rasters,
    buffer_land_for_hull,
    geometry_from_static_obstacles,
    localize_geometry,
    point_clear_of_forbidden_land,
)
from .preparedataset import _elapsed_seconds, _ordered_states


_FAILURE_STAGES = (
    "goal_invalid",
    "start_in_buffered_land_exact",
    "start_raster_land",
    "start_disconnected",
    "descent_failed",
    "goal_snap_path_not_clear",
    "raw_path_not_clear",
    "smoothed_path_not_clear",
    "action_resample_failed",
    "action_chord_not_clear",
)


def _local_position(position: Sequence[float], anchor_xy: Sequence[float], heading: float) -> np.ndarray:
    delta = np.asarray(position, dtype=np.float64)[:2] - np.asarray(anchor_xy, dtype=np.float64)
    cosine = math.cos(heading)
    sine = math.sin(heading)
    return np.asarray(
        [cosine * delta[0] + sine * delta[1], -sine * delta[0] + cosine * delta[1]],
        dtype=np.float64,
    )


def _is_moving_ship(obstacle: Any) -> bool:
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None) if prediction is not None else None
    obstacle_type = getattr(getattr(obstacle, "obstacle_type", None), "name", "")
    return trajectory is not None and obstacle_type != "ANCHOREDVESSEL"


def iter_valid_windows(
    scenario: Any,
    *,
    obs_frames: int,
    pred_frames: int,
) -> Iterator[tuple[Any, int, Sequence[Any]]]:
    """Yield windows accepted by ``AISScenarioDataset._build_index_map``."""
    scenario_dt = float(getattr(scenario, "dt"))
    if not math.isfinite(scenario_dt) or scenario_dt <= 0.0:
        return
    window_size = int(obs_frames) + int(pred_frames)
    for ship in getattr(scenario, "dynamic_obstacles", ()):
        if not _is_moving_ship(ship):
            continue
        states = _ordered_states(ship)
        for start_frame in range(max(0, len(states) - window_size + 1)):
            window = states[start_frame:start_frame + window_size]
            try:
                for left, right in zip(window[:-1], window[1:]):
                    _elapsed_seconds(left, right, scenario_dt)
            except ValueError:
                continue
            current = window[obs_frames - 1]
            first = window[0]
            displacement = float(
                np.linalg.norm(
                    np.asarray(first.position, dtype=np.float64)[:2]
                    - np.asarray(current.position, dtype=np.float64)[:2]
                )
            )
            if displacement <= 8000.0:
                yield ship, start_frame, window


def _raster_cell(position: Sequence[float], origin_xy: Sequence[float], cell_m: float) -> tuple[int, int]:
    point = np.asarray(position, dtype=np.float64)
    origin = np.asarray(origin_xy, dtype=np.float64)
    col = int(round((float(point[0]) - float(origin[0])) / float(cell_m)))
    row = int(round((float(point[1]) - float(origin[1])) / float(cell_m)))
    return row, col


def _goal_snap_diagnostics(
    land_mask: np.ndarray,
    goal_xy: Sequence[float],
    origin_xy: Sequence[float],
    cell_m: float,
) -> dict[str, Any]:
    goal_row, goal_col = _raster_cell(goal_xy, origin_xy, cell_m)
    height, width = np.asarray(land_mask).shape
    clipped_row = int(np.clip(goal_row, 0, height - 1))
    clipped_col = int(np.clip(goal_col, 0, width - 1))
    nominal_xy = np.asarray(
        [
            float(origin_xy[0]) + clipped_col * float(cell_m),
            float(origin_xy[1]) + clipped_row * float(cell_m),
        ],
        dtype=np.float64,
    )
    goal = np.asarray(goal_xy, dtype=np.float64)
    quantization_distance = float(np.linalg.norm(nominal_xy - goal))
    source = _nearest_free_cell(~np.asarray(land_mask, dtype=bool), goal_row, goal_col)
    if source is None:
        return {
            "goal_raster_land": True,
            "goal_source_offset_m": float("nan"),
            "goal_quantization_distance_m": quantization_distance,
            "goal_relocation_distance_m": float("nan"),
            "goal_snapped": False,
        }
    source_xy = np.asarray(
        [
            float(origin_xy[0]) + source[1] * float(cell_m),
            float(origin_xy[1]) + source[0] * float(cell_m),
        ],
        dtype=np.float64,
    )
    source_offset = float(np.linalg.norm(source_xy - goal))
    relocation_distance = float(np.linalg.norm(source_xy - nominal_xy))
    return {
        "goal_raster_land": bool(land_mask[clipped_row, clipped_col]),
        "goal_source_offset_m": source_offset,
        "goal_quantization_distance_m": quantization_distance,
        "goal_relocation_distance_m": relocation_distance,
        # This is a real nearest-free-cell relocation. Merely rounding a
        # continuous water goal to its own grid cell is not a snap failure.
        "goal_snapped": bool(source != (clipped_row, clipped_col)),
    }


def classify_anchor(
    *,
    geodesic: np.ndarray,
    land_sdf: np.ndarray,
    land_mask: np.ndarray,
    origin_xy: Sequence[float],
    cell_m: float,
    goal_xy: Sequence[float],
    goal_valid: bool,
    start_clear_exact: bool,
    dt: float,
    initial_heading: float = 0.0,
    horizon: int = 15,
    v_min: float = 1.0,
    v_max: float = 10.0,
    jitter_m: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, Any]:
    """Classify the first stage at which the production anchor pipeline fails."""
    start_row, start_col = _raster_cell((0.0, 0.0), origin_xy, cell_m)
    start_in_bounds = bool(
        0 <= start_row < land_mask.shape[0] and 0 <= start_col < land_mask.shape[1]
    )
    start_sdf_m = float(sample_grid(land_sdf, origin_xy, cell_m, [[0.0, 0.0]])[0])
    start_cell_land = not start_in_bounds or bool(land_mask[start_row, start_col])
    start_raster_unsafe = bool(
        start_cell_land or not math.isfinite(start_sdf_m) or start_sdf_m <= 0.0
    )
    start_geodesic_cell_m = (
        float(geodesic[start_row, start_col]) if start_in_bounds else float("nan")
    )
    result: dict[str, Any] = {
        "anchor_exists": False,
        "failure_stage": None,
        "goal_valid": bool(goal_valid),
        "start_clear_exact": bool(start_clear_exact),
        "start_in_buffered_land_exact": not bool(start_clear_exact),
        "start_raster_unsafe": start_raster_unsafe,
        "start_cell_land": start_cell_land,
        "start_sdf_m": start_sdf_m,
        "start_geodesic_cell_m": start_geodesic_cell_m,
        "start_component_reachable": math.isfinite(start_geodesic_cell_m),
        "raw_path_clear": False,
        "chosen_path_clear": False,
        "path_length_m": float("nan"),
    }
    result.update(_goal_snap_diagnostics(land_mask, goal_xy, origin_xy, cell_m))

    if not goal_valid:
        result["failure_stage"] = "goal_invalid"
        return result

    raw = geodesic_descent_path(geodesic, origin_xy, cell_m, (0.0, 0.0), goal_xy)
    if raw is None:
        if not start_clear_exact:
            result["failure_stage"] = "start_in_buffered_land_exact"
        elif start_raster_unsafe:
            result["failure_stage"] = "start_raster_land"
        elif not result["start_component_reachable"]:
            result["failure_stage"] = "start_disconnected"
        else:
            result["failure_stage"] = "descent_failed"
        return result
    result["raw_path_clear"] = path_is_clear(raw, land_sdf, origin_xy, cell_m)
    if not result["raw_path_clear"]:
        if not start_clear_exact:
            result["failure_stage"] = "start_in_buffered_land_exact"
        elif start_raster_unsafe:
            result["failure_stage"] = "start_raster_land"
        elif not result["start_component_reachable"]:
            result["failure_stage"] = "start_disconnected"
        elif result["goal_raster_land"]:
            result["failure_stage"] = "goal_snap_path_not_clear"
        else:
            result["failure_stage"] = "raw_path_not_clear"
        return result

    chosen = None
    for stride, iterations in ((3, 6), (3, 3), (3, 1), (1, 0)):
        candidate = _smooth(_subsample(raw, stride), iterations)
        if path_is_clear(candidate, land_sdf, origin_xy, cell_m):
            chosen = candidate
            break
    if chosen is None:
        result["failure_stage"] = "smoothed_path_not_clear"
        return result
    if jitter_m > 0.0 and rng is not None:
        jittered = _jitter(chosen, jitter_m, rng)
        if path_is_clear(jittered, land_sdf, origin_xy, cell_m):
            chosen = jittered
    result["chosen_path_clear"] = True
    result["path_length_m"] = float(np.linalg.norm(np.diff(chosen, axis=0), axis=1).sum())

    actions = resample_to_actions(
        chosen,
        dt,
        horizon,
        initial_heading,
        v_min=v_min,
        v_max=v_max,
    )
    if actions is None:
        result["failure_stage"] = "action_resample_failed"
        return result
    waypoints = np.vstack([[0.0, 0.0], np.cumsum(actions[:, :2], axis=0) * dt])
    if not path_is_clear(waypoints, land_sdf, origin_xy, cell_m):
        if not start_clear_exact:
            result["failure_stage"] = "start_in_buffered_land_exact"
        elif start_raster_unsafe:
            result["failure_stage"] = "start_raster_land"
        elif not result["start_component_reachable"]:
            result["failure_stage"] = "start_disconnected"
        elif result["goal_raster_land"]:
            result["failure_stage"] = "goal_snap_path_not_clear"
        else:
            result["failure_stage"] = "action_chord_not_clear"
        return result

    result["anchor_exists"] = True
    return result


def _exact_geometry_flags(local_land: Any, forbidden: Any, expert_path: Any, straight_path: Any) -> dict[str, Any]:
    """Raster-free checks against the EXACT geometry (no 50 m cells, no SDF quantisation).

    ``expert_path`` is the expert's own trajectory (start + the same waypoints the reward
    scores) and ``straight_path`` the direct line start -> goal, both in the local frame.
    ``forbidden`` is the hull-buffered land (radius 0.5*max(L,W)+margin), ``local_land`` the
    raw land.  A path that hits ``forbidden`` but not ``local_land`` only violates the safety
    buffer; one that hits ``local_land`` really touches the coast.  Values are ``None`` when
    the path or geometry is unavailable.
    """
    from shapely.geometry import LineString, Point

    def shape(points):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 1 or not np.isfinite(pts).all():
            return None
        if len(np.unique(np.round(pts, 6), axis=0)) < 2:      # stationary: a point, not a line
            return Point(float(pts[0, 0]), float(pts[0, 1]))
        return LineString(pts.tolist())

    def usable(geom):
        return geom is not None and not getattr(geom, "is_empty", True)

    def hits(geom, shp):
        if shp is None or not usable(geom):
            return None
        return bool(shp.intersects(geom))

    def distance(geom, shp):
        if shp is None or not usable(geom):
            return None
        return float(shp.distance(geom))

    expert, straight = shape(expert_path), shape(straight_path)
    return {
        "straight_hits_buffered_exact": hits(forbidden, straight),
        "straight_hits_land_exact": hits(local_land, straight),
        "expert_hits_buffered_exact": hits(forbidden, expert),
        "expert_hits_land_exact": hits(local_land, expert),
        "expert_min_land_distance_m": distance(local_land, expert),
        "straight_min_land_distance_m": distance(local_land, straight),
    }


def diagnose_window(
    scenario: Any,
    ship: Any,
    start_frame: int,
    window: Sequence[Any],
    *,
    obs_frames: int,
    pred_frames: int,
    spec: RasterFieldSpec,
    land_margin_m: float,
    anchor_speed_max: float,
    anchor_jitter_m: float,
    rng: np.random.Generator,
    debug: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Classify one window.  If ``debug`` is a dict it is filled with the geometry used
    (local land, buffered land, expert path, anchor path, raster mask) for rendering; it
    never changes the returned record."""
    anchor_state = window[obs_frames - 1]
    goal_state = window[obs_frames + pred_frames - 1]
    anchor_xy = np.asarray(anchor_state.position, dtype=np.float64)[:2]
    heading = float(getattr(anchor_state, "orientation", 0.0))
    goal_xy = _local_position(goal_state.position, anchor_xy, heading)
    shape = getattr(ship, "obstacle_shape", None)
    length = max(1.0, float(getattr(shape, "length", 150.0)))
    width = max(1.0, float(getattr(shape, "width", 22.0)))
    dt = float(getattr(scenario, "dt"))

    world_land = geometry_from_static_obstacles(getattr(scenario, "static_obstacles", ()))
    local_land = localize_geometry(world_land, anchor_xy, heading)
    forbidden = buffer_land_for_hull(local_land, length, width, land_margin_m)
    start_clear_exact = point_clear_of_forbidden_land(forbidden, (0.0, 0.0))

    raster = build_navigation_rasters(
        getattr(scenario, "static_obstacles", ()),
        anchor_xy=anchor_xy,
        anchor_heading=heading,
        goal_xy_local=goal_xy,
        ego_length_m=length,
        ego_width_m=width,
        cell_size_m=spec.cell_size_m,
        half_extent_m=spec.half_extent_m,
        land_margin_m=land_margin_m,
        compute_geodesic=True,
    )
    classification = classify_anchor(
        geodesic=raster["geodesic"],
        land_sdf=raster["land_sdf"],
        land_mask=raster["land_mask"],
        origin_xy=raster["origin_xy"],
        cell_m=float(raster["cell_size_m"]),
        goal_xy=goal_xy,
        goal_valid=bool(raster["goal_valid"]),
        start_clear_exact=start_clear_exact,
        dt=dt,
        initial_heading=0.0,
        horizon=pred_frames,
        v_max=anchor_speed_max,
        jitter_m=anchor_jitter_m,
        rng=rng,
    )
    # Hardened builder (what train_rl*.py now uses) next to the legacy classification
    # above, plus the straight-line-blocked flag: the scenes the user actually cares
    # about are the ones where the direct line to the goal touches buffered land.
    cell_m = float(raster["cell_size_m"])
    hardened_actions = None
    if bool(raster["goal_valid"]):
        hardened_actions, hardened_reason = build_anchor_actions(
            raster["geodesic"], raster["land_sdf"], raster["origin_xy"], cell_m, goal_xy,
            dt, 0.0, horizon=pred_frames, v_max=anchor_speed_max,
            jitter_m=anchor_jitter_m, rng=rng, return_reason=True,
        )
    else:
        hardened_reason = "goal_invalid"
    straight_min = segment_min_clearance(
        raster["land_sdf"], raster["origin_xy"], cell_m, goal_xy
    )
    classification["hardened_anchor_exists"] = hardened_reason == "ok"
    classification["hardened_reason"] = hardened_reason
    classification["straight_min_clearance_m"] = straight_min
    classification["straight_blocked"] = bool(
        math.isfinite(straight_min) and straight_min <= 0.0
    )
    classification["goal_clear_exact"] = point_clear_of_forbidden_land(forbidden, goal_xy)
    classification["goal_in_buffered_land_exact"] = not classification["goal_clear_exact"]
    expert_xy = np.asarray(
        [_local_position(window[i].position, anchor_xy, heading)
         for i in range(obs_frames, obs_frames + pred_frames)],
        dtype=np.float64,
    )
    classification.update(_exact_geometry_flags(
        local_land, forbidden,
        np.vstack([[0.0, 0.0], expert_xy]), np.vstack([[0.0, 0.0], np.asarray(goal_xy)[None, :]]),
    ))
    classification["hull_radius_m"] = float(conservative_hull_radius(length, width, land_margin_m))
    classification.update(
        {
            "ego_id": int(ship.obstacle_id),
            "start_frame": int(start_frame),
            "goal_distance_m": float(np.linalg.norm(goal_xy)),
            "goal_x_m": float(goal_xy[0]),
            "goal_y_m": float(goal_xy[1]),
            "ego_length_m": length,
            "ego_width_m": width,
            "dt_s": dt,
            "cell_size_m": float(raster["cell_size_m"]),
        }
    )
    if debug is not None:
        anchor_path = None
        if hardened_actions is not None:
            anchor_path = np.vstack(
                [[0.0, 0.0], np.cumsum(np.asarray(hardened_actions)[:, :2], axis=0) * dt]
            )
        debug.update(
            local_land=local_land,
            forbidden=forbidden,
            expert_path=np.vstack([[0.0, 0.0], expert_xy]),
            goal_xy=np.asarray(goal_xy, dtype=np.float64),
            anchor_path=anchor_path,
            hull_radius_m=classification["hull_radius_m"],
            raster_land_mask=np.asarray(raster["land_mask"], dtype=bool),
            raster_origin_xy=np.asarray(raster["origin_xy"], dtype=np.float64),
            raster_cell_m=float(raster["cell_size_m"]),
        )
    return classification


def select_scenario_files(
    scenario_dir: os.PathLike[str] | str,
    *,
    max_files: int,
    seed: int,
    selection: str,
) -> list[Path]:
    directory = Path(scenario_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"scenario directory does not exist: {directory}")
    files = sorted(directory.glob("*.xml"))
    if selection == "random":
        random.Random(seed).shuffle(files)
    if max_files > 0:
        files = files[:max_files]
    return files


def _hardened_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Legacy vs hardened anchor success, overall and inside straight-line-blocked scenes."""
    reasons = ("goal_invalid", *ANCHOR_REASONS)

    def block(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        counts = Counter(str(r.get("hardened_reason")) for r in subset)
        legacy = sum(bool(r["anchor_exists"]) for r in subset)
        hardened = sum(bool(r.get("hardened_anchor_exists")) for r in subset)
        return {
            "windows": n,
            "legacy_anchor_exists": legacy,
            "legacy_anchor_exists_fraction": legacy / max(n, 1),
            "hardened_anchor_exists": hardened,
            "hardened_anchor_exists_fraction": hardened / max(n, 1),
            "hardened_reasons": {k: int(counts.get(k, 0)) for k in reasons},
        }

    with_field = [r for r in records if "hardened_reason" in r]
    blocked = [r for r in with_field if r.get("straight_blocked")]
    # ``straight_blocked`` includes windows that merely START inside buffered land (the
    # first sample of the straight line is the start).  The routing question lives in the
    # windows whose start is clear but whose straight line is blocked.
    detour = [r for r in blocked if r.get("hardened_reason") != "start_not_clear"]
    return {
        "all": block(with_field),
        "straight_blocked": block(blocked),
        "detour": block(detour),
        "detour_fraction": len(detour) / max(len(with_field), 1),
        "straight_blocked_fraction": len(blocked) / max(len(with_field), 1),
        "goal_in_buffered_land_exact_fraction": (
            sum(bool(r["goal_in_buffered_land_exact"]) for r in with_field)
            / max(len(with_field), 1)
        ),
        "start_in_buffered_land_exact_fraction": (
            sum(bool(r["start_in_buffered_land_exact"]) for r in with_field)
            / max(len(with_field), 1)
        ),
    }


def summarize_records(records: Sequence[Mapping[str, Any]], parse_failures: int = 0) -> dict[str, Any]:
    stages = Counter(
        "success" if record["anchor_exists"] else str(record["failure_stage"])
        for record in records
    )
    goal_valid = sum(bool(record["goal_valid"]) for record in records)
    anchor_exists = sum(bool(record["anchor_exists"]) for record in records)
    source_offsets = np.asarray(
        [float(record["goal_source_offset_m"]) for record in records], dtype=np.float64
    )
    source_offsets = source_offsets[np.isfinite(source_offsets)]
    relocation_distances = np.asarray(
        [float(record["goal_relocation_distance_m"]) for record in records],
        dtype=np.float64,
    )
    relocation_distances = relocation_distances[
        np.isfinite(relocation_distances) & (relocation_distances > 0.0)
    ]
    goal_distances = np.asarray(
        [float(record["goal_distance_m"]) for record in records], dtype=np.float64
    )
    cause_counts = {
        "start_in_buffered_land_exact": sum(
            bool(record["start_in_buffered_land_exact"]) for record in records
        ),
        "start_raster_unsafe": sum(bool(record["start_raster_unsafe"]) for record in records),
        "start_component_unreachable": sum(
            not bool(record["start_component_reachable"]) for record in records
        ),
        "goal_raster_land": sum(bool(record["goal_raster_land"]) for record in records),
        "goal_in_buffered_land_exact": sum(
            bool(record["goal_in_buffered_land_exact"]) for record in records
        ),
        "goal_snapped": sum(bool(record["goal_snapped"]) for record in records),
        "goal_source_offset_over_2_cells": sum(
            math.isfinite(float(record["goal_source_offset_m"]))
            and float(record["goal_source_offset_m"]) > 2.0 * float(record["cell_size_m"])
            for record in records
        ),
    }
    failure_records = [record for record in records if not bool(record["anchor_exists"])]
    cause_keys = (
        "start_in_buffered_land_exact",
        "start_raster_unsafe",
        "start_component_unreachable",
        "goal_raster_land",
        "goal_in_buffered_land_exact",
        "goal_snapped",
    )
    failure_cause_counts = {
        key: sum(
            (
                not bool(record["start_component_reachable"])
                if key == "start_component_unreachable"
                else bool(record[key])
            )
            for record in failure_records
        )
        for key in cause_keys
    }
    summary = {
        "windows": len(records),
        "parse_failures": int(parse_failures),
        "goal_valid": goal_valid,
        "goal_valid_fraction": goal_valid / max(len(records), 1),
        "anchor_exists": anchor_exists,
        "anchor_exists_fraction": anchor_exists / max(len(records), 1),
        "anchor_failed_but_goal_valid": sum(
            bool(record["goal_valid"]) and not bool(record["anchor_exists"])
            for record in records
        ),
        "hardened": _hardened_summary(records),
        "independent_cause_counts": cause_counts,
        "anchor_failure_cause_counts": failure_cause_counts,
        "failure_stages": {stage: int(stages.get(stage, 0)) for stage in ("success", *_FAILURE_STAGES)},
        "goal_distance_m": {
            "median": float(np.median(goal_distances)) if len(goal_distances) else None,
            "p90": float(np.percentile(goal_distances, 90)) if len(goal_distances) else None,
            "max": float(np.max(goal_distances)) if len(goal_distances) else None,
        },
        "goal_source_offset_m": {
            "median": float(np.median(source_offsets)) if len(source_offsets) else None,
            "p90": float(np.percentile(source_offsets, 90)) if len(source_offsets) else None,
            "max": float(np.max(source_offsets)) if len(source_offsets) else None,
        },
        "goal_relocation_distance_m": {
            "median": (
                float(np.median(relocation_distances)) if len(relocation_distances) else None
            ),
            "p90": (
                float(np.percentile(relocation_distances, 90))
                if len(relocation_distances)
                else None
            ),
            "max": (
                float(np.max(relocation_distances)) if len(relocation_distances) else None
            ),
        },
    }
    return summary


def run_diagnostic(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files = select_scenario_files(
        args.scenario_dir,
        max_files=args.max_files,
        seed=args.seed,
        selection=args.file_selection,
    )
    spec = RasterFieldSpec(args.cell_size_m, args.half_extent_m)
    rng = np.random.default_rng(args.seed + 12345)
    records: list[dict[str, Any]] = []
    parse_failures = 0
    files_processed = 0
    for file_path in files:
        if args.max_windows > 0 and len(records) >= args.max_windows:
            break
        try:
            scenario, _ = CommonOceanFileReader(str(file_path)).open()
        except Exception as exc:
            parse_failures += 1
            print(f"[WARN] skipped {file_path.name}: {exc}", flush=True)
            continue
        files_processed += 1
        windows = list(
            iter_valid_windows(
                scenario,
                obs_frames=args.obs_frames,
                pred_frames=args.pred_frames,
            )
        )
        if args.window_selection == "random":
            stable_file_seed = zlib.crc32(file_path.name.encode("utf-8"))
            random.Random(args.seed ^ stable_file_seed).shuffle(windows)
        if args.max_windows_per_file > 0:
            windows = windows[:args.max_windows_per_file]
        for ship, start_frame, window in windows:
            if args.max_windows > 0 and len(records) >= args.max_windows:
                break
            record = diagnose_window(
                scenario,
                ship,
                start_frame,
                window,
                obs_frames=args.obs_frames,
                pred_frames=args.pred_frames,
                spec=spec,
                land_margin_m=args.land_margin_m,
                anchor_speed_max=args.anchor_speed_max,
                anchor_jitter_m=args.anchor_jitter_m,
                rng=rng,
            )
            record["file"] = file_path.name
            records.append(record)
            stage = "success" if record["anchor_exists"] else record["failure_stage"]
            print(
                f"[{len(records):04d}] {file_path.name} ego={record['ego_id']} "
                f"start={record['start_frame']} goal={record['goal_distance_m']:.1f}m "
                f"stage={stage}",
                flush=True,
            )
    summary = summarize_records(records, parse_failures=parse_failures)
    summary["files_selected"] = len(files)
    summary["files_processed"] = files_processed
    summary["config"] = {
        "seed": args.seed,
        "file_selection": args.file_selection,
        "window_selection": args.window_selection,
        "max_windows_per_file": args.max_windows_per_file,
        "obs_frames": args.obs_frames,
        "pred_frames": args.pred_frames,
        "cell_size_m": args.cell_size_m,
        "half_extent_m": args.half_extent_m,
        "land_margin_m": args.land_margin_m,
        "anchor_speed_max": args.anchor_speed_max,
        "anchor_jitter_m": args.anchor_jitter_m,
    }
    return summary, records


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-dir", required=True)
    parser.add_argument("--max-files", type=int, default=100)
    parser.add_argument("--max-windows", type=int, default=300)
    parser.add_argument(
        "--max-windows-per-file",
        type=int,
        default=1,
        help="Bound per-file clustering; 0 keeps every valid window",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--file-selection", choices=("first", "random"), default="random")
    parser.add_argument("--window-selection", choices=("first", "random"), default="random")
    parser.add_argument("--obs-frames", type=int, default=15)
    parser.add_argument("--pred-frames", type=int, default=15)
    parser.add_argument("--cell-size-m", type=float, default=DEFAULT_CELL_SIZE_M)
    parser.add_argument("--half-extent-m", type=float, default=DEFAULT_HALF_EXTENT_M)
    parser.add_argument("--land-margin-m", type=float, default=25.0)
    parser.add_argument("--anchor-speed-max", type=float, default=10.0)
    parser.add_argument("--anchor-jitter-m", type=float, default=0.0)
    parser.add_argument("--json-output", type=str, default=None)
    parser.add_argument("--records-output", type=str, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.max_files < 0 or args.max_windows < 0 or args.max_windows_per_file < 0:
        raise ValueError(
            "--max-files, --max-windows, and --max-windows-per-file cannot be negative"
        )
    if args.obs_frames <= 0 or args.pred_frames <= 0:
        raise ValueError("--obs-frames and --pred-frames must be positive")
    summary, records = run_diagnostic(args)
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    print("\nANCHOR DIAGNOSTIC SUMMARY")
    print(text)
    if args.json_output:
        output = Path(args.json_output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    if args.records_output:
        output = Path(args.records_output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True, allow_nan=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
