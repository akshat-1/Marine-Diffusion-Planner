#!/usr/bin/env python3
"""Single-goal closed-loop inference for the avoid_fixed force-free 7D checkpoint.

Scene tensors use the 7D feature layout:
    [x, y, vx, vy, theta, yaw_rate, beta]

Action channels (model output, normalized):
    [vx, vy, relative_heading, yaw_rate]   (indices 2:6 of state)

Example:
    python inference.py --xml ../downloaded_scenarios/scenario_015161.xml

    # Explicit goal:
    python inference.py --xml scenario.xml --goal-x 10000 --goal-y 5000

    # With EMA weights:
    python inference.py --xml scenario.xml --use-ema
"""

import argparse
import glob
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)

# This script must use avoid_fixed/model and avoid_fixed/utils.  When Python
# launches a file directly, SCRIPT_DIR is already in sys.path, so inserting the
# parent afterward would otherwise make the root 10D model win.  Reorder both
# entries explicitly and keep the cheap package first.
sys.path[:] = [path for path in sys.path if path not in (SCRIPT_DIR, PARENT_DIR)]
sys.path.insert(0, PARENT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler, state_dict_has_land
from .model import state_dict_has_ego_size, ego_size_features
from .utils import ZScoreNormalizer, normalize_xy, clamp_normalized_goal
from .checkpoint_contract import validate_checkpoint, SCENARIO_SWAY_SIGN, SCENARIO_YAW_RATE_SIGN
from .preparedataset import MAP_POINTS, build_map_polylines, scenario_body_motion
from . import geom_guard

INFERENCE_LIVE_LOG_PATH = os.path.join(SCRIPT_DIR, "inference.log")


def log(message):
    """Print a flushed, timestamped diagnostic line."""
    line = f"[{time.strftime('%H:%M:%S')}][avoid_fixed] {message}"
    print(line, flush=True)
    try:
        with open(INFERENCE_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Shared helpers imported from parent project
# ---------------------------------------------------------------------------

def _state_values(state):
    """Return body velocity, heading, yaw rate and position from a CommonRoad state."""
    position = np.asarray(state.position, dtype=np.float64)
    u, v, r = scenario_body_motion(state)          # same sign convention as training (contract 6)
    return u, v, float(getattr(state, "orientation", 0.0)), r, position


def _is_anchored_vessel(obstacle):
    obstacle_type = getattr(obstacle, "obstacle_type", None)
    type_name = getattr(obstacle_type, "name", obstacle_type)
    return str(type_name).upper() == "ANCHOREDVESSEL"


def _latest_epoch_checkpoint(*directories):
    candidates = []
    for directory in directories:
        if not directory:
            continue
        for path in glob.glob(os.path.join(directory, "checkpoint_epoch_*.pt")):
            match = re.search(r"checkpoint_epoch_(\d+)\.pt$", os.path.basename(path))
            if match:
                candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[1]


def _make_state(position, orientation, velocity, velocity_y, yaw_rate, time_step, template=None):
    """``velocity_y`` / ``yaw_rate`` are written in the SCENARIO convention (nautical: sway +starboard,
    yaw rate +clockwise); invert ``scenario_body_motion`` if non-zero values are ever written."""
    values = dict(
        position=np.asarray(position, dtype=np.float64),
        orientation=float(orientation),
        velocity=float(velocity),
        velocity_y=float(velocity_y),
        yaw_rate=float(yaw_rate),
        time_step=int(time_step),
    )
    used_attributes = getattr(template, "used_attributes", None)
    if used_attributes:
        used_attributes = set(used_attributes)
        values = {name: value for name, value in values.items() if name in used_attributes}
    try:
        from commonroad.scenario.state import CustomState as State
        return State(**values)
    except TypeError:
        values.pop("velocity_y", None)
        values.pop("yaw_rate", None)
        from commonroad.scenario.state import CustomState as State
        return State(**values)


STATE_UPDATES = ("rollout", "legacy")


def _closed_loop_step(prev_pos, frame_theta, anchor_theta, action, dt, mode="rollout"):
    """One executed plan step -> (position, heading, velocity, velocity_y, yaw_rate) for ``_make_state``.

    ``action`` = the plan's physical [vx, vy, relative heading, yaw rate] in the plan frame ``frame_theta`` (the steered
    anchor frame the scene tensors were built in).
    mode "rollout" (2026-12-23 fix): the update of synth_rollout.py, which produced the training rollouts: heading =
        wrap(frame + relative heading), so the turn accumulates over the plan; body surge / sway from the executed
        position step; yaw rate in the scenario sign, so ``scenario_body_motion`` reads back the model's value.
    mode "legacy": the update before the fix -- heading = anchor + ONE step of yaw (never accumulating), speed only,
        sway and yaw rate written as 0 -- kept only to reproduce the 2026-12-19 closed-loop numbers (review §5.9)."""
    vx, vy, rel_heading, yaw_rate = (float(v) for v in action[:4])
    dx, dy = transform_to_world(vx * dt, vy * dt, frame_theta)
    prev_pos = np.asarray(prev_pos, dtype=np.float64)
    position = prev_pos + [dx, dy]
    if mode == "legacy":
        return position, float(anchor_theta + yaw_rate * dt), float(np.hypot(vx, vy)), 0.0, 0.0
    if mode != "rollout":
        raise ValueError(f"unknown state_update {mode!r} (one of {STATE_UPDATES})")
    heading = float((frame_theta + rel_heading + np.pi) % (2.0 * np.pi) - np.pi)
    v_world = (position - prev_pos) / dt
    c, s = np.cos(heading), np.sin(heading)
    surge = float(c * v_world[0] + s * v_world[1])
    sway = float(-s * v_world[0] + c * v_world[1])                  # +port (CCW convention)
    return position, heading, surge, SCENARIO_SWAY_SIGN * sway, SCENARIO_YAW_RATE_SIGN * yaw_rate


def _state_at_time(states, time_step, after_horizon="hold_last"):
    if not states:
        return None, True
    ordered = sorted(states, key=lambda s: int(getattr(s, "time_step", 0)))
    exact = {int(getattr(s, "time_step", i)): s for i, s in enumerate(ordered)}
    t = int(time_step)
    if t in exact:
        return exact[t], False
    earlier = [s for s in ordered if int(getattr(s, "time_step", 0)) <= t]
    if earlier:
        last = earlier[-1]
        if t <= int(getattr(ordered[-1], "time_step", t)) or after_horizon == "hold_last":
            return last, t > int(getattr(ordered[-1], "time_step", t))
    return None, True


def _extract_shape_vertices(shape):
    if shape is None:
        return np.empty((0, 2), dtype=np.float64)
    vertices = getattr(shape, "vertices", None)
    if callable(vertices):
        vertices = vertices()
    if vertices is None and hasattr(shape, "get_vertices"):
        vertices = shape.get_vertices()
    if vertices is None:
        shp = getattr(shape, "shapely_object", None)
        if shp is not None and hasattr(shp, "exterior"):
            vertices = np.asarray(shp.exterior.coords)
    if vertices is None:
        return np.empty((0, 2), dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    return vertices[:, :2] if vertices.ndim == 2 and vertices.shape[1] >= 2 else np.empty((0, 2), dtype=np.float64)


def _resample_polyline(vertices, n_points=20):
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) == 0:
        return np.zeros((n_points, 2), dtype=np.float32), np.ones((n_points,), dtype=bool)
    if len(vertices) > 1 and np.linalg.norm(vertices[0] - vertices[-1]) > 1e-6:
        vertices = np.vstack([vertices, vertices[0]])
    if len(vertices) <= n_points:
        out = np.zeros((n_points, 2), dtype=np.float32)
        valid = np.ones((n_points,), dtype=bool)
        out[:len(vertices)] = vertices[:n_points]
        valid[:min(len(vertices), n_points)] = False
        return out, valid
    seg = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    distances = np.linspace(0.0, cum[-1], n_points, endpoint=False)
    result = np.zeros((n_points, 2), dtype=np.float32)
    for i, distance in enumerate(distances):
        idx = min(max(int(np.searchsorted(cum, distance, side="right") - 1), 0), len(seg) - 1)
        frac = (distance - cum[idx]) / max(seg[idx], 1e-9)
        result[i] = vertices[idx] + frac * (vertices[idx + 1] - vertices[idx])
    return result, np.zeros((n_points,), dtype=bool)


def _point_clear_of_land(pos, static_obstacles, clearance=70.0):
    from shapely.geometry import Point
    pt = Point(float(pos[0]), float(pos[1]))
    for st_obs in static_obstacles:
        shape = getattr(st_obs, "obstacle_shape", None)
        if shape is None:
            continue
        shp_obj = getattr(shape, "shapely_object", None)
        if shp_obj is not None:
            try:
                dist = shp_obj.distance(pt)
            except Exception as exc:                 # bad polygon: raw outline, never "clear" by default
                geom_guard.note("inference_direct._point_clear_of_land", exc)
                try:
                    dist = geom_guard.outline_distance(shp_obj, float(pos[0]), float(pos[1]))
                except Exception as exc2:
                    geom_guard.note("inference_direct._point_clear_of_land.unreadable", exc2)
                    return False
            if dist < clearance:
                return False
        elif hasattr(shape, "center"):
            c = shape.center
            if np.hypot(pos[0] - c[0], pos[1] - c[1]) < clearance:
                return False
    return True


def transform_to_egocentric(x, y, vx, vy, theta, ego_x, ego_y, ego_theta):
    dx = x - ego_x
    dy = y - ego_y
    cos_t = np.cos(-ego_theta)
    sin_t = np.sin(-ego_theta)
    rel_x = cos_t * dx - sin_t * dy
    rel_y = sin_t * dx + cos_t * dy
    rel_vx = cos_t * vx - sin_t * vy
    rel_vy = sin_t * vx + cos_t * vy
    rel_theta = (theta - ego_theta + np.pi) % (2 * np.pi) - np.pi
    return rel_x, rel_y, rel_vx, rel_vy, rel_theta


def transform_to_world(rel_dx, rel_dy, ego_theta):
    cos_t = np.cos(ego_theta)
    sin_t = np.sin(ego_theta)
    return cos_t * rel_dx - sin_t * rel_dy, sin_t * rel_dx + cos_t * rel_dy


# ---------------------------------------------------------------------------
# 7D force-free scene tensor construction
# ---------------------------------------------------------------------------

def _build_scene_tensors(
    scenario, ego_id, history_states, anchor_x, anchor_y, anchor_theta,
    state_normalizer, map_normalizer, device,
    max_agents=10, max_polylines=20, obs_frames=15, map_points=20,
    map_mode="ring", map_crop_radius_m=2000.0, map_tile_m=300.0,
):
    """Build the 7D force-free inference context tensors.

    Features: [x, y, vx, vy, theta, yaw_rate, beta]
    where beta = drift angle atan2(vy, vx) - theta, wrapped to [-pi, pi].
    """
    agents = np.zeros((max_agents, obs_frames, 7), dtype=np.float32)
    agent_mask = np.ones((max_agents,), dtype=bool)
    current_t = int(getattr(history_states[-1], "time_step", len(history_states) - 1))

    for obs in scenario.dynamic_obstacles:
        if obs.obstacle_id == ego_id or not getattr(obs, "prediction", None):
            continue
        trajectory = getattr(obs.prediction, "trajectory", None)
        if trajectory is None:
            continue
        states = [obs.initial_state] + list(trajectory.state_list)
        agent_idx = int((~agent_mask).sum())
        if agent_idx >= max_agents:
            break
        agent_mask[agent_idx] = False
        for i, t in enumerate(range(max(0, current_t - obs_frames + 1), current_t + 1)):
            st, _ = _state_at_time(states, t, after_horizon="hold_last")
            if st is None:
                continue
            u, v, theta, yaw_rate, pos = _state_values(st)
            vx = u * np.cos(theta) - v * np.sin(theta)
            vy = u * np.sin(theta) + v * np.cos(theta)
            rx, ry, rvx, rvy, rtheta = transform_to_egocentric(
                pos[0], pos[1], vx, vy, theta, anchor_x, anchor_y, anchor_theta
            )
            beta = (np.arctan2(vy, vx) - theta + np.pi) % (2.0 * np.pi) - np.pi
            agents[agent_idx, i] = [rx, ry, rvx, rvy, rtheta, yaw_rate, beta]

    # Same construction as training (preparedataset.build_map_polylines): the NEAREST polygons,
    # MultiPolygons split, in the checkpoint's map mode.  (The old loop took the first 20
    # obstacles in file order, which did not match training.)
    if map_points != MAP_POINTS:
        raise ValueError(f"map_points must be {MAP_POINTS} (training contract)")
    maps, map_mask, point_mask = build_map_polylines(
        getattr(scenario, "static_obstacles", []), float(anchor_x), float(anchor_y), float(anchor_theta),
        max_polylines=max_polylines, mode=map_mode,
        crop_radius_m=map_crop_radius_m, tile_m=map_tile_m,
    )

    ego_features = []
    recent = list(history_states[-obs_frames:])
    if len(recent) < obs_frames:
        recent = [history_states[0]] * (obs_frames - len(recent)) + recent
    for idx, st in enumerate(recent):
        u, v, theta, yaw_rate, pos = _state_values(st)
        vx = u * np.cos(theta) - v * np.sin(theta)
        vy = u * np.sin(theta) + v * np.cos(theta)
        rx, ry, rvx, rvy, rtheta = transform_to_egocentric(
            pos[0], pos[1], vx, vy, theta, anchor_x, anchor_y, anchor_theta
        )
        beta = (np.arctan2(vy, vx) - theta + np.pi) % (2.0 * np.pi) - np.pi
        ego_features.append([rx, ry, rvx, rvy, rtheta, yaw_rate, beta])

    ego_tensor = torch.tensor(ego_features, dtype=torch.float32, device=device).unsqueeze(0)
    agent_tensor = torch.tensor(agents.tolist(), dtype=torch.float32, device=device).unsqueeze(0)
    map_tensor = torch.tensor(maps.tolist(), dtype=torch.float32, device=device).unsqueeze(0)
    agent_mask_t = torch.tensor(agent_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    map_mask_t = torch.tensor(map_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    point_mask_t = torch.tensor(point_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)

    return (
        state_normalizer.normalize(ego_tensor),
        state_normalizer.normalize(agent_tensor),
        map_normalizer.normalize(map_tensor),
        agent_mask_t,
        map_mask_t,
        point_mask_t,
        map_tensor,
    )


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _build_diffusion(device):
    alphas_cumprod = torch.cos(
        ((torch.linspace(0, 1000, 1001) / 1000) + 0.008)
        / 1.008 * 3.141592653589793 * 0.5
    ) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999)
    schedule = NoiseScheduleVP(schedule="discrete", betas=betas)
    sampler = TimeSampler(sample_method="uniform", eps=1e-3)
    return DiffusionSDE(
        sde=schedule, time_sampler=sampler, sample_order=2,
        sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False,
    )


def _load_model(checkpoint_path, device, use_ema=False):
    if checkpoint_path is None:
        checkpoint_path = _latest_epoch_checkpoint(os.path.join(SCRIPT_DIR, "weights"))
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            "No checkpoint found. Supply --checkpoint or add "
            "checkpoint_epoch_*.pt to avoid_fixed/weights/"
        )

    config = DpVlaConfig(
        with_encoder=False, hidden_size=512, depth=6, num_heads=8,
        num_actions=15, dim_action=4, dim_y=12, dim_goal=2,
        model_type="x_start", kinematic_type="diff",
    )
    model = DpVlaModel(config).to(device)
    state_normalizer = ZScoreNormalizer(
        mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
        std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
    ).to(device)
    map_normalizer = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
    diffusion_sde = _build_diffusion(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    is_current = validate_checkpoint(checkpoint, allow_legacy=True)
    model_state = checkpoint["model"]
    if use_ema:
        ema_state = checkpoint.get("ema")
        if not isinstance(ema_state, dict) or not isinstance(ema_state.get("shadow"), dict):
            raise ValueError("--use-ema requested, but checkpoint has no EMA shadow state")
        model_state = ema_state["shadow"]
    if state_dict_has_land(model_state):
        model.add_land_map()                               # clearance-map checkpoint (2026-12-20)
    if state_dict_has_ego_size(model_state):
        model.add_ego_size()                               # own-ship size input (2026-12-23)
    model.load_state_dict(model_state, strict=True)
    model.eval()
    # Map encoding the checkpoint was trained with (legacy checkpoints: ring).
    config.map_mode = (checkpoint.get("map_mode")
                       or (checkpoint.get("rl_config") or {}).get("map_mode") or "ring")
    config.map_crop_radius_m = float(checkpoint.get("map_crop_radius_m", 2000.0))
    config.map_tile_m = float(checkpoint.get("map_tile_m", 300.0))
    log(f"Map mode from checkpoint: {config.map_mode}")
    log(f"Checkpoint loaded: {checkpoint_path} ({'EMA weights' if use_ema else 'model weights'}); "
        f"contract_v5={is_current}; actions={config.num_actions}, hidden={config.hidden_size}")
    return model, config, state_normalizer, map_normalizer, diffusion_sde, checkpoint_path


# ---------------------------------------------------------------------------
# Ego selection
# ---------------------------------------------------------------------------

def _select_ego(scenario, problem_set, ego_id=None):
    moving_ships = [
        o for o in scenario.dynamic_obstacles
        if getattr(o, "prediction", None) is not None
        and getattr(o.prediction, "trajectory", None) is not None
        and not _is_anchored_vessel(o)
    ]
    if not moving_ships:
        raise ValueError("Scenario has no moving vessel with a prediction trajectory")

    if ego_id is not None:
        requested = next((o for o in scenario.dynamic_obstacles if int(o.obstacle_id) == int(ego_id)), None)
        if requested is not None and _is_anchored_vessel(requested):
            raise ValueError(f"Ego vessel {int(ego_id)} is ANCHOREDVESSEL")
        selected = next((o for o in moving_ships if int(o.obstacle_id) == int(ego_id)), None)
        if selected is None:
            raise ValueError(f"Moving ego vessel {int(ego_id)} was not found")
        return selected

    if problem_set is not None:
        problems = list(problem_set.planning_problem_dict.values())
        if problems:
            pid = int(problems[0].planning_problem_id)
            selected = next((o for o in moving_ships if int(o.obstacle_id) == pid), None)
            if selected is not None:
                return selected

    positions = np.asarray([o.initial_state.position for o in moving_ships])
    center = np.median(positions, axis=0)
    return min(moving_ships, key=lambda o: float(np.linalg.norm(np.asarray(o.initial_state.position) - center)))


# ---------------------------------------------------------------------------
# Goal selection
# ---------------------------------------------------------------------------

def _select_automatic_goal(scenario, ego_ship, start_position, start_heading,
                           min_distance=6000.0, target_distance=8000.0, coastline_clearance=70.0):
    start_position = np.asarray(start_position, dtype=np.float64)
    candidates = []

    for obs in scenario.dynamic_obstacles:
        if obs.obstacle_id == ego_ship.obstacle_id or _is_anchored_vessel(obs):
            continue
        pred = getattr(obs, "prediction", None)
        traj = getattr(pred, "trajectory", None) if pred is not None else None
        if traj is None:
            continue
        for state in [obs.initial_state] + list(traj.state_list):
            pos = np.asarray(state.position, dtype=np.float64)
            dist = float(np.linalg.norm(pos - start_position))
            if dist > min_distance:
                candidates.append((pos, dist, "moving-vessel-position"))

    for angle_offset in [0.0, np.pi/6, -np.pi/6, np.pi/4, -np.pi/4, np.pi/3, -np.pi/3]:
        heading = float(start_heading) + angle_offset
        direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
        for distance in [10000.0, 8000.0, 6500.0, 6001.0]:
            candidates.append((start_position + direction * distance, distance, "heading-projection"))

    candidates.sort(key=lambda item: abs(item[1] - target_distance))
    for position, distance, source in candidates:
        if distance <= min_distance:
            continue
        if _point_clear_of_land(position, getattr(scenario, "static_obstacles", []), clearance=coastline_clearance):
            return position, distance, source
    raise ValueError(
        f"Could not find an open-water automatic goal beyond {min_distance:.0f} m "
        f"with {coastline_clearance:.0f} m coastline clearance"
    )


# ---------------------------------------------------------------------------
# Collision checking
# ---------------------------------------------------------------------------

def get_ship_polygon(x, y, theta, length=120.0, width=22.0):
    from shapely.geometry import Polygon
    half_l, half_w = max(length / 2.0, 10.0), max(width / 2.0, 4.0)
    local_corners = np.array([[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]])
    c, s = np.cos(theta), np.sin(theta)
    rot_mat = np.array([[c, -s], [s, c]])
    world_corners = (rot_mat @ local_corners.T).T + np.array([x, y])
    return Polygon(world_corners)


def check_collisions_at_step(ego_poly, static_obstacles, dynamic_obstacles_states, ego_id):
    n_static, n_dynamic = 0, 0
    for st_obs in static_obstacles:
        shape = getattr(st_obs, "obstacle_shape", None)
        if shape is None:
            continue
        shp_obj = getattr(shape, "shapely_object", None)
        if shp_obj is not None:
            try:
                hit = ego_poly.intersects(shp_obj)
            except Exception as exc:                 # bad polygon: raw outline; unreadable counts as a contact
                geom_guard.note("inference_direct.check_collisions_at_step.static", exc)
                hit = _outline_hit(shp_obj, ego_poly, "static")
            if hit:
                n_static += 1
        elif hasattr(shape, "center"):
            c = shape.center
            if np.hypot(ego_poly.centroid.x - c[0], ego_poly.centroid.y - c[1]) < 30.0:
                n_static += 1
    for obs_id, dyn_info in dynamic_obstacles_states.items():
        if obs_id == ego_id:
            continue
        d_pos, d_orient, d_length, d_width = dyn_info
        ship_poly = get_ship_polygon(d_pos[0], d_pos[1], d_orient, length=d_length, width=d_width)
        try:
            hit = ego_poly.intersects(ship_poly)
        except Exception as exc:
            geom_guard.note("inference_direct.check_collisions_at_step.dynamic", exc)
            hit = _outline_hit(ship_poly, ego_poly, "dynamic")
        if hit:
            n_dynamic += 1
    return n_static, n_dynamic


def _outline_hit(geom, ego_poly, kind):
    """Fallback contact test on raw outlines (geom_guard); a geometry that cannot be read at all counts as a hit."""
    try:
        return geom_guard.outline_intersects(geom, np.asarray(ego_poly.exterior.coords))
    except Exception as exc:
        geom_guard.note(f"inference_direct.check_collisions_at_step.{kind}.unreadable", exc)
        return True


# ---------------------------------------------------------------------------
# XML output
# ---------------------------------------------------------------------------

def _default_output_path(xml_path):
    stem = os.path.splitext(os.path.basename(xml_path))[0]
    return os.path.join(SCRIPT_DIR, f"predicted_avoid_cheap_{stem}.xml")


def _write_single_goal_metadata(output_path, goal_position):
    payload = {"version": 1, "mode": "avoid_cheap_single_goal_closed_loop",
               "goal": [float(goal_position[0]), float(goal_position[1])]}
    marker = "<!-- diffusion_avoid_cheap:"
    try:
        with open(output_path, "r", encoding="utf-8") as stream:
            contents = stream.read()
        if marker in contents or "</commonOcean>" not in contents:
            return
        comment = f"{marker}{json.dumps(payload, separators=(',', ':'))} -->"
        contents = contents.replace("</commonOcean>", f"{comment}\n</commonOcean>", 1)
        with open(output_path, "w", encoding="utf-8") as stream:
            stream.write(contents)
    except OSError:
        pass


def _replace_ego_and_write(scenario, ego_ship, history_states, predicted_states, goal_position, output_path):
    from commonocean.common.file_writer import CommonOceanFileWriter, OverwriteExistingFile
    from commonocean.scenario.trajectory import Trajectory
    from commonocean.prediction.prediction import TrajectoryPrediction
    from commonocean.scenario.obstacle import DynamicObstacle
    from commonocean.planning.planning_problem import GoalRegion, PlanningProblem, PlanningProblemSet
    from commonroad.geometry.shape import Rectangle
    from commonroad.common.util import Interval
    from commonroad.scenario.state import CustomState as State

    ego_shape = getattr(ego_ship, "obstacle_shape", None)
    if not hasattr(ego_shape, "length") or getattr(ego_shape, "length", 0.0) <= 1.0:
        ego_shape = Rectangle(length=120.0, width=22.0)
    all_states = list(history_states) + list(predicted_states)
    prediction_states = all_states[1:]
    prediction = None
    if prediction_states:
        prediction = TrajectoryPrediction(
            trajectory=Trajectory(
                initial_time_step=int(getattr(prediction_states[0], "time_step", 1)),
                state_list=prediction_states,
            ),
            shape=ego_shape,
        )
    replacement = DynamicObstacle(
        obstacle_id=ego_ship.obstacle_id, obstacle_type=ego_ship.obstacle_type,
        obstacle_shape=ego_shape, initial_state=all_states[0], prediction=prediction,
    )
    scenario.remove_obstacle(ego_ship)
    scenario.add_objects(replacement)

    initial = all_states[0]
    final_time = max(1, int(getattr(all_states[-1], "time_step", len(all_states) - 1)))
    planning_problem = PlanningProblem(
        planning_problem_id=ego_ship.obstacle_id, initial_state=initial,
        goal_region=GoalRegion([State(
            position=Rectangle(length=30.0, width=30.0, center=goal_position),
            time_step=Interval(1, final_time),
        )]),
    )
    problem_set = PlanningProblemSet()
    problem_set.add_planning_problem(planning_problem)
    CommonOceanFileWriter(scenario, problem_set, author="Marine Diffusion Planner",
                          source="DpVlaModel avoid_fixed inference").write_to_file(output_path, OverwriteExistingFile.ALWAYS)
    _write_single_goal_metadata(output_path, goal_position)


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def _make_land_guide(spec, scenario, anchor_x, anchor_y, frame_theta, goal_norm, state_normalizer, ego_ship,
                     scenario_dt, device, sdf_cell=25.0, sdf_half=3000.0, mode="eval", goal_is_final=True):
    """guidance.land_guide for one closed-loop replan, with the same inputs train_midtrain_v2 builds per batch:
    raw-land clearance raster in the plan's ego frame (anchor, frame_theta), L~ from the hull, v5 start tier, and
    the goal corridor (real_goal_buffer="corridor") for the model's clamped local goal.  Returns (guide_fn, info).

    mode="eval": exactly the eval rule (tier 0 / goal on land -> land term off).
    mode="closed_loop" (2026-12-19, experimental): the eval rule assumes one plan with a real goal; in a closed loop
    the local goal is a point <= 450 m straight towards the destination and often lies on land, and the ship can be
    closer than 1 L to land.  Here (i) the tier is floored at 1 (confined buffer max(L, 30 m)) so guidance pushes away
    from land instead of switching off; (ii) while the local goal is only an intermediate point (goal_is_final False)
    there is no goal corridor, and no goal pull when that point lies inside the buffer or on land; (iii) towards the
    real destination the eval corridor applies, with the land term kept on even if the destination is in the buffer."""
    from . import guidance
    from .buffer_rule import (effective_length, hull_radius, land_clearance_raster, sample_clearance,
                              tier_buffer, tier_from_start_clearance)
    sdf = torch.from_numpy(np.asarray(land_clearance_raster(
        getattr(scenario, "static_obstacles", []), (anchor_x, anchor_y), frame_theta,
        cell_size_m=sdf_cell, half_extent_m=sdf_half), dtype=np.float32))[None].to(device)
    K = int(goal_norm.shape[0])                       # plans sampled in this call (1 in the closed loop)
    sdf = sdf.expand(K, -1, -1)
    shape = getattr(ego_ship, "obstacle_shape", None)
    length = float(getattr(shape, "length", 120.0)) if shape is not None else 120.0
    L_eff = effective_length(torch.full((K,), length, dtype=torch.float32, device=device))
    # the plan is asked to reach the CLAMPED goal the encoder sees (<= 4.5 normalised units), in metres
    std = state_normalizer.std[0:2].to(device=device, dtype=torch.float32)
    mean = state_normalizer.mean[0:2].to(device=device, dtype=torch.float32)
    goal_phys = goal_norm.float() * std + mean
    d0 = sample_clearance(sdf, torch.zeros(K, 1, 2, device=device), sdf_half, sdf_cell)[:, 0]
    tier = tier_from_start_clearance(d0, L_eff)
    if mode == "closed_loop":
        tier = tier.clamp_min(1.0)
    elif mode != "eval":
        raise ValueError(f"unknown guidance mode {mode!r}")
    r_h = hull_radius(L_eff)
    B_t = tier_buffer(L_eff, tier).clamp_min(1.0)
    g_clr = sample_clearance(sdf, goal_phys[:, None], sdf_half, sdf_cell)[:, 0] - r_h
    goal_in_buf = (tier > 0) & (g_clr < B_t)
    inf = torch.full_like(g_clr, float("inf"))
    use_spec = spec
    if mode == "eval":
        bar_gclr = torch.where(goal_in_buf, g_clr, inf)
        tier_bar = torch.where(goal_in_buf & (g_clr < 0), torch.zeros_like(tier), tier)   # goal on land: rule off
    elif goal_is_final:
        bar_gclr = torch.where(goal_in_buf, g_clr, inf)                                  # corridor, land term on
        tier_bar = tier
    else:
        bar_gclr, tier_bar = inf, tier
        if bool(goal_in_buf.any()):                       # intermediate point on land / in the buffer: no pull
            import dataclasses
            use_spec = dataclasses.replace(spec, goal_w=0.0)
    dt = torch.full((K,), float(scenario_dt), dtype=torch.float32, device=device)
    clr = lambda pts: sample_clearance(sdf, pts, sdf_half, sdf_cell)
    fn = guidance.land_guide(use_spec, clr, L_eff, tier_bar, goal_phys, bar_gclr, dt, state_normalizer, 4)
    info = {"tier": float(tier_bar[0]), "B_m": float(tier_buffer(L_eff, tier_bar)[0]), "start_clear_m": float(d0[0] - r_h[0]),
            "goal_clear_m": float(g_clr[0]), "goal_local_m": [float(v) for v in goal_phys[0]],
            "goal_is_final": bool(goal_is_final), "goal_pull": float(use_spec.goal_w), "mode": mode}
    return fn, info


def _water_local_goal(scenario, anchor_x, anchor_y, frame_theta, goal_world, ego_ship, lookahead_m=450.0,
                      grids=((40.0, 6000.0), (80.0, 12000.0))):
    """Water-only local goal (diagnostic, 2026-12-19): the point ``lookahead_m`` along the shortest WATER path from
    the ship to the destination, in the plan's ego frame (anchor, frame_theta), instead of the straight-line point.

    Grid Dijkstra (maritime_raster.geodesic_cost_to_goal, 8-neighbour, no corner cutting) on a square mask of raw
    land grown by hull radius + confined buffer max(L, 30 m), retried with the hull radius only, first on a
    +-6 km / 40 m grid, then +-12 km / 80 m.  A destination outside the grid is replaced by the free cell nearest to
    where the straight line leaves it.  Returns (x, y, info) or None when no water route exists in any attempt
    (the caller keeps the straight-line goal)."""
    from .anchor_planner import geodesic_descent_path
    from .buffer_rule import effective_length, hull_radius, land_clearance_raster, tier_buffer
    from .maritime_raster import RasterFieldSpec, geodesic_cost_to_goal
    gx, gy, _, _, _ = transform_to_egocentric(float(goal_world[0]), float(goal_world[1]), 0.0, 0.0, 0.0,
                                              anchor_x, anchor_y, frame_theta)
    dist = float(np.hypot(gx, gy))
    shape = getattr(ego_ship, "obstacle_shape", None)
    L_eff = effective_length(torch.tensor([float(getattr(shape, "length", 120.0)) if shape is not None else 120.0]))
    r_h = float(hull_radius(L_eff)[0])
    b_conf = float(tier_buffer(L_eff, torch.ones(1))[0])
    for cell_m, half_m in grids:
        lim = half_m - 2.0 * cell_m
        target = np.array([gx, gy]) * min(1.0, lim / max(abs(gx), abs(gy), 1e-6))
        sdf = np.asarray(land_clearance_raster(getattr(scenario, "static_obstacles", []), (anchor_x, anchor_y),
                                               frame_theta, cell_size_m=cell_m, half_extent_m=half_m), dtype=np.float32)
        spec = RasterFieldSpec(cell_size_m=cell_m, half_extent_m=half_m)
        for margin in (r_h + b_conf, r_h):
            geo, ok = geodesic_cost_to_goal(sdf < margin, target, spec)
            if not ok:
                continue
            path = geodesic_descent_path(geo, (-half_m, -half_m), cell_m, (0.0, 0.0), goal_xy=target,
                                         allow_corner_cutting=False, max_length_m=lookahead_m)
            if path is None or len(path) < 2:
                continue
            p = np.asarray(path, dtype=np.float64)
            seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            if cum[-1] > lookahead_m:                 # interpolate the exact look-ahead point
                k = int(np.searchsorted(cum, lookahead_m))
                t = (lookahead_m - cum[k - 1]) / max(seg[k - 1], 1e-9)
                pt = p[k - 1] + t * (p[k] - p[k - 1])
            else:
                pt = p[-1]
            final = dist <= lookahead_m + cell_m and np.hypot(*(pt - [gx, gy])) <= 2.0 * cell_m
            if final:
                pt = np.array([gx, gy])
            c = int(round(half_m / cell_m))
            start_c = float(np.nanmin(geo[c - 3:c + 4, c - 3:c + 4])) if np.isfinite(geo[c - 3:c + 4, c - 3:c + 4]).any() else float("nan")
            return float(pt[0]), float(pt[1]), {
                "margin_m": round(margin, 1), "grid_half_m": half_m, "final": bool(final),
                "water_dist_m": round(start_c, 1) if np.isfinite(start_c) else None,
                "straight_dist_m": round(dist, 1),
                "turn_deg": round(float(np.degrees(np.arctan2(pt[1], pt[0]) - np.arctan2(gy, gx) + np.pi) % 360 - 180), 1)}
    return None


def run_single_goal(
    xml_path, goal_x=None, goal_y=None, checkpoint_path=None, output_path=None,
    ego_id=None, diffusion_steps=6, arrival_dist=200.0, max_distance_from_goal=20000.0,
    max_frames=20000, device=None, seed=42, use_ema=False, model_bundle=None, guide=None,
    guide_mode="eval", goal_source="straight", steps_per_plan=15, state_update="rollout",
):
    """Closed-loop single-goal diffusion inference for the avoid_fixed 7D checkpoint.

    steps_per_plan: plan steps executed before the next replan (1-15; 15 = whole plan, the old behaviour;
    synth_rollout.py executes 5).  state_update: "rollout" = the state written per step matches synth_rollout.py
    (accumulated heading, body velocity, yaw rate; 2026-12-23 fix), "legacy" = the pre-fix update (see
    _closed_loop_step).

    guide: optional sampling-time land-guidance spec (guidance.parse_spec, e.g. "0.3x8g0.5"; None/"0" = off).  At
    every replan it builds the eval's clearance raster (25 m cells, +-3 km, raw land) in the same steered ego frame
    as the scene tensors, the v5 start tier, and the goal corridor for the model's (clamped) local goal, exactly as
    train_midtrain_v2 / eval_buffer do."""
    if output_path is None:
        output_path = _default_output_path(xml_path)
    steps_per_plan = int(steps_per_plan)
    if not 1 <= steps_per_plan <= 15:
        raise ValueError(f"steps_per_plan must be 1..15, got {steps_per_plan}")
    if state_update not in STATE_UPDATES:
        raise ValueError(f"state_update must be one of {STATE_UPDATES}, got {state_update!r}")

    if (goal_x is None) != (goal_y is None):
        raise ValueError("goal_x and goal_y must be supplied together")
    if goal_x is not None and not np.isfinite([goal_x, goal_y]).all():
        raise ValueError("goal_x and goal_y must be finite")
    if not np.isfinite(arrival_dist) or float(arrival_dist) <= 0.0:
        raise ValueError("arrival_dist must be finite and positive")
    if not np.isfinite(max_distance_from_goal) or float(max_distance_from_goal) <= 0.0:
        raise ValueError("max_distance_from_goal must be finite and positive")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    log("Starting closed-loop avoid_fixed inference")
    log(f"Input scenario: {xml_path}")
    log(f"Device: {device}; seed: {seed}; diffusion steps: {int(diffusion_steps)}; "
        f"arrival={float(arrival_dist):.1f}m; max_dist={float(max_distance_from_goal):.1f}m; max_frames={max_frames}")

    from commonocean.common.file_reader import CommonOceanFileReader
    scenario, problem_set = CommonOceanFileReader(xml_path).open()
    log(f"Scenario loaded: dt={float(getattr(scenario, 'dt', 10.0)):.3f}s, "
        f"dynamic_obstacles={len(scenario.dynamic_obstacles)}, "
        f"static_obstacles={len(getattr(scenario, 'static_obstacles', []))}")

    ego_ship = _select_ego(scenario, problem_set, ego_id=ego_id)
    log(f"Selected ego vessel: ID={ego_ship.obstacle_id}, type={ego_ship.obstacle_type}")

    ego_states = [ego_ship.initial_state] + list(ego_ship.prediction.trajectory.state_list)
    history_states = list(ego_states[:15])
    if len(history_states) < 15:
        history_states = [ego_states[0]] * (15 - len(history_states)) + history_states
    anchor_state = history_states[-1]
    anchor_x, anchor_y = map(float, anchor_state.position)
    anchor_theta = float(getattr(anchor_state, "orientation", 0.0))
    log(f"History: {len(history_states)} states; anchor=({anchor_x:.3f}, {anchor_y:.3f}) m, heading={anchor_theta:.5f} rad")

    # Goal
    if goal_x is None:
        automatic_goal, automatic_distance, automatic_source = _select_automatic_goal(
            scenario, ego_ship, [anchor_x, anchor_y], anchor_theta,
        )
        goal_x, goal_y = map(float, automatic_goal)
        log(f"Automatic goal: ({goal_x:.3f}, {goal_y:.3f}) m; distance={automatic_distance:.3f}m; source={automatic_source}")
    else:
        goal_x, goal_y = float(goal_x), float(goal_y)
        log(f"Explicit goal: ({goal_x:.3f}, {goal_y:.3f}) m")

    # Model
    if model_bundle is None:
        model, config, state_normalizer, map_normalizer, diffusion_sde, loaded_ckpt = _load_model(checkpoint_path, device, use_ema=use_ema)
        checkpoint_path = loaded_ckpt
    else:
        model, config, state_normalizer, map_normalizer, diffusion_sde, loaded_ckpt = model_bundle
        if checkpoint_path is None:
            checkpoint_path = loaded_ckpt

    goal_position = np.asarray([float(goal_x), float(goal_y)], dtype=np.float64)
    raw_history_states = list(history_states)
    predicted_states = []
    scenario_dt = float(getattr(scenario, "dt", 10.0))
    guide_spec = None
    guide_log = []
    if guide not in (None, "", "0"):
        from . import guidance
        guide_spec = guidance.parse_spec(guide)
        if guide_spec.best_of > 1:
            raise ValueError("closed-loop guidance supports one plan per replan (no best-of-N 'n' suffix)")
        log(f"Land guidance: {guide_spec} (mode {guide_mode})")
    water_log = []
    reached_goal = False
    termination_reason = "goal_distance_limit"
    generation_count = 0
    static_collisions = 0
    dynamic_collisions = 0
    geometry_errors_at_start = geom_guard.total()      # shapely errors in land checks during this run

    # Pre-build surrounding vessel state lookup
    surrounding_state_lists = {}
    for obs in scenario.dynamic_obstacles:
        if obs.obstacle_id == ego_ship.obstacle_id:
            continue
        o_states = [obs.initial_state]
        if getattr(obs, "prediction", None) is not None and \
                getattr(obs.prediction, "trajectory", None) is not None:
            o_states += list(obs.prediction.trajectory.state_list)
        surrounding_state_lists[obs.obstacle_id] = o_states

    while max_frames is None or len(predicted_states) < max_frames:   # was generation_count < max_frames: after
        # the frame cap every further generation added no step but still ran the model (fixed 2026-12-19)
        previous = raw_history_states[-1]
        anchor_x, anchor_y = map(float, previous.position)
        anchor_theta = float(getattr(previous, "orientation", 0.0))
        remaining_distance = float(np.linalg.norm(goal_position - [anchor_x, anchor_y]))

        if remaining_distance > float(max_distance_from_goal):
            termination_reason = "goal_distance_limit"
            log(f"STOPPED: distance={remaining_distance:.1f}m > limit")
            break
        if remaining_distance <= float(arrival_dist):
            reached_goal = True
            termination_reason = "goal_reached"
            log(f"GOAL REACHED: distance={remaining_distance:.1f}m")
            break

        generation_count += 1
        direction = goal_position - np.asarray([anchor_x, anchor_y])
        goal_heading = float(np.arctan2(direction[1], direction[0]))
        heading_delta = (goal_heading - anchor_theta + np.pi) % (2.0 * np.pi) - np.pi
        steered_theta = anchor_theta + float(np.clip(heading_delta, -0.15, 0.15))

        # Build scene tensors
        ego_norm, agents_norm, map_norm, agent_mask, map_mask, map_point_mask, _ = \
            _build_scene_tensors(
                scenario, ego_ship.obstacle_id, raw_history_states,
                anchor_x, anchor_y, steered_theta, state_normalizer, map_normalizer, device,
                map_mode=config.map_mode, map_crop_radius_m=config.map_crop_radius_m,
                map_tile_m=config.map_tile_m,
            )
        proprio = torch.cat([
            ego_norm[:, -1, :],
            torch.zeros((1, max(0, config.dim_y - ego_norm.shape[-1])), device=device),
        ], dim=-1)[:, :config.dim_y]

        rel_goal_x, rel_goal_y, _, _, _ = transform_to_egocentric(
            float(goal_position[0]), float(goal_position[1]), 0.0, 0.0, 0.0,
            anchor_x, anchor_y, steered_theta,
        )
        goal_is_final = bool(np.hypot(rel_goal_x, rel_goal_y) <= 4.5 * float(state_normalizer.std[0]))
        if goal_source == "water":
            wg = _water_local_goal(scenario, anchor_x, anchor_y, steered_theta, goal_position, ego_ship,
                                   lookahead_m=4.5 * float(state_normalizer.std[0]))
            if wg is None:
                water_log.append({"gen": generation_count, "fallback": "straight"})
            else:
                rel_goal_x, rel_goal_y, winfo = wg
                goal_is_final = winfo["final"]
                water_log.append({"gen": generation_count, **winfo})
        elif goal_source != "straight":
            raise ValueError(f"unknown goal_source {goal_source!r}")
        goal_tensor = clamp_normalized_goal(
            normalize_xy(torch.tensor([[rel_goal_x, rel_goal_y]], dtype=torch.float32, device=device), state_normalizer),
            max_norm=4.5,
        )
        log(f"Gen {generation_count}: pos=({anchor_x:.1f}, {anchor_y:.1f}), "
            f"dist_to_goal={remaining_distance:.1f}m, "
            f"local_goal=({rel_goal_x:.1f}, {rel_goal_y:.1f})m")

        x0_guide = None
        if guide_spec is not None and guide_spec.on:
            x0_guide, guide_info = _make_land_guide(
                guide_spec, scenario, anchor_x, anchor_y, steered_theta, goal_tensor, state_normalizer,
                ego_ship, scenario_dt, device, mode=guide_mode,
                goal_is_final=goal_is_final)
            guide_log.append(guide_info)

        land_sdf = None
        if model.has_land_map:      # clearance-map encoder input: raw-land SDF, 25 m / +-3 km, same frame as the scene,
            from .buffer_rule import land_clearance_raster      # land within 2 km (= map crop = training --sdf-visible)
            land_sdf = torch.from_numpy(np.asarray(land_clearance_raster(
                getattr(scenario, "static_obstacles", []), (anchor_x, anchor_y), steered_theta,
                cell_size_m=25.0, half_extent_m=3000.0, visible_radius_m=float(config.map_crop_radius_m)),
                dtype=np.float32))[None].to(device)

        ego_size_in = None
        if model.has_ego_size:      # own-ship size input (2026-12-23): same hull length / beam the buffer rule uses
            _shp = getattr(ego_ship, "obstacle_shape", None)
            ego_size_in = ego_size_features(torch.tensor([float(getattr(_shp, "length", 120.0)) if _shp else 120.0]),
                                            torch.tensor([float(getattr(_shp, "width", 22.0)) if _shp else 22.0])).to(device)

        # Generate actions
        with torch.no_grad():
            encoded = model.fallback_encoder(
                ego_norm, agents_norm, map_norm, agent_mask, map_mask,
                goal=goal_tensor, map_point_mask=map_point_mask, land_sdf=land_sdf,
                ego_size=ego_size_in,
            )
            actions = model.generate(
                diffusion_sde=diffusion_sde, encoder_hidden_states=encoded.last_hidden_state,
                proprio=proprio, attention_mask=encoded.attention_mask,
                steps=max(1, int(diffusion_steps)), x0_guide=x0_guide,
            )

        action_mean = state_normalizer.mean[2:6].to(device=device, dtype=actions.dtype)
        action_std = state_normalizer.std[2:6].to(device=device, dtype=actions.dtype)
        action_eps = float(getattr(state_normalizer, "eps", 0.0))
        physical_actions = np.asarray(
            (actions * (action_std + action_eps) + action_mean).detach().cpu().tolist()[0],
            dtype=np.float32,
        )

        # Propagate actions
        shape = getattr(ego_ship, "obstacle_shape", None)
        ego_length = float(getattr(shape, "length", 120.0)) if shape else 120.0
        ego_width = float(getattr(shape, "width", 22.0)) if shape else 22.0

        for action_index in range(min(physical_actions.shape[0], 15, steps_per_plan)):
            if max_frames is not None and len(predicted_states) >= max_frames:
                break
            position, new_heading, vel_u, vel_y, yaw_store = _closed_loop_step(
                previous.position, steered_theta, anchor_theta, physical_actions[action_index], scenario_dt,
                state_update)
            next_state = _make_state(
                position, new_heading, vel_u, vel_y, yaw_store,
                int(getattr(previous, "time_step", 14)) + 1,
                template=previous,
            )
            predicted_states.append(next_state)
            raw_history_states.append(next_state)
            previous = next_state

            # Collision check
            step_dist = float(np.linalg.norm(goal_position - position))
            ego_poly = get_ship_polygon(float(position[0]), float(position[1]), float(new_heading),
                                        length=ego_length, width=ego_width)
            t_step = int(getattr(previous, "time_step", 1))
            dyn_states = {}
            for obs_id, states in surrounding_state_lists.items():
                dyn_state, _ = _state_at_time(states, t_step, after_horizon="hold_last")
                if dyn_state is None:
                    continue
                obs = next((o for o in scenario.dynamic_obstacles if o.obstacle_id == obs_id), None)
                if obs is None:
                    continue
                obs_len = float(getattr(getattr(obs, "obstacle_shape", None), "length", 120.0))
                obs_wid = float(getattr(getattr(obs, "obstacle_shape", None), "width", 22.0))
                dyn_states[obs_id] = (
                    np.asarray(dyn_state.position, dtype=float),
                    float(getattr(dyn_state, "orientation", 0.0)),
                    obs_len, obs_wid,
                )
            sc, dc = check_collisions_at_step(
                ego_poly, scenario.static_obstacles, dyn_states, ego_ship.obstacle_id,
            )
            static_collisions += sc
            dynamic_collisions += dc

            if step_dist > float(max_distance_from_goal):
                termination_reason = "goal_distance_limit"
                log(f"STOPPED at step {len(predicted_states)}: dist={step_dist:.1f}m exceeds limit")
                break
            if step_dist <= float(arrival_dist):
                reached_goal = True
                termination_reason = "goal_reached"
                log(f"GOAL REACHED at step {len(predicted_states)}: dist={step_dist:.1f}m")
                break

        if reached_goal:
            break

    if not reached_goal and max_frames is not None and len(predicted_states) >= max_frames:
        termination_reason = "max_frames"
    _replace_ego_and_write(scenario, ego_ship, history_states, predicted_states, goal_position, output_path)
    final_position = np.asarray(
        predicted_states[-1].position if predicted_states else anchor_state.position
    )
    goal_distance = float(np.linalg.norm(goal_position - final_position))
    log(f"Output written: {output_path}")
    log(f"Completed: ego={ego_ship.obstacle_id}, generations={generation_count}, "
        f"steps={len(predicted_states)}, termination={termination_reason}, "
        f"final_pos=({final_position[0]:.1f}, {final_position[1]:.1f}), "
        f"final_dist={goal_distance:.1f}m, "
        f"collisions(static={static_collisions}, dynamic={dynamic_collisions}), "
        f"geometry_errors={geom_guard.total() - geometry_errors_at_start}")
    return {
        "checkpoint": checkpoint_path,
        "ego_id": int(ego_ship.obstacle_id),
        "goal": [float(goal_x), float(goal_y)],
        "predicted_steps": len(predicted_states),
        "final_goal_dist": goal_distance,
        "generations": generation_count,
        "reached_goal": reached_goal,
        "termination_reason": termination_reason,
        "static_collisions": static_collisions,
        "dynamic_collisions": dynamic_collisions,
        "geometry_errors": geom_guard.total() - geometry_errors_at_start,
        "output": output_path,
        "guide": str(guide_spec) if guide_spec is not None else "0",
        "guide_mode": guide_mode,
        "guide_log": guide_log,
        "goal_source": goal_source,
        "water_log": water_log,
        "steps_per_plan": steps_per_plan,
        "state_update": state_update,
    }


def main():
    parser = argparse.ArgumentParser(description="avoid_fixed force-free 7D diffusion inference (single-goal)")
    parser.add_argument("--xml", type=str, required=True, help="Input CommonOcean XML scenario")
    parser.add_argument("--goal-x", type=float, default=None, help="Explicit global goal X (meters)")
    parser.add_argument("--goal-y", type=float, default=None, help="Explicit global goal Y (meters)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (default: auto-detect in weights/)")
    parser.add_argument("--output", type=str, default=None, help="Output XML path")
    parser.add_argument("--ego-id", type=int, default=None, help="Force a specific ego vessel ID")
    parser.add_argument("--diffusion-steps", type=int, default=6, help="Diffusion denoising steps (default: 6)")
    parser.add_argument("--arrival-dist", type=float, default=200.0, help="Goal arrival threshold (meters)")
    parser.add_argument("--max-distance", type=float, default=20000.0, help="Stop if distance to goal exceeds this (meters)")
    parser.add_argument("--max-frames", type=int, default=20000, help="Hard cap on total predicted frames")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--use-ema", action="store_true", help="Use EMA shadow weights")
    parser.add_argument("--device", type=str, default=None, help="Force device: cpu or cuda")
    parser.add_argument("--steps-per-plan", type=int, default=15,
                        help="plan steps executed before replanning (1-15; synth_rollout.py uses 5)")
    parser.add_argument("--state-update", choices=STATE_UPDATES, default="rollout",
                        help="rollout = accumulated heading + body velocity + yaw rate, as synth_rollout.py "
                             "(2026-12-23 fix); legacy = pre-fix update, only to reproduce old numbers")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    result = run_single_goal(
        xml_path=args.xml, goal_x=args.goal_x, goal_y=args.goal_y,
        checkpoint_path=args.checkpoint, output_path=args.output,
        ego_id=args.ego_id, diffusion_steps=args.diffusion_steps,
        arrival_dist=args.arrival_dist, max_distance_from_goal=args.max_distance,
        max_frames=args.max_frames, device=device, seed=args.seed, use_ema=args.use_ema,
        steps_per_plan=args.steps_per_plan, state_update=args.state_update,
    )
    print(f"\nResult: ego={result['ego_id']} steps={result['predicted_steps']} "
          f"dist={result['final_goal_dist']:.1f}m termination={result['termination_reason']} "
          f"output={result['output']}")


if __name__ == "__main__":
    main()
