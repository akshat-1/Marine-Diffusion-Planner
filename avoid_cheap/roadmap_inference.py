#!/usr/bin/env python3
"""
Goal-Conditioned Maritime Diffusion Transformer Inference Engine.

Static-land visibility-roadmap guidance preserves the far destination while
conditioning each rollout on a clear local target at most 400 m away. An
unreachable clearance-safe route raises ValueError rather than steering through
land. Learned motion and dynamic-vessel collision checks remain unchanged.

Usage Examples:
  # Predict trajectory toward a relative goal 300m ahead and 100m to the right:
  python -m avoid_cheap.inference --xml downloaded_scenarios/scenario_004872.xml --goal-dx 300 --goal-dy 100 --output predicted_scenario_goal.xml

  # Predict trajectory toward an absolute global target location (X=500.0, Y=300.0):
  python -m avoid_cheap.inference --xml downloaded_scenarios/scenario_004872.xml --goal-x 500 --goal-y 300 --output predicted_scenario_goal.xml
"""

import os
import sys
import glob
import math
import random
import argparse
import time
import re
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
    __package__ = "avoid_cheap"

INFERENCE_LIVE_LOG_PATH = os.path.join(SCRIPT_DIR, "inference.log")
DEFAULT_MAX_FRAMES = 20000


def log_print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    msg = sep.join(map(str, args))
    timestamp = time.strftime("[%H:%M:%S]")
    line = f"{timestamp}[INFO] {msg}"

    sys.stdout.write(line + end)
    sys.stdout.flush()
    try:
        with open(INFERENCE_LIVE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + end)
            f.flush()
    except Exception:
        pass


from commonocean.common.file_reader import CommonOceanFileReader
from commonocean.common.file_writer import CommonOceanFileWriter, OverwriteExistingFile
from commonocean.scenario.trajectory import Trajectory
from commonroad.scenario.state import CustomState as State
from commonocean.scenario.obstacle import DynamicObstacle
from commonocean.prediction.prediction import TrajectoryPrediction
from commonocean.planning.planning_problem import PlanningProblemSet, PlanningProblem, GoalRegion
from commonroad.geometry.shape import Rectangle
from commonroad.common.util import Interval
from shapely.geometry import Polygon, Point, LineString

from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
from .utils import ZScoreNormalizer, clamp_normalized_goal, normalize_xy
from .astar_planner import CoastlineGraphPlanner
from .checkpoint_contract import validate_checkpoint


# Epoch-71 was trained in a fixed observation-anchor frame. Roadmap nodes may
# look 1.0-1.5 km ahead, while the actual model conditioning vector remains
# clipped to its trained 400 m local-goal radius.
GUIDANCE_POLICY = {
    "route_lookahead_distance": 1250.0,
    "use_turn_room": False,
    "enforce_route_progress": True,
    "turn_angle_threshold": 0.8,
    "turn_heading_step": 0.6,
    "turn_room_distance": 750.0,
    "action_horizon": 5,
}
LEGACY_REFERENCE_MODE = True
LEGACY_ROLLOUT_MODE = False
USE_GUIDANCE_STEERING_FRAME = False
USE_PREDICTED_RELATIVE_HEADING = True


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
    world_dx = cos_t * rel_dx - sin_t * rel_dy
    world_dy = sin_t * rel_dx + cos_t * rel_dy
    return world_dx, world_dy


def _state_values(state):
    """Return body velocity, heading, yaw rate and position from a CommonRoad state."""
    position = np.asarray(state.position, dtype=np.float64)
    return (
        float(getattr(state, "velocity", 0.0)),
        float(getattr(state, "velocity_y", 0.0)),
        float(getattr(state, "orientation", 0.0)),
        float(getattr(state, "yaw_rate", 0.0)),
        position,
    )


def _is_anchored_vessel(obstacle):
    """Match the training dataset's exclusion of anchored vessels."""
    obstacle_type = getattr(obstacle, "obstacle_type", None)
    type_name = getattr(obstacle_type, "name", obstacle_type)
    return str(type_name).upper() == "ANCHOREDVESSEL"


def _latest_epoch_checkpoint(*directories):
    """Return the highest numbered checkpoint across candidate directories."""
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


def _make_state(position, orientation, velocity, velocity_y, yaw_rate, time_step,
                template=None):
    """Construct a state while remaining compatible with older CommonRoad IO."""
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
        values = {
            name: value for name, value in values.items()
            if name in used_attributes
        }
    try:
        return State(**values)
    except TypeError:
        values.pop("velocity_y", None)
        values.pop("yaw_rate", None)
        return State(**values)


def _state_at_time(states, time_step, after_horizon="hold_last"):
    """Lookup a state without teleporting an obstacle back to time zero."""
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
    """Extract polygon vertices across CommonRoad/CommonOcean shape versions."""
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


def _build_scene_tensors(
    scenario,
    ego_id,
    history_states,
    anchor_x,
    anchor_y,
    anchor_theta,
    state_normalizer,
    map_normalizer,
    device,
    max_agents=10,
    max_polylines=20,
    obs_frames=15,
    map_points=20,
):
    """Build inference context tensors using the same feature contract as training."""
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

    maps = np.zeros((max_polylines, map_points, 2), dtype=np.float32)
    map_mask = np.ones((max_polylines,), dtype=bool)
    point_mask = np.ones((max_polylines, map_points), dtype=bool)
    map_idx = 0
    for obstacle in getattr(scenario, "static_obstacles", []):
        if map_idx >= max_polylines:
            break
        vertices = _extract_shape_vertices(getattr(obstacle, "obstacle_shape", None))
        if len(vertices) == 0:
            continue
        sampled, sampled_mask = _resample_polyline(vertices, map_points)
        for p_idx, point in enumerate(sampled):
            rx, ry = transform_to_egocentric(
                point[0], point[1], 0.0, 0.0, 0.0, anchor_x, anchor_y, anchor_theta
            )[:2]
            maps[map_idx, p_idx] = [rx, ry]
        map_mask[map_idx] = False
        point_mask[map_idx] = sampled_mask
        map_idx += 1

    ego_features = []
    recent = list(history_states[-obs_frames:])
    if len(recent) < obs_frames:
        recent = [history_states[0]] * (obs_frames - len(recent)) + recent
    for idx, st in enumerate(recent):
        prev = recent[idx - 1] if idx > 0 else None
        u, v, theta, yaw_rate, pos = _state_values(st)
        vx = u * np.cos(theta) - v * np.sin(theta)
        vy = u * np.sin(theta) + v * np.cos(theta)
        rx, ry, rvx, rvy, rtheta = transform_to_egocentric(
            pos[0], pos[1], vx, vy, theta, anchor_x, anchor_y, anchor_theta
        )
        beta = (np.arctan2(vy, vx) - theta + np.pi) % (2.0 * np.pi) - np.pi
        ego_features.append([rx, ry, rvx, rvy, rtheta, yaw_rate, beta])
    # Use Python lists at the NumPy↔Torch boundary. Some cluster Torch builds
    # are CPU-usable but cannot initialize their NumPy bridge against the
    # cluster's older NumPy/ABI combination.
    ego_tensor = torch.tensor(ego_features, dtype=torch.float32, device=device).unsqueeze(0)
    agent_tensor = torch.tensor(agents.tolist(), dtype=torch.float32, device=device).unsqueeze(0)
    map_tensor = torch.tensor(maps.tolist(), dtype=torch.float32, device=device).unsqueeze(0)
    agent_mask_t = torch.tensor(agent_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    map_mask_t = torch.tensor(map_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    point_mask_t = torch.tensor(point_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    ego_norm = state_normalizer.normalize(ego_tensor)
    agents_norm = state_normalizer.normalize(agent_tensor)
    maps_norm = map_normalizer.normalize(map_tensor)
    return ego_norm, agents_norm, maps_norm, agent_mask_t, map_mask_t, point_mask_t, map_tensor


def _propagate_ego_state(
    previous_state,
    action,
    dt,
    time_step,
    max_rot_rate=np.deg2rad(3.0),
    velocity_frame_heading=None,
    use_predicted_relative_heading=False,
):
    """Propagate a vessel using velocity and yaw-rate action channels.

    The training/checkpoint contract represents velocity channels in the fixed
    observation-anchor frame.  ``velocity_frame_heading`` selects that frame
    for rollout integration; ``None`` retains the legacy current-body-heading
    behavior for standalone callers.
    """
    u, v, theta, _, position = _state_values(previous_state)
    u_new, v_new, relative_heading, yaw_rate = [float(x) for x in action]
    velocity_heading = theta if velocity_frame_heading is None else float(velocity_frame_heading)
    c, s = np.cos(velocity_heading), np.sin(velocity_heading)
    world_v = np.array([c * u_new - s * v_new, s * u_new + c * v_new])
    new_position = position + world_v * dt
    if use_predicted_relative_heading:
        # The cheap training target stores the future state heading relative
        # to the fixed observation anchor.  It is not a heading increment.
        new_theta = velocity_heading + relative_heading
    else:
        yaw_rate = float(np.clip(yaw_rate, -max_rot_rate, max_rot_rate))
        new_theta = theta + yaw_rate * dt
    c2, s2 = np.cos(new_theta), np.sin(new_theta)
    body_v = np.array([c2 * world_v[0] + s2 * world_v[1], -s2 * world_v[0] + c2 * world_v[1]])
    return _make_state(new_position, new_theta, body_v[0], body_v[1], yaw_rate, time_step)


def _enforce_route_progress(previous_position, proposed_position, route_target):
    """Keep a generated step on the forward side of the active route target.

    The checkpoint remains responsible for the vessel motion, but a diffusion
    sample can occasionally command a full step in the opposite direction of
    the current A* node.  In a receding-horizon loop that makes the next
    conditioning target alternate and produces a visible waypoint loop.  Only
    a strictly backward step is corrected.  Lateral motion and a step that
    passes the node are preserved.
    """
    previous = np.asarray(previous_position, dtype=np.float64)
    proposed = np.asarray(proposed_position, dtype=np.float64)
    target = np.asarray(route_target, dtype=np.float64)
    route_delta = target - previous
    route_distance = float(np.linalg.norm(route_delta))
    step = proposed - previous
    step_distance = float(np.linalg.norm(step))
    if (route_distance <= 1e-9 or step_distance <= 1e-9):
        return proposed.copy(), False
    route_unit = route_delta / route_distance
    forward_distance = float(np.dot(step, route_unit))
    if forward_distance >= 0.0:
        return proposed.copy(), False
    # Reflect only the backward component, preserving lateral motion. Cap the
    # replacement forward component so recovery cannot jump past the node.
    lateral = step - forward_distance * route_unit
    corrected_forward = min(-forward_distance, route_distance)
    corrected = previous + corrected_forward * route_unit + lateral
    return corrected, True


def _coastline_roadmap(
    scenario,
    start_position,
    clearance=70.0,
    ego_length=None,
    ego_width=None,
    land_clearance_factor=4.0,
):
    """Build static visibility once; endpoint queries reuse the corner graph.

    With hull dimensions, ``CoastlineGraphPlanner`` replaces the legacy scalar
    clearance with its conservative centerline buffer. With no dimensions this
    deliberately retains the existing 70 m centerline behavior.
    """
    planner = CoastlineGraphPlanner(
        min_clearance=clearance,
        edge_clearance=0.0,
        ego_length=ego_length,
        ego_width=ego_width,
        land_clearance_factor=land_clearance_factor,
        use_reward_hull_buffer=True,
    )
    planner.build_graph(scenario, start_position=start_position)
    return planner


def _resolve_ego_dimensions(ego_ship, ego_length=None, ego_width=None):
    """Resolve explicit hull overrides, falling back to the scenario shape."""
    shape = getattr(ego_ship, "obstacle_shape", None)

    def read(name):
        value = getattr(shape, name, None)
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return value if np.isfinite(value) and value >= 0.0 else None

    shape_length, shape_width = read("length"), read("width")
    length = shape_length if ego_length is None else ego_length
    width = shape_width if ego_width is None else ego_width
    if length is None and width is None:
        return None, None
    if length is None or width is None:
        raise ValueError("ego_length and ego_width must be supplied together or available on the ego shape")
    return float(length), float(width)


def _capture_roadmap_snapshot(planner, path):
    """Copy the exact planner state needed by the XML viewer.

    The snapshot is captured immediately after the initial A* query. It is
    intentionally independent from later replans so the viewer can display
    the same graph, potentials, and selected nodes that produced the initial
    inference route.
    """
    node_coords = getattr(planner, "node_coords", None)
    node_potentials = getattr(planner, "node_potentials", None)
    normalized = getattr(planner, "normalized_node_potentials", None)
    if node_coords is None or node_potentials is None or normalized is None:
        return None
    path = np.asarray(path, dtype=float).copy()
    selected_node_ids = list(getattr(planner, "last_path_node_ids", None) or ())
    # A* normally provides one node ID for every returned waypoint. Validate
    # that contract before writing it; otherwise the XML could contain a
    # route that the viewer cannot map back to the persisted graph.
    try:
        selected_node_ids = [int(node_id) for node_id in selected_node_ids]
        valid_ids = (
            len(selected_node_ids) == len(path) and
            len(selected_node_ids) > 0 and
            all(0 <= node_id < len(node_coords) for node_id in selected_node_ids) and
            np.allclose(
                np.asarray(node_coords)[selected_node_ids],
                path,
                rtol=0.0,
                atol=1e-6,
            )
        )
    except (TypeError, ValueError, IndexError):
        valid_ids = False
    if not valid_ids:
        # Keep the route drawable even if a third-party planner adapter did
        # not preserve IDs. Exact IDs are preferred, but never write IDs that
        # point at unrelated graph nodes.
        selected_node_ids = []

    return {
        "path": path,
        "selected_node_ids": selected_node_ids,
        "node_coords": np.asarray(node_coords, dtype=float).copy(),
        "node_potentials": np.asarray(node_potentials, dtype=float).copy(),
        "normalized_node_potentials": np.asarray(normalized, dtype=float).copy(),
        "coastline_node_count": int(getattr(planner, "coastline_node_count", 0)),
        "open_water_node_count": int(getattr(planner, "open_water_node_count", 0)),
        "coastline_potential": float(getattr(planner, "coastline_potential", 1_000_000.0)),
        "open_water_bounds": getattr(planner, "open_water_bounds", None),
        "open_water_spacing": float(getattr(planner, "open_water_spacing", 600.0)),
        "open_water_margin": float(getattr(planner, "open_water_margin", 1200.0)),
        "potential_edge_weight": float(getattr(planner, "potential_edge_weight", 20.0)),
        "potential_normalization_min": getattr(planner, "potential_normalization_min", None),
        "potential_normalization_max": getattr(planner, "potential_normalization_max", None),
    }


@dataclass
class _VisibilityRoadmapGuidance:
    """Visible, bounded local targets on a static-land centerline route.

    The diffusion model controls velocity/yaw, while every proposed centerline
    transition is rejected unless it is clear of full-resolution buffered land.
    Dynamic-vessel collision avoidance remains a learned behavior.
    """

    planner: CoastlineGraphPlanner
    goal: np.ndarray
    path: list
    waypoint_idx: int = 1
    replan_count: int = 0
    transition_replan_count: int = 0
    unsafe_transition_count: int = 0
    replan_failure_count: int = 0
    unroutable_fallback_count: int = 0
    last_safe_position: np.ndarray = None
    waypoint_tolerance: float = 50.0
    planned_path: list = None
    roadmap_snapshot: dict = None
    allow_unroutable_fallback: bool = False
    route_lookahead_distance: float = 1800.0
    turn_angle_threshold: float = 1.0
    turn_heading_step: float = 0.75
    turn_room_distance: float = 900.0
    last_target_kind: str = "route"
    last_route_target: np.ndarray = None

    @classmethod
    def create(cls, planner, start_position, goal_position,
               allow_unroutable_fallback=False):
        path = planner.plan(start_position, goal_position)
        if path is None:
            raise ValueError("No clearance-safe visibility route from ego to goal")
        path = [np.asarray(point, dtype=np.float64) for point in path]
        if any(
            not planner.transition_is_clear(left, right)
            for left, right in zip(path, path[1:])
        ):
            raise ValueError("Planner returned a route containing an unsafe land transition")
        policy = globals().get("GUIDANCE_POLICY", {})
        if not isinstance(policy, dict):
            policy = {}
        return cls(
                   planner, np.asarray(goal_position, dtype=np.float64), path,
                   min(1, len(path) - 1),
                   last_safe_position=np.asarray(start_position, dtype=np.float64).copy(),
                   planned_path=[list(point) for point in path],
                   roadmap_snapshot=_capture_roadmap_snapshot(planner, path),
                   allow_unroutable_fallback=bool(allow_unroutable_fallback),
                   route_lookahead_distance=float(policy.get(
                       "route_lookahead_distance", 1800.0
                   )),
                   turn_angle_threshold=float(policy.get(
                       "turn_angle_threshold", 1.0
                   )),
                   turn_heading_step=float(policy.get(
                       "turn_heading_step", 0.75
                   )),
                   turn_room_distance=float(policy.get(
                       "turn_room_distance", 900.0
                   )),
               )

    def replan_from(self, position, reason="visibility"):
        """Reconnect a route from the last known safe centerline position."""
        position = np.asarray(position, dtype=np.float64)
        path = self.planner.plan(position, self.goal)
        if path is None:
            self.replan_failure_count += 1
            return None
        path = [np.asarray(point, dtype=np.float64) for point in path]
        if any(
            not self.planner.transition_is_clear(left, right)
            for left, right in zip(path, path[1:])
        ):
            self.replan_failure_count += 1
            return None
        self.path = path
        self.waypoint_idx = min(1, len(path) - 1)
        self.replan_count += 1
        if reason == "unsafe_transition":
            self.transition_replan_count += 1
        self.last_safe_position = position.copy()
        return path

    def commit_safe_position(self, position):
        """Track the center of the most recently committed safe state."""
        self.last_safe_position = np.asarray(position, dtype=np.float64).copy()

    @property
    def ego_length(self):
        return self.planner.ego_length

    @property
    def ego_width(self):
        return self.planner.ego_width

    @property
    def land_clearance_factor(self):
        return self.planner.land_clearance_factor

    @property
    def centerline_buffer(self):
        return self.planner.centerline_buffer

    def stage_target(self, position, lookahead_dist=None, vessel_heading=None):
        """Choose the next waypoint in the retained A* route.

        The route is computed once for the current static-land geometry. The
        learned model receives a bounded target toward a farther visible route
        node. Large heading errors use a temporary clearance-checked turn-room
        target so a vessel can turn before committing to the route. If the
        generated vessel leaves the current route's visibility component, the
        route is rebuilt from that actual position.
        """
        position = np.asarray(position, dtype=np.float64)
        self.last_safe_position = position.copy()
        self.last_target_kind = "route"
        self.last_route_target = None
        points = np.asarray(self.path, dtype=np.float64)
        if len(points) <= 1:
            return self.goal.copy()

        max_local_distance = 400.0 if lookahead_dist is None else float(lookahead_dist)
        if not np.isfinite(max_local_distance) or max_local_distance < 0.0:
            raise ValueError("lookahead_dist must be finite and nonnegative")

        def fallback_target():
            """Refuse to invent a direct target after the safe route is lost."""
            if self.allow_unroutable_fallback:
                self.unroutable_fallback_count += 1
            raise ValueError("Ego has no clearance-safe visibility route to goal")

        # A waypoint is complete only when the vessel reaches or passes it.
        # This preserves the A* sequence instead of allowing a direct visible
        # goal to bypass the route's intervening corner nodes.
        while self.waypoint_idx < len(points) - 1:
            previous = points[max(0, self.waypoint_idx - 1)]
            waypoint = points[self.waypoint_idx]
            delta = waypoint - previous
            distance = float(np.linalg.norm(waypoint - position))
            passed = bool(np.dot(position - waypoint, delta) >= 0.0) if np.linalg.norm(delta) > 1e-9 else False
            if distance <= self.waypoint_tolerance or passed:
                self.waypoint_idx += 1
                continue
            break

        if self.waypoint_idx >= len(points):
            return self.goal.copy()

        # Prefer a farther visible route node when the path contains many
        # short lattice edges. This gives the learned controller a meaningful
        # direction instead of making it chase every 600 m graph vertex.
        route_target = points[self.waypoint_idx]
        visible_target = None
        route_distance = 0.0
        for candidate_idx in range(self.waypoint_idx, len(points)):
            if candidate_idx == self.waypoint_idx:
                route_distance = float(np.linalg.norm(points[candidate_idx] - position))
            else:
                route_distance += float(np.linalg.norm(
                    points[candidate_idx] - points[candidate_idx - 1]
                ))
            if (candidate_idx > self.waypoint_idx and
                    route_distance > self.route_lookahead_distance):
                break
            candidate = points[candidate_idx]
            if self.planner.segment_is_clear(position, candidate):
                visible_target = candidate
        if visible_target is not None:
            route_target = visible_target
        self.last_route_target = route_target.copy()

        if not self.planner.segment_is_clear(position, route_target):
            replanned = self.replan_from(position, reason="visibility")
            if replanned is None:
                return fallback_target()
            points = np.asarray(self.path, dtype=np.float64)
            if len(points) <= 1:
                return self.goal.copy()
            route_target = points[self.waypoint_idx]
            self.last_route_target = route_target.copy()

        target = route_target
        # If the vessel is facing well away from the route, create a temporary
        # clearance-checked turn-room target. It advances the heading in a
        # controlled increment before the model is asked to follow the route;
        # otherwise a 15-step prediction can travel 400--600 m in the old
        # direction before the next waypoint update.
        guidance_policy = globals().get("GUIDANCE_POLICY", {})
        use_turn_room = True
        if isinstance(guidance_policy, dict):
            use_turn_room = bool(guidance_policy.get("use_turn_room", True))
        if vessel_heading is not None and use_turn_room:
            heading = float(vessel_heading)
            route_heading = float(np.arctan2(
                route_target[1] - position[1], route_target[0] - position[0]
            ))
            heading_error = (
                route_heading - heading + np.pi
            ) % (2.0 * np.pi) - np.pi
            if abs(heading_error) > self.turn_angle_threshold:
                turn_heading = heading + float(np.sign(heading_error)) * min(
                    abs(heading_error), self.turn_heading_step
                )
                direction = np.array([
                    np.cos(turn_heading), np.sin(turn_heading)
                ])
                for scale in (1.0, 0.75, 0.5, 0.25):
                    candidate = position + direction * (
                        self.turn_room_distance * scale
                    )
                    if (self.planner.point_is_clear(candidate) and
                            self.planner.segment_is_clear(position, candidate)):
                        target = candidate
                        self.last_target_kind = "turn_room"
                        break

        if not self.planner.segment_is_clear(position, target):
            return fallback_target()
        delta = target - position
        distance = float(np.linalg.norm(delta))
        if distance > max_local_distance and distance > 1e-9:
            target = position + delta * (max_local_distance / distance)
        return target.copy()


def _write_roadmap_metadata(output_path, guidance):
    """Persist the exact initial A* roadmap snapshot in an XML comment.

    CommonOcean does not define a roadmap field, so the route is stored as a
    standards-compatible comment. Readers ignore it, while the project viewer
    can draw the exact graph, potentials, and selected A* nodes that guided
    this prediction without rebuilding or approximating the planner.
    """
    import json as _json

    if not output_path:
        return
    snapshot = guidance.roadmap_snapshot
    if snapshot is None:
        snapshot = _capture_roadmap_snapshot(
            guidance.planner,
            guidance.planned_path if guidance.planned_path is not None else guidance.path,
        )
    if snapshot is None:
        return

    def points(value):
        return [[float(point[0]), float(point[1])] for point in np.asarray(value, dtype=float)]

    def vector(value):
        return [float(item) for item in np.asarray(value, dtype=float).reshape(-1)]

    open_water_bounds = snapshot.get("open_water_bounds")
    payload = {
        "version": 2,
        "clearance_m": guidance.planner.effective_clearance,
        "path": points(snapshot["path"]),
        "selected_node_ids": [int(node_id) for node_id in snapshot["selected_node_ids"]],
        "node_coords": points(snapshot["node_coords"]),
        "node_potentials": vector(snapshot["node_potentials"]),
        "normalized_node_potentials": vector(snapshot["normalized_node_potentials"]),
        "coastline_node_count": snapshot["coastline_node_count"],
        "open_water_node_count": snapshot["open_water_node_count"],
        "coastline_potential": snapshot["coastline_potential"],
        "open_water_bounds": None if open_water_bounds is None else [
            float(value) for value in open_water_bounds
        ],
        "open_water_spacing": snapshot["open_water_spacing"],
        "open_water_margin": snapshot["open_water_margin"],
        "potential_edge_weight": snapshot["potential_edge_weight"],
        "potential_normalization_min": snapshot["potential_normalization_min"],
        "potential_normalization_max": snapshot["potential_normalization_max"],
    }
    try:
        with open(output_path, "r", encoding="utf-8") as stream:
            contents = stream.read()
        marker = "<!-- diffusion_roadmap:"
        comment = f"{marker}{_json.dumps(payload, separators=(',', ':'))} -->"
        closing = "</commonOcean>"
        if closing not in contents:
            return
        # Replace stale metadata when an output path is reused. The writer
        # may preserve XML comments, and retaining an earlier snapshot makes
        # the viewer display nodes from a different inference run.
        contents = re.sub(
            r"<!--\s*diffusion_roadmap:\s*\{.*?\}\s*-->\s*",
            "",
            contents,
            flags=re.DOTALL,
        )
        contents = contents.replace(closing, f"{comment}\n{closing}", 1)
        with open(output_path, "w", encoding="utf-8") as stream:
            stream.write(contents)
    except (OSError, TypeError, ValueError):
        # The prediction itself has already been written; metadata is an
        # optional visualization aid and must not invalidate the output.
        return


#: Shortest automatic goal that still leaves meaningful rollout ahead. Coastal
#: AIS scenarios frequently offer no reachable water 6-8 km ahead, so goal
#: selection relaxes toward this distance instead of aborting inference.
MIN_AUTOMATIC_GOAL_DISTANCE = 800.0
RAYCAST_GOAL_DISTANCES = (
    10000.0,
    8000.0,
    6500.0,
    5000.0,
    4000.0,
    3500.0,
    2500.0,
    1500.0,
    1000.0,
)


def _goal_distance_ladder(min_dist, fallback_distances=None):
    """Return strictly decreasing minimum goal distances to try in order."""
    requested = float(min_dist)
    if not math.isfinite(requested) or requested <= 0.0:
        raise ValueError("min_goal_dist must be finite and positive")
    if fallback_distances is None:
        raw = [requested]
        for fraction in (0.5, 0.25):
            raw.append(max(requested * fraction, MIN_AUTOMATIC_GOAL_DISTANCE))
        raw.append(MIN_AUTOMATIC_GOAL_DISTANCE)
    else:
        raw = [requested] + [float(value) for value in fallback_distances]
    ladder = []
    for value in raw:
        if not math.isfinite(value) or value <= 0.0:
            continue
        if ladder and value >= ladder[-1] - 1e-9:
            continue
        ladder.append(value)
    return ladder


def select_open_ocean_far_goal(
    scenario,
    ego_ship,
    initial_ego_pos,
    initial_ego_theta,
    min_dist=6000.0,
    target_dist=8000.0,
    planner=None,
    clearance=70.0,
    ego_length=None,
    ego_width=None,
    land_clearance_factor=4.0,
    fallback_distances=None,
    verbose=False,
):
    candidates = []

    for obs in scenario.dynamic_obstacles:
        if obs.obstacle_id == ego_ship.obstacle_id:
            continue
        if _is_anchored_vessel(obs):
            continue
        if hasattr(obs, 'prediction') and obs.prediction is not None and hasattr(obs.prediction, 'trajectory') and obs.prediction.trajectory is not None:
            states = [obs.initial_state] + list(obs.prediction.trajectory.state_list)
            for st in states:
                pos = np.array([float(st.position[0]), float(st.position[1])])
                d = float(np.hypot(pos[0] - initial_ego_pos[0], pos[1] - initial_ego_pos[1]))
                if d > MIN_AUTOMATIC_GOAL_DISTANCE:
                    candidates.append((pos, d, "open_water_traffic_lane"))

    for angle_offset in [0.0, np.pi/6, -np.pi/6, np.pi/4, -np.pi/4, np.pi/3, -np.pi/3]:
        heading = initial_ego_theta + angle_offset
        vec = np.array([np.cos(heading), np.sin(heading)])
        for d_step in RAYCAST_GOAL_DISTANCES:
            p_proj = initial_ego_pos + vec * d_step
            candidates.append((p_proj, d_step, "forward_raycast_projection"))

    if planner is None:
        planner = _coastline_roadmap(
            scenario,
            initial_ego_pos,
            clearance=clearance,
            ego_length=ego_length,
            ego_width=ego_width,
            land_clearance_factor=land_clearance_factor,
        )
    # A start point inside the hull-buffered land cannot reach any goal, and
    # reporting a goal failure there would hide the real cause.
    if not planner.point_is_clear(initial_ego_pos):
        raise ValueError(
            "Initial ego center lies inside the full-resolution hull-buffered "
            f"land geometry (effective clearance "
            f"{getattr(planner, 'effective_clearance', clearance):.2f} m); "
            "automatic goal selection requires a navigable start position. "
            "Use a scenario whose ego has open water around it, or lower "
            "--land-clearance when the operational margin is too conservative."
        )
    thresholds = _goal_distance_ladder(min_dist, fallback_distances)
    # Direct visibility is not reachability: keep far goals behind islands when
    # the roadmap supplies a valid detour, instead of shortening the destination.
    ordered = sorted(candidates, key=lambda candidate: abs(candidate[1] - target_dist))
    for threshold in thresholds:
        for pos, distance, source in ordered:
            if distance <= threshold:
                continue
            # ``plan`` also validates endpoints, but keep the explicit point check
            # here so automatic goal selection cannot return a coastline point or
            # a point inside the active clearance buffer.
            if planner.point_is_clear(pos) and planner.plan(initial_ego_pos, pos) is not None:
                if verbose and threshold < thresholds[0]:
                    log_print(
                        "⚠️ GOAL DISTANCE RELAXED: "
                        f"requested>{thresholds[0]:g}m, selected {distance:.1f}m "
                        f"({source}) because no longer reachable open-water goal exists"
                    )
                return pos, distance, source
    raise ValueError(
        "No reachable open-water goal beyond "
        f"{thresholds[-1]:g} m (tried {', '.join(f'{value:g}' for value in thresholds)} m) "
        "with the requested clearance"
    )


def _point_clear_of_land(pos, static_obstacles, clearance=70.0):
    pt = Point(float(pos[0]), float(pos[1]))
    for st_obs in static_obstacles:
        shape = getattr(st_obs, 'obstacle_shape', None)
        if shape is None:
            continue
        shp_obj = getattr(shape, 'shapely_object', None)
        if shp_obj is not None:
            try:
                if shp_obj.distance(pt) < clearance:
                    return False
            except Exception:
                pass
        elif hasattr(shape, 'center'):
            c = shape.center
            if np.hypot(pos[0] - c[0], pos[1] - c[1]) < clearance:
                return False
    return True


def _route_clear_of_land(start, goal, static_obstacles, clearance=70.0):
    """Check the complete straight route, not only the goal endpoint."""
    route = LineString([tuple(np.asarray(start, dtype=float)), tuple(np.asarray(goal, dtype=float))])
    for obstacle in static_obstacles:
        shape = getattr(obstacle, "obstacle_shape", None)
        geometry = getattr(shape, "shapely_object", None)
        if geometry is not None:
            if route.intersects(geometry.buffer(float(clearance))):
                return False
        elif hasattr(shape, "center"):
            center = np.asarray(shape.center, dtype=float)
            if route.distance(Point(center)) < clearance:
                return False
    return True


def select_directional_goal(scenario, initial_ego_pos, initial_ego_theta, mode,
                            forward_dist=10000.0, perp_dist=10000.0,
                            opposite_dist=3000.0, perp_side="right", planner=None,
                            clearance=70.0, ego_length=None, ego_width=None,
                            land_clearance_factor=4.0):
    angle_offsets = {
        "forward": 0.0,
        "perp": (np.pi / 2.0 if perp_side == "left" else -np.pi / 2.0),
        "opposite": np.pi,
    }
    base_dists = {"forward": forward_dist, "perp": perp_dist, "opposite": opposite_dist}

    ang = initial_ego_theta + angle_offsets[mode]
    vec = np.array([np.cos(ang), np.sin(ang)])

    base_d = float(base_dists[mode])
    ladder = [base_d]
    d = base_d
    while d > 500.0:
        d = max(500.0, d * 0.65)
        ladder.append(d)

    if planner is None:
        planner = _coastline_roadmap(
            scenario,
            initial_ego_pos,
            clearance=clearance,
            ego_length=ego_length,
            ego_width=ego_width,
            land_clearance_factor=land_clearance_factor,
        )
    for cand_d in ladder:
        p = np.asarray(initial_ego_pos, dtype=np.float64) + vec * cand_d
        if planner.plan(initial_ego_pos, p) is not None:
            return p, float(cand_d), f"directional_{mode}_{int(round(cand_d))}m"

    raise ValueError(f"No reachable open-water goal for directional mode {mode!r}")


def generate_polynomial_guidance_path(start_pos, start_theta, goal_pos, num_stages=6, static_obstacles=None):
    P0 = np.array(start_pos, dtype=np.float64)
    Pg = np.array(goal_pos, dtype=np.float64)
    D = float(np.hypot(Pg[0] - P0[0], Pg[1] - P0[1]))
    if D < 1e-3:
        D = 100.0

    u0 = np.array([np.cos(start_theta), np.sin(start_theta)]) * D
    ug = (Pg - P0)
    if np.hypot(ug[0], ug[1]) > 1e-3:
        ug = (ug / np.hypot(ug[0], ug[1])) * D
    else:
        ug = u0

    u_dense = np.linspace(0.0, 1.0, 300)
    curve_pts = []
    for u in u_dense:
        h00 = 1 - 3*u**2 + 2*u**3
        h10 = u - 2*u**2 + u**3
        h01 = 3*u**2 - 2*u**3
        h11 = -u**2 + u**3
        pt = h00 * P0 + h10 * u0 + h01 * Pg + h11 * ug
        curve_pts.append(pt)
    curve_pts = np.array(curve_pts)

    deltas = np.hypot(np.diff(curve_pts[:, 0]), np.diff(curve_pts[:, 1]))
    cum_len = np.insert(np.cumsum(deltas), 0, 0.0)
    total_len = cum_len[-1]

    stage_dists = np.linspace(total_len / num_stages, total_len, num_stages)
    intermediate_goals = []
    for d in stage_dists:
        idx = min(np.searchsorted(cum_len, d, side='right') - 1, len(deltas) - 1)
        t_frac = (d - cum_len[idx]) / max(deltas[idx], 1e-9)
        p_interp = curve_pts[idx] + t_frac * (curve_pts[idx + 1] - curve_pts[idx])

        if static_obstacles:
            for st_obs in static_obstacles:
                if hasattr(st_obs, 'obstacle_shape') and hasattr(st_obs.obstacle_shape, 'center'):
                    c = np.array(st_obs.obstacle_shape.center)
                    if np.hypot(p_interp[0] - c[0], p_interp[1] - c[1]) < 50.0:
                        dir_away = p_interp - c
                        norm_d = np.hypot(dir_away[0], dir_away[1])
                        if norm_d > 1e-3:
                            p_interp = c + (dir_away / norm_d) * 60.0

        intermediate_goals.append(p_interp)

    return curve_pts, np.array(intermediate_goals), total_len


def get_ship_polygon(x, y, theta, length=120.0, width=22.0):
    half_l = max(length / 2.0, 10.0)
    half_w = max(width / 2.0, 4.0)
    local_corners = np.array([
        [half_l, half_w],
        [half_l, -half_w],
        [-half_l, -half_w],
        [-half_l, half_w]
    ])
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    world_corners = (rot_mat @ local_corners.T).T + np.array([x, y])
    return Polygon(world_corners)


def check_collisions_at_step(ego_poly, static_obstacles, dynamic_obstacles_states, ego_id):
    n_static_coll = 0
    n_dynamic_coll = 0

    for st_obs in static_obstacles:
        shape = getattr(st_obs, 'obstacle_shape', None)
        if shape is None:
            continue
        shp_obj = getattr(shape, 'shapely_object', None)
        if shp_obj is not None:
            try:
                if ego_poly.intersects(shp_obj):
                    n_static_coll += 1
            except Exception:
                pass
        elif hasattr(shape, 'center'):
            c = shape.center
            dist = float(np.hypot(ego_poly.centroid.x - c[0], ego_poly.centroid.y - c[1]))
            if dist < 30.0:
                n_static_coll += 1

    for obs_id, dyn_info in dynamic_obstacles_states.items():
        if obs_id == ego_id:
            continue
        d_pos, d_orient, d_length, d_width = dyn_info
        ship_poly = get_ship_polygon(d_pos[0], d_pos[1], d_orient, length=d_length, width=d_width)
        try:
            if ego_poly.intersects(ship_poly):
                n_dynamic_coll += 1
        except Exception:
            pass

    return n_static_coll, n_dynamic_coll


def collision_details_at_step(ego_poly, previous_ego_poly, static_obstacles, dynamic_obstacles_states, ego_id):
    """Return collision identities, including a conservative swept footprint."""
    current = ego_poly
    swept = current if previous_ego_poly is None else current.union(previous_ego_poly).convex_hull
    static_ids = set()
    dynamic_ids = set()
    static_clearance = float("inf")
    dynamic_clearance = float("inf")
    for idx, obstacle in enumerate(static_obstacles):
        shape = getattr(obstacle, "obstacle_shape", None)
        geometry = getattr(shape, "shapely_object", None)
        if geometry is None:
            continue
        static_clearance = min(static_clearance, float(current.distance(geometry)))
        if swept.intersects(geometry):
            static_ids.add(int(getattr(obstacle, "obstacle_id", idx)))
    for obs_id, info in dynamic_obstacles_states.items():
        if obs_id == ego_id:
            continue
        d_pos, d_orient, d_length, d_width = info
        ship_poly = get_ship_polygon(d_pos[0], d_pos[1], d_orient, length=d_length, width=d_width)
        dynamic_clearance = min(dynamic_clearance, float(current.distance(ship_poly)))
        if swept.intersects(ship_poly):
            dynamic_ids.add(int(obs_id))
    return static_ids, dynamic_ids, static_clearance, dynamic_clearance


def run_inference_engine(xml_path, model=None, state_normalizer=None, diffusion_sde=None, config=None, device=None,
                         checkpoint_path=None, max_frames=20000, arrival_dist=500.0,
                         max_distance_from_goal=None,
                         min_goal_dist=6000.0, target_goal_dist=8000.0, output_path=None, verbose=False,
                         goal_x=None, goal_y=None, goal_dx=None, goal_dy=None, goal_mode=None,
                         perp_side="right", goal_forward_dist=10000.0, goal_perp_dist=10000.0,
                          goal_opposite_dist=3000.0, ego_id=None, random_ego=False, stages=6,
                          guidance_action_horizon=5,
                          environment_after_horizon="hold_last", extend_surrounding=True,
                          ego_length=None, ego_width=None, land_clearance=70.0,
                           land_clearance_factor=4.0,
                          allow_legacy_checkpoint=False, use_ema=False):
    """
    Direct Programmatic API Entry Point for Goal-Conditioned Trajectory Prediction & Metrics Calculation.
    Imported and called directly by evaluation suites and swarm workers.
    """
    if allow_legacy_checkpoint:
        raise ValueError(
            "Standalone inference requires the current checkpoint contract; "
            "legacy opt-in is available only for deliberate training migration"
        )
    observed_history_mode = bool(globals().get(
        "OBSERVED_HISTORY_MODE", globals().get("LEGACY_REFERENCE_MODE", False)
    ))
    # Epoch-71 mode uses a real 15-frame history, while its anchor-frame action
    # contract still requires normal yaw-rate integration.
    legacy_rollout_mode = bool(globals().get(
        "LEGACY_ROLLOUT_MODE", observed_history_mode
    ))
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is not None and (config is None or diffusion_sde is None):
        raise ValueError(
            "custom model inference requires both config and diffusion_sde"
        )

    if not checkpoint_path:
        if observed_history_mode:
            checkpoint_path = _latest_epoch_checkpoint(
                "weights_avoid",
                os.path.join(SCRIPT_DIR, "weights_avoid"),
            )
        else:
            checkpoint_path = _latest_epoch_checkpoint(
                "weights_goal",
                os.path.join(SCRIPT_DIR, "weights_goal"),
            )

    if model is None:
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            if verbose:
                log_print(f"❌ Error: Model checkpoint not found at '{checkpoint_path}'!")
            return None
        config = DpVlaConfig(
            with_encoder=False, hidden_size=512, depth=6, num_heads=8,
            num_actions=15, dim_action=4, dim_y=12, model_type="x_start", kinematic_type="diff",
        )
        model = DpVlaModel(config).to(device)
        state_normalizer = ZScoreNormalizer(
            mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
            std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
        ).to(device)
        map_normalizer = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)
        alphas_cumprod = torch.cos(((torch.linspace(0, 1000, 1001) / 1000) + 0.008) / 1.008 * 3.141592653589793 * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clip(betas, 0.0001, 0.9999)
        sde = NoiseScheduleVP(schedule="discrete", betas=betas)
        time_sampler = TimeSampler(sample_method="uniform", eps=1e-3)
        diffusion_sde = DiffusionSDE(sde=sde, time_sampler=time_sampler, sample_order=2, sample_skip_type="time_uniform", sample_method="multistep", denoise_to_zero=False)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        validate_checkpoint(checkpoint, allow_legacy=False)
        model_state = checkpoint["model"]
        if use_ema:
            ema_state = checkpoint.get("ema")
            if not isinstance(ema_state, dict) or not isinstance(ema_state.get("shadow"), dict):
                raise ValueError("--use-ema requested, but checkpoint has no EMA shadow state")
            model_state = ema_state["shadow"]
        model.load_state_dict(model_state, strict=True)
        model.eval()
    if state_normalizer is None:
        state_normalizer = ZScoreNormalizer(
            mean=[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0],
            std=[100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5],
        ).to(device)
    map_normalizer = ZScoreNormalizer(mean=[0.0, 0.0], std=[2000.0, 2000.0]).to(device)

    try:
        scenario, existing_problem_set = CommonOceanFileReader(xml_path).open()
    except Exception as exc:
        if verbose:
            log_print(f"Error reading scenario {xml_path}: {exc}")
        return None

    moving_ships = [
        obs for obs in scenario.dynamic_obstacles
        if hasattr(obs, "prediction") and obs.prediction is not None
        and hasattr(obs.prediction, "trajectory") and obs.prediction.trajectory is not None
        and not _is_anchored_vessel(obs)
    ]
    if not moving_ships:
        return None

    ego_ship = None
    if ego_id is not None:
        requested_ego = next(
            (ship for ship in scenario.dynamic_obstacles
             if ship.obstacle_id == int(ego_id)),
            None,
        )
        if requested_ego is not None and _is_anchored_vessel(requested_ego):
            raise ValueError(
                f"Ego vessel {int(ego_id)} is ANCHOREDVESSEL; "
                "inference requires a moving vessel, matching training"
            )
        ego_ship = next((ship for ship in moving_ships if ship.obstacle_id == int(ego_id)), None)
    if ego_ship is None and existing_problem_set is not None:
        try:
            problems = list(existing_problem_set.planning_problem_dict.values())
            problem_id = int(problems[0].planning_problem_id) if problems else None
            ego_ship = next((ship for ship in moving_ships if ship.obstacle_id == problem_id), None)
        except Exception:
            ego_ship = None
    if ego_ship is None:
        all_positions = np.array([obs.initial_state.position for obs in moving_ships])
        cluster_center = np.median(all_positions, axis=0)
        cluster_candidates = []
        for ship in moving_ships:
            p0 = ship.initial_state.position
            dist_to_center = float(np.hypot(p0[0] - cluster_center[0], p0[1] - cluster_center[1]))
            cluster_candidates.append((dist_to_center, ship))
        cluster_candidates.sort(key=lambda x: x[0])
        if random_ego:
            ego_ship = random.choice(moving_ships)
        else:
            ego_ship = cluster_candidates[0][1]

    ego_states = [ego_ship.initial_state] + list(ego_ship.prediction.trajectory.state_list)
    if observed_history_mode:
        # Epoch-71 supervises a real 15-frame history ending at the prediction
        # anchor. Inference evaluates from that same anchor instead of repeating
        # state zero and presenting an unseen
        # stationary history to the checkpoint.
        observed_states = list(ego_states[:15])
        if len(observed_states) < 15:
            observed_states = [ego_states[0]] * (15 - len(observed_states)) + observed_states
        rollout_start_state = observed_states[-1]
    else:
        observed_states = []
        rollout_start_state = ego_states[0]
    initial_ego_pos = np.array([
        float(rollout_start_state.position[0]),
        float(rollout_start_state.position[1]),
    ])
    initial_ego_theta = float(getattr(rollout_start_state, 'orientation', 0.0))
    resolved_ego_length, resolved_ego_width = _resolve_ego_dimensions(
        ego_ship, ego_length=ego_length, ego_width=ego_width
    )
    roadmap_build_started = time.perf_counter() if verbose else None
    if verbose:
        static_obstacles = list(getattr(scenario, "static_obstacles", []) or [])
        raw_vertex_count = 0
        for obstacle in static_obstacles:
            shape = getattr(obstacle, "obstacle_shape", None)
            vertices = getattr(shape, "vertices", None)
            try:
                vertices = vertices() if callable(vertices) else vertices
                raw_vertex_count += 0 if vertices is None else len(vertices)
            except (TypeError, ValueError, AttributeError):
                pass
        log_print(
            "🗺️ VISIBILITY ROADMAP BUILD BEGIN: "
            f"static_obstacles={len(static_obstacles)}, "
            f"raw_vertices={raw_vertex_count}, "
            f"clearance={land_clearance:.1f}m, "
            f"ego_length={resolved_ego_length}, ego_width={resolved_ego_width}, "
            f"clearance_factor={land_clearance_factor:.2f}, "
            f"start=({initial_ego_pos[0]:.1f}, {initial_ego_pos[1]:.1f})"
        )
    route_planner = _coastline_roadmap(
        scenario,
        initial_ego_pos,
        clearance=land_clearance,
        ego_length=resolved_ego_length,
        ego_width=resolved_ego_width,
        land_clearance_factor=land_clearance_factor,
    )
    if verbose:
        static_nodes = getattr(route_planner, "static_node_coords", None)
        static_node_count = 0 if static_nodes is None else len(static_nodes)
        static_graph = getattr(route_planner, "static_graph", None) or {}
        static_edge_count = sum(len(edges) for edges in static_graph.values()) // 2
        polygons = getattr(route_planner, "shapely_polys", None) or []
        forbidden_land = getattr(route_planner, "unified_land", None)
        land_bounds = getattr(forbidden_land, "bounds", None)
        elapsed = time.perf_counter() - roadmap_build_started
        log_print(
            "🗺️ VISIBILITY ROADMAP BUILD COMPLETE: "
            f"elapsed={elapsed:.3f}s, polygons={len(polygons)}, "
            f"coastline_nodes={route_planner.coastline_node_count}, "
            f"open_water_nodes={route_planner.open_water_node_count}, "
            f"static_nodes={static_node_count}, static_edges={static_edge_count}, "
            f"open_water_spacing={route_planner.open_water_spacing:.1f}m, "
            f"effective_clearance={route_planner.effective_clearance:.2f}m, "
            f"land_bounds={land_bounds}"
        )

    explicit_absolute = goal_x is not None or goal_y is not None
    explicit_relative = goal_dx is not None or goal_dy is not None
    if explicit_absolute and (goal_x is None or goal_y is None):
        raise ValueError("--goal-x and --goal-y must be supplied together")
    if explicit_relative and (goal_dx is None or goal_dy is None):
        raise ValueError("--goal-dx and --goal-dy must be supplied together")
    if explicit_absolute and explicit_relative:
        raise ValueError("Absolute and relative goal arguments are mutually exclusive")
    # Fail before goal selection: an ego inside the hull-buffered land can never
    # reach any goal, and the underlying cause must be reported instead of a
    # misleading routing failure.
    if not route_planner.point_is_clear(initial_ego_pos):
        raise ValueError(
            "Initial ego center lies inside the full-resolution hull-buffered "
            f"land geometry (effective clearance "
            f"{route_planner.effective_clearance:.2f} m). Use a scenario whose "
            "ego has open water around it, or lower --land-clearance when the "
            "operational margin is too conservative."
        )
    goal_selection_started = time.perf_counter() if verbose else None
    if explicit_absolute:
        goal_target_pos = np.array([float(goal_x), float(goal_y)], dtype=np.float64)
        goal_dist = float(np.linalg.norm(goal_target_pos - initial_ego_pos))
        goal_source = "explicit_global"
    elif explicit_relative:
        goal_target_pos = initial_ego_pos + np.array([float(goal_dx), float(goal_dy)], dtype=np.float64)
        goal_dist = float(np.linalg.norm(goal_target_pos - initial_ego_pos))
        goal_source = "explicit_relative_world"
    elif goal_mode is not None:
        goal_target_pos, goal_dist, goal_source = select_directional_goal(
            scenario, initial_ego_pos, initial_ego_theta, goal_mode,
            forward_dist=goal_forward_dist, perp_dist=goal_perp_dist,
            opposite_dist=goal_opposite_dist, perp_side=perp_side, planner=route_planner,
            clearance=land_clearance, ego_length=resolved_ego_length,
            ego_width=resolved_ego_width, land_clearance_factor=land_clearance_factor,
        )
    else:
        goal_target_pos, goal_dist, goal_source = select_open_ocean_far_goal(
            scenario, ego_ship, initial_ego_pos, initial_ego_theta,
            min_dist=min_goal_dist, target_dist=target_goal_dist, planner=route_planner,
            clearance=land_clearance, ego_length=resolved_ego_length,
            ego_width=resolved_ego_width, land_clearance_factor=land_clearance_factor,
            verbose=verbose,
        )
    goal_target_pos = np.asarray(goal_target_pos, dtype=np.float64)
    if not route_planner.point_is_clear(goal_target_pos):
        raise ValueError(
            "Goal lies inside the full-resolution hull-buffered land geometry"
        )
    if verbose:
        log_print(
            "🎯 GOAL VALIDATION COMPLETE: "
            f"source={goal_source}, requested_distance={goal_dist:.2f}m, "
            f"goal=({goal_target_pos[0]:.1f}, {goal_target_pos[1]:.1f}), "
            f"selection_elapsed={time.perf_counter() - goal_selection_started:.3f}s, "
            f"point_clear={route_planner.point_is_clear(goal_target_pos)}"
        )
    astar_started = time.perf_counter() if verbose else None
    guidance = _VisibilityRoadmapGuidance.create(
        route_planner,
        initial_ego_pos,
        goal_target_pos,
        allow_unroutable_fallback=False,
    )
    if verbose:
        route = np.asarray(guidance.path, dtype=np.float64)
        route_length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum()) if len(route) > 1 else 0.0
        log_print(
            "🧭 A* ROUTE COMPLETE: "
            f"elapsed={time.perf_counter() - astar_started:.3f}s, "
            f"waypoints={len(route)}, route_length={route_length:.2f}m, "
            f"start_node={route_planner.start_node_id}, "
            f"goal_node={route_planner.goal_node_id}, "
            f"coastline_nodes={route_planner.coastline_node_count}, "
            f"open_water_nodes={route_planner.open_water_node_count}, "
            f"safe_boundary={route_planner.open_water_bounds}, "
            f"potential_iterations={route_planner.potential_iterations}, "
            f"potential_converged={route_planner.potential_converged}, "
            f"potential_field_range=({route_planner.potential_normalization_min}, "
            f"{route_planner.potential_normalization_max}), "
            f"potential_edge_weight={route_planner.potential_edge_weight:.2f}, "
            f"start_clear={route_planner.point_is_clear(initial_ego_pos)}, "
            f"goal_clear={route_planner.point_is_clear(goal_target_pos)}"
        )
        for index, point in enumerate(route):
            log_print(f"   A* waypoint {index:03d}: ({point[0]:.2f}, {point[1]:.2f})")

    if verbose:
        log_print(f"📂 Loading input scenario: '{xml_path}'...")
        log_print(f"🚢 Total Dynamic Vessels: {len(scenario.dynamic_obstacles)} ({len(moving_ships)} active)")
        log_print(f"🎯 Selected Ego Ship ID #{ego_ship.obstacle_id} at Initial Pos: ({initial_ego_pos[0]:.1f}, {initial_ego_pos[1]:.1f})")
        log_print(f"\n🌊 TARGET OPEN OCEAN GOAL LOCATION ASSIGNED:")
        log_print(f"   Absolute Target Pos:    ({goal_target_pos[0]:.1f}m, {goal_target_pos[1]:.1f}m)")
        log_print(f"   Distance to Ego:        {np.hypot(goal_target_pos[0]-initial_ego_pos[0], goal_target_pos[1]-initial_ego_pos[1]):.1f}m (Far Open-Ocean Goal)")
        log_print(
            "   Rollout termination: "
            f"arrival_dist<={arrival_dist:.1f}m, "
            f"max_goal_distance={max_distance_from_goal}, "
            f"max_frames={max_frames if max_frames is not None else 'disabled'}"
        )

    surrounding_states_by_time = {}
    surrounding_state_lists = {}
    for obs in scenario.dynamic_obstacles:
        if obs.obstacle_id == ego_ship.obstacle_id:
            continue
        o_states = [obs.initial_state]
        if hasattr(obs, "prediction") and obs.prediction is not None and getattr(obs.prediction, "trajectory", None) is not None:
            o_states += list(obs.prediction.trajectory.state_list)

        length = float(getattr(obs.obstacle_shape, "length", 120.0)) if hasattr(obs, "obstacle_shape") else 120.0
        width = float(getattr(obs.obstacle_shape, "width", 22.0)) if hasattr(obs, "obstacle_shape") else 22.0

        surrounding_state_lists[obs.obstacle_id] = o_states
        for t_idx, st in enumerate(o_states):
            t_step = getattr(st, 'time_step', t_idx)
            pos = np.array([float(st.position[0]), float(st.position[1])])
            orient = float(getattr(st, 'orientation', 0.0))
            if t_step not in surrounding_states_by_time:
                surrounding_states_by_time[t_step] = {}
            surrounding_states_by_time[t_step][obs.obstacle_id] = (pos, orient, length, width)

    init_st = rollout_start_state
    if observed_history_mode:
        raw_history_states = observed_states
    else:
        raw_history_states = [init_st]

    last_pos = np.array([float(init_st.position[0]), float(init_st.position[1])])
    last_orient = float(getattr(init_st, 'orientation', 0.0))
    curr_time_step = int(getattr(init_st, "time_step", 0)) + 1

    predicted_ego_positions = [last_pos.copy()]
    predicted_ego_orientations = [last_orient]
    scenario_dt = float(getattr(scenario, "dt", 10.0))

    total_static_collisions = 0
    total_dynamic_collisions = 0
    static_collision_events = set()
    dynamic_collision_events = set()
    min_static_clearance = float("inf")
    min_dynamic_clearance = float("inf")
    extrapolated_environment_steps = 0
    static_land_violations = 0
    static_land_replans = 0
    route_progress_corrections = 0
    terminated_on_static_land = False
    reached_true_goal = False
    # Unlimited rollouts must remain in a running state after each generated
    # chunk. The distance-limit reason is assigned only when the actual
    # distance check fires; initializing it here would terminate after the
    # first 15-action chunk.
    termination_reason = "max_frames" if max_frames is not None else "running"

    if max_frames is not None:
        try:
            max_frames = int(max_frames)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("max_frames must be a positive integer or None") from None
        if max_frames <= 0:
            raise ValueError("max_frames must be a positive integer or None")
    if max_distance_from_goal is not None:
        try:
            max_distance_from_goal = float(max_distance_from_goal)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("max_distance_from_goal must be a positive finite number or None") from None
        if not np.isfinite(max_distance_from_goal) or max_distance_from_goal <= 0.0:
            raise ValueError("max_distance_from_goal must be a positive finite number or None")
    try:
        guidance_action_horizon = int(guidance_action_horizon)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("guidance_action_horizon must be a positive integer") from None
    if guidance_action_horizon <= 0:
        raise ValueError("guidance_action_horizon must be a positive integer")
    guidance_policy = globals().get("GUIDANCE_POLICY", {})
    enforce_route_progress = bool(
        guidance_policy.get("enforce_route_progress", False)
        if isinstance(guidance_policy, dict) else False
    )

    with torch.no_grad():
        stage = 1
        while max_frames is None or curr_time_step <= max_frames:
            rem_dist_to_far = float(np.hypot(goal_target_pos[0] - last_pos[0], goal_target_pos[1] - last_pos[1]))
            if (max_distance_from_goal is not None and
                    rem_dist_to_far > max_distance_from_goal):
                termination_reason = "goal_distance_limit"
                if verbose:
                    log_print(
                        f"🛑 STOPPED! Distance to goal grew beyond the limit: "
                        f"{rem_dist_to_far:.1f}m > {max_distance_from_goal:.1f}m "
                        f"at timestep {curr_time_step - 1}."
                    )
                break
            if rem_dist_to_far <= arrival_dist:
                reached_true_goal = True
                termination_reason = "true_goal_reached"
                if verbose:
                    log_print(f"🎯 GOAL REACHED! Ego ship arrived at Far Goal Target within {rem_dist_to_far:.1f}m at timestep {curr_time_step - 1}.")
                break

            anchor_st = raw_history_states[-1]
            anchor_x, anchor_y = float(anchor_st.position[0]), float(anchor_st.position[1])
            anchor_theta = float(getattr(anchor_st, 'orientation', 0.0))

            # A* selects the next route node. The model receives the same
            # bounded local target used by the original trained inference
            # contract, while the route node remains the iteration target.
            previous_replans = guidance.replan_count
            previous_transition_replans = guidance.transition_replan_count
            previous_fallbacks = guidance.unroutable_fallback_count
            try:
                stage_target_pos = guidance.stage_target(
                    np.array([anchor_x, anchor_y]),
                    lookahead_dist=None,
                    vessel_heading=anchor_theta,
                )
            except ValueError:
                terminated_on_static_land = True
                termination_reason = "static_land_unroutable"
                if verbose:
                    log_print(
                        "⛔ ROLLOUT STOPPED: no clearance-safe route remains "
                        f"from=({anchor_x:.1f}, {anchor_y:.1f})"
                    )
                break
            if verbose and guidance.replan_count != previous_replans:
                replanned_route = np.asarray(guidance.path, dtype=np.float64)
                replanned_length = (
                    float(np.linalg.norm(np.diff(replanned_route, axis=0), axis=1).sum())
                    if len(replanned_route) > 1 else 0.0
                )
                log_print(
                    "🔁 A* ROUTE REPLAN: "
                    f"count={guidance.replan_count}, "
                    f"reason={'transition' if guidance.transition_replan_count > previous_transition_replans else 'visibility'}, "
                    f"waypoints={len(replanned_route)}, route_length={replanned_length:.2f}m, "
                    f"from=({anchor_x:.1f}, {anchor_y:.1f})"
                )
            if verbose and guidance.unroutable_fallback_count != previous_fallbacks:
                log_print(
                    "⚠️ A* replan unavailable from generated position; "
                    "using bounded direct goal fallback "
                    f"(count={guidance.unroutable_fallback_count}, "
                    f"replan_failures={guidance.replan_failure_count}, "
                    f"from=({anchor_x:.1f}, {anchor_y:.1f}))"
                )
            target_delta = stage_target_pos - np.array([anchor_x, anchor_y])
            target_distance = float(np.linalg.norm(target_delta))
            model_goal_pos = stage_target_pos.copy()
            if target_distance > 400.0:
                model_goal_pos = np.array([anchor_x, anchor_y]) + target_delta * (400.0 / target_distance)
            if verbose:
                log_print(
                    f"   A* intermediate node selected: "
                    f"({stage_target_pos[0]:.1f}m, {stage_target_pos[1]:.1f}m); "
                    f"model local goal: ({model_goal_pos[0]:.1f}m, {model_goal_pos[1]:.1f}m); "
                    f"target_kind={guidance.last_target_kind}; "
                    f"route_target=({guidance.last_route_target[0]:.1f}m, "
                    f"{guidance.last_route_target[1]:.1f}m)"
                )

            # Preserve the steering-frame behavior of the trained goal model:
            # rotate the observation frame a small amount toward the current
            # roadmap target before encoding the scene and local goal. Adapters
            # whose checkpoint was trained strictly in the observation-anchor
            # frame can disable this optional compatibility behavior.
            target_heading = float(np.arctan2(target_delta[1], target_delta[0]))
            heading_delta = (target_heading - anchor_theta + np.pi) % (2.0 * np.pi) - np.pi
            use_guidance_steering_frame = bool(globals().get(
                "USE_GUIDANCE_STEERING_FRAME", True
            ))
            if not use_guidance_steering_frame:
                steered_theta = anchor_theta
            elif guidance.last_target_kind == "turn_room":
                # A turn-room target is deliberately placed at the next
                # heading increment. Use that heading directly so the model
                # has room to turn instead of retaining the old course.
                steered_theta = target_heading
            elif observed_history_mode or guidance.transition_replan_count:
                # The epoch-71 dataset rotates history, targets, and velocities
                # by the actual observation-anchor heading.  Injecting a
                # roadmap steering angle here changes that checkpoint
                # contract before the model sees the sample. After a rejected
                # transition, also keep the retry in the stable anchor frame.
                steered_theta = anchor_theta
            else:
                steered_theta = anchor_theta + float(np.clip(heading_delta, -0.15, 0.15))

            ego_hist_norm, agents_norm, map_norm, agent_mask, map_mask, map_point_mask, map_lines_phys = _build_scene_tensors(
                scenario, ego_ship.obstacle_id, raw_history_states,
                anchor_x, anchor_y, steered_theta,
                state_normalizer, map_normalizer, device,
            )

            dim_state = ego_hist_norm.shape[-1]
            proprio = torch.cat([
                ego_hist_norm[:, -1, :],
                torch.zeros((1, max(0, config.dim_y - dim_state)), device=device)
            ], dim=-1)[:, :config.dim_y]

            rg_x, rg_y, _, _, _ = transform_to_egocentric(
                model_goal_pos[0], model_goal_pos[1], 0.0, 0.0, 0.0,
                anchor_x, anchor_y, steered_theta
            )
            local_goal_tensor = torch.tensor([[rg_x, rg_y]], device=device, dtype=torch.float32)
            # Keep the local goal representation identical to the trained
            # inference contract: normalize positions and cap the conditioning
            # vector at the model's supported radius.
            goal_norm = normalize_xy(local_goal_tensor, state_normalizer)
            goal_norm = clamp_normalized_goal(goal_norm, max_norm=4.5)

            enc_out = model.fallback_encoder(
                ego_hist_norm, agents_norm, map_norm, agent_mask, map_mask,
                goal=goal_norm, map_point_mask=map_point_mask,
            )
            validate_boundary = globals().get("_validate_model_boundary_tensors")
            if validate_boundary is not None:
                validate_boundary(
                    ego_hist_norm, agents_norm, map_norm,
                    agent_mask, map_mask, map_point_mask,
                    goal_norm, proprio, enc_out,
                )

            gen_actions = model.generate(
                diffusion_sde=diffusion_sde,
                encoder_hidden_states=enc_out.last_hidden_state,
                proprio=proprio,
                attention_mask=enc_out.attention_mask,
                # The configured multistep solver has order two and rejects
                # one-step sampling. Keep low-stage smoke runs valid without
                # changing the checkpoint.
                steps=max(2, int(stages)),
            )
            if hasattr(gen_actions, "shape") and tuple(gen_actions.shape) != (1, 15, 4):
                raise ValueError(
                    "cheap model output shape "
                    f"{tuple(gen_actions.shape)} != (1, 15, 4)"
                )
            if hasattr(gen_actions, "is_floating_point") and gen_actions.is_floating_point():
                if not bool(np.isfinite(gen_actions.detach().cpu().numpy()).all()):
                    raise ValueError("cheap model output contains non-finite values")

            action_mean = state_normalizer.mean[2:6].to(device=device, dtype=gen_actions.dtype)
            action_std = state_normalizer.std[2:6].to(device=device, dtype=gen_actions.dtype)
            action_eps = float(getattr(state_normalizer, "eps", 0.0))
            denormalized_actions = gen_actions * (action_std + action_eps) + action_mean
            if hasattr(denormalized_actions, "detach"):
                denormalized_actions = denormalized_actions.detach().cpu().tolist()[0]
            else:
                denormalized_actions = denormalized_actions.tolist()[0]
            physical_actions = np.asarray(denormalized_actions, dtype=np.float32)

            ego_len = 120.0 if resolved_ego_length is None else resolved_ego_length
            ego_wid = 22.0 if resolved_ego_width is None else resolved_ego_width

            previous_ego_poly = get_ship_polygon(
                last_pos[0], last_pos[1], last_orient, length=ego_len, width=ego_wid
            )
            stage_start_time = curr_time_step
            # Receding-horizon control: do not commit the complete 15-step
            # prediction before checking the route again. A short slice keeps
            # model drift bounded and lets heading/turn-room guidance update.
            for t_step in range(min(
                    15, physical_actions.shape[0], guidance_action_horizon)):
                if max_frames is not None and curr_time_step > max_frames:
                    break
                next_state = _propagate_ego_state(
                    raw_history_states[-1], physical_actions[t_step],
                    scenario_dt, curr_time_step,
                    velocity_frame_heading=steered_theta,
                    use_predicted_relative_heading=bool(globals().get(
                        "USE_PREDICTED_RELATIVE_HEADING", False
                    )),
                )
                previous_state = raw_history_states[-1]
                previous_position = np.asarray(previous_state.position, dtype=np.float64)
                if legacy_rollout_mode:
                    vx_step, vy_step = physical_actions[t_step, 0], physical_actions[t_step, 1]
                    world_dx, world_dy = transform_to_world(
                        vx_step * scenario_dt, vy_step * scenario_dt, steered_theta
                    )
                    proposed_position = previous_position + np.array([world_dx, world_dy])
                    next_state = _make_state(
                        proposed_position, steered_theta,
                        float(np.hypot(vx_step, vy_step)), 0.0, 0.0, curr_time_step
                    )
                else:
                    proposed_position = np.asarray(next_state.position, dtype=np.float64)
                if enforce_route_progress and guidance.last_route_target is not None:
                    corrected_position, corrected = _enforce_route_progress(
                        previous_position,
                        proposed_position,
                        guidance.last_route_target,
                    )
                    if corrected:
                        route_progress_corrections += 1
                        corrected_velocity_world = (
                            corrected_position - previous_position
                        ) / max(scenario_dt, 1e-9)
                        corrected_theta = float(getattr(next_state, "orientation", last_orient))
                        c_theta, s_theta = np.cos(corrected_theta), np.sin(corrected_theta)
                        corrected_body = np.array([
                            c_theta * corrected_velocity_world[0] + s_theta * corrected_velocity_world[1],
                            -s_theta * corrected_velocity_world[0] + c_theta * corrected_velocity_world[1],
                        ])
                        next_state = _make_state(
                            corrected_position,
                            corrected_theta,
                            corrected_body[0],
                            corrected_body[1],
                            float(getattr(next_state, "yaw_rate", 0.0)),
                            curr_time_step,
                            template=next_state,
                        )
                        proposed_position = corrected_position
                if not route_planner.transition_is_clear(
                    previous_position, proposed_position
                ):
                    # Never publish or reward a generated centreline segment that
                    # intersects the same full-resolution, hull-buffered land used
                    # by the reward stack. Reject it before appending any state.
                    static_land_violations += 1
                    static_land_replans += 1
                    guidance.unsafe_transition_count += 1
                    replanned = guidance.replan_from(
                        previous_position, reason="unsafe_transition"
                    )
                    if verbose:
                        log_print(
                            "⛔ STATIC-LAND TRANSITION REJECTED: "
                            f"from=({previous_position[0]:.1f}, {previous_position[1]:.1f}) "
                            f"to=({proposed_position[0]:.1f}, {proposed_position[1]:.1f}); "
                            f"replan={'ok' if replanned is not None else 'failed'}"
                        )
                    if replanned is None:
                        terminated_on_static_land = True
                        termination_reason = "static_land_unroutable"
                    break
                last_pos = proposed_position.copy()
                last_orient = float(getattr(next_state, "orientation", last_orient))

                predicted_ego_positions.append(last_pos.copy())
                predicted_ego_orientations.append(last_orient)

                ego_poly = get_ship_polygon(last_pos[0], last_pos[1], last_orient, length=ego_len, width=ego_wid)
                t_dyn_states = {}
                for obs_id, states in surrounding_state_lists.items():
                    dyn_state, extrapolated = _state_at_time(
                        states, curr_time_step, after_horizon=environment_after_horizon
                    )
                    if extrapolated:
                        extrapolated_environment_steps += 1
                    if dyn_state is None:
                        continue
                    pos = np.asarray(dyn_state.position, dtype=float)
                    t_dyn_states[obs_id] = (
                        pos,
                        float(getattr(dyn_state, "orientation", 0.0)),
                        float(getattr(next((o.obstacle_shape for o in scenario.dynamic_obstacles if o.obstacle_id == obs_id), None), "length", 120.0)),
                        float(getattr(next((o.obstacle_shape for o in scenario.dynamic_obstacles if o.obstacle_id == obs_id), None), "width", 22.0)),
                    )
                static_ids, dynamic_ids, static_clearance, dynamic_clearance = collision_details_at_step(
                    ego_poly, previous_ego_poly, scenario.static_obstacles, t_dyn_states, ego_ship.obstacle_id
                )
                total_static_collisions += len(static_ids)
                total_dynamic_collisions += len(dynamic_ids)
                static_collision_events.update(static_ids)
                dynamic_collision_events.update(dynamic_ids)
                min_static_clearance = min(min_static_clearance, static_clearance)
                min_dynamic_clearance = min(min_dynamic_clearance, dynamic_clearance)
                raw_history_states.append(next_state)
                previous_ego_poly = ego_poly
                guidance.commit_safe_position(last_pos)
                curr_time_step += 1
                if (max_distance_from_goal is not None and
                        np.linalg.norm(goal_target_pos - last_pos) > max_distance_from_goal):
                    termination_reason = "goal_distance_limit"
                    break
                if np.linalg.norm(goal_target_pos - last_pos) <= arrival_dist:
                    break
                # Recondition when the model reaches the current A* node
                # within the waypoint tolerance, or after passing it. The
                # next stage then advances to the next retained roadmap node.
                target_vector = stage_target_pos - np.array([anchor_x, anchor_y])
                target_error = float(np.linalg.norm(stage_target_pos - last_pos))
                if (target_error <= guidance.waypoint_tolerance or
                        np.dot(stage_target_pos - last_pos, target_vector) <= 0.0):
                    break

            if termination_reason == "goal_distance_limit":
                break
            if terminated_on_static_land:
                break

            if verbose:
                rem_d = float(np.hypot(goal_target_pos[0] - last_pos[0], goal_target_pos[1] - last_pos[1]))
                generated_end = int(getattr(raw_history_states[-1], "time_step", stage_start_time))
                log_print(f"   ✓ Stage {stage:02d} predicted (timesteps {stage_start_time}-{generated_end}) | Current Pos: ({last_pos[0]:.1f}m, {last_pos[1]:.1f}m) | Distance to Goal: {rem_d:.1f}m")

            stage += 1

    if termination_reason == "running":
        termination_reason = "inference_stopped"

    final_pos = predicted_ego_positions[-1]
    final_goal_dist = float(np.hypot(goal_target_pos[0] - final_pos[0], goal_target_pos[1] - final_pos[1]))
    n_static_obstacles = len(getattr(scenario, 'static_obstacles', []))

    if output_path:
        ego_shape = ego_ship.obstacle_shape
        if not hasattr(ego_shape, 'length') or getattr(ego_shape, 'length', 0.0) <= 1.0:
            ego_shape = Rectangle(length=120.0, width=22.0)
        if observed_history_mode and len(raw_history_states) > 1:
            # With a real observed history, retain frames 1..14 in the
            # reconstructed scenario so the prediction trajectory starts at
            # time 1 and remains contiguous with the original initial state.
            pred_states = raw_history_states[1:]
        else:
            pred_states = raw_history_states[1:]
        pred_prediction = None
        if pred_states:
            pred_initial_time = int(getattr(pred_states[0], "time_step", 1))
            pred_trajectory = Trajectory(initial_time_step=pred_initial_time, state_list=pred_states)
            pred_prediction = TrajectoryPrediction(trajectory=pred_trajectory, shape=ego_shape)
        predicted_ego_ship = DynamicObstacle(
            obstacle_id=ego_ship.obstacle_id, obstacle_type=ego_ship.obstacle_type,
            obstacle_shape=ego_shape, initial_state=raw_history_states[0], prediction=pred_prediction
        )
        scenario.remove_obstacle(ego_ship)
        scenario.add_objects(predicted_ego_ship)

        if extend_surrounding and pred_states:
            final_time_step = int(getattr(pred_states[-1], "time_step", len(pred_states)))
            for obstacle in list(scenario.dynamic_obstacles):
                if obstacle.obstacle_id == ego_ship.obstacle_id:
                    continue
                source_states = surrounding_state_lists.get(obstacle.obstacle_id, [obstacle.initial_state])
                extended = []
                for t in range(0, final_time_step + 1):
                    source, extrapolated = _state_at_time(
                        source_states, t, after_horizon=environment_after_horizon
                    )
                    if source is None:
                        continue
                    if int(getattr(source, "time_step", t)) == t:
                        extended.append(source)
                    else:
                        u, v, theta, yaw_rate, pos = _state_values(source)
                        extended.append(_make_state(
                            pos, theta, u, v, yaw_rate, t, template=source
                        ))
                if len(extended) < 2:
                    continue
                env_shape = obstacle.obstacle_shape
                env_prediction = TrajectoryPrediction(
                    trajectory=Trajectory(initial_time_step=1, state_list=extended[1:]),
                    shape=env_shape,
                )
                replacement = DynamicObstacle(
                    obstacle_id=obstacle.obstacle_id,
                    obstacle_type=obstacle.obstacle_type,
                    obstacle_shape=env_shape,
                    initial_state=extended[0],
                    prediction=env_prediction,
                )
                scenario.remove_obstacle(obstacle)
                scenario.add_objects(replacement)

        # Attach PlanningProblemSet with assigned Goal Region containing goal_target_pos
        final_time_step = max(1, len(pred_states))
        p_init = State(position=initial_ego_pos, orientation=initial_ego_theta, velocity=0.0, time_step=0)
        p_g = State(
            position=Rectangle(length=30.0, width=30.0, center=goal_target_pos),
            time_step=Interval(1, final_time_step)
        )
        goal_region = GoalRegion([p_g])
        planning_prob = PlanningProblem(planning_problem_id=ego_ship.obstacle_id, initial_state=p_init, goal_region=goal_region)
        planning_problem_set = PlanningProblemSet()
        planning_problem_set.add_planning_problem(planning_prob)

        CommonOceanFileWriter(scenario, planning_problem_set, author="Marine Diffusion Planner", source="DpVlaModel").write_to_file(output_path, OverwriteExistingFile.ALWAYS)
        _write_roadmap_metadata(output_path, guidance)

    return {
        "xml_path": xml_path,
        "n_static_obstacles": n_static_obstacles,
        "final_goal_dist": final_goal_dist,
        "goal_source": goal_source,
        "goal_target_pos": goal_target_pos.tolist(),
        "static_collisions": len(static_collision_events),
        "dynamic_collisions": len(dynamic_collision_events),
        "total_collisions": len(static_collision_events) + len(dynamic_collision_events),
        "static_collision_timesteps": total_static_collisions,
        "dynamic_collision_timesteps": total_dynamic_collisions,
        "min_static_clearance_m": None if not np.isfinite(min_static_clearance) else min_static_clearance,
        "min_dynamic_clearance_m": None if not np.isfinite(min_dynamic_clearance) else min_dynamic_clearance,
        "environment_extrapolated_steps": extrapolated_environment_steps,
        "ego_length_m": None if resolved_ego_length is None else float(resolved_ego_length),
        "ego_width_m": None if resolved_ego_width is None else float(resolved_ego_width),
        "land_clearance_factor": float(land_clearance_factor),
        "land_margin_m": float(land_clearance),
        "land_centerline_buffer_m": route_planner.centerline_buffer,
        "static_land_violations": static_land_violations,
        "static_land_violation_count": static_land_violations,
        "unsafe_transitions_rejected": static_land_violations,
        "unsafe_transition_count": guidance.unsafe_transition_count,
        "route_progress_corrections": route_progress_corrections,
        "static_land_replans": static_land_replans,
        "roadmap_replans": guidance.replan_count,
        "replan_count": guidance.replan_count,
        "roadmap_replan_failures": guidance.replan_failure_count,
        "unroutable_route_fallbacks": guidance.unroutable_fallback_count,
        "transition_replans": guidance.transition_replan_count,
        "terminated_on_static_land": terminated_on_static_land,
        "last_safe_position": guidance.last_safe_position.tolist(),
        "roadmap_path": guidance.planned_path if guidance.planned_path is not None else guidance.path,
        "predicted_steps": len(predicted_ego_positions) - 1,
        "reached_true_goal": reached_true_goal,
        "termination_reason": termination_reason,
        "terminated_on_goal_distance_limit": termination_reason == "goal_distance_limit",
    }


def main():
    parser = argparse.ArgumentParser(description="Goal-Conditioned Ego Ship Trajectory Predictor")
    parser.add_argument("--xml", type=str, default=None, help="Input CommonOcean XML scenario file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument(
        "--use-ema", action="store_true",
        help="Load the checkpoint's EMA shadow weights instead of ordinary model weights",
    )
    parser.add_argument("--scenario-dir", type=str, default="downloaded_scenarios", help="Directory of XML scenarios")
    parser.add_argument("--goal-x", type=float, default=None, help="Target goal X coordinate in global world space (meters)")
    parser.add_argument("--goal-y", type=float, default=None, help="Target goal Y coordinate in global world space (meters)")
    parser.add_argument("--goal-dx", type=float, default=None, help="Target goal relative offset X from Ego initial position (meters)")
    parser.add_argument("--goal-dy", type=float, default=None, help="Target goal relative offset Y from Ego initial position (meters)")
    parser.add_argument("--goal-mode", choices=["forward", "perp", "opposite"], default=None)
    parser.add_argument("--stages", type=int, default=6)
    parser.add_argument("--perp-side", choices=["left", "right"], default="right")
    parser.add_argument("--goal-forward-dist", type=float, default=10000.0)
    parser.add_argument("--goal-perp-dist", type=float, default=10000.0)
    parser.add_argument("--goal-opposite-dist", type=float, default=3000.0)
    parser.add_argument("--ego-id", type=int, default=None)
    parser.add_argument("--random-ego", action="store_true")
    parser.add_argument(
        "--guidance-action-horizon", type=int, default=5,
        help="Number of generated action frames committed before A* guidance is refreshed (default: 5)",
    )
    parser.add_argument("--extend-surrounding", action="store_true", default=True)
    parser.add_argument("--environment-after-horizon", choices=["hold_last", "inactive"], default="hold_last")
    parser.add_argument("--ego-length", type=float, default=None, help="Optional ego hull length override in meters")
    parser.add_argument("--ego-width", type=float, default=None, help="Optional ego hull width override in meters")
    parser.add_argument("--land-clearance", type=float, default=70.0, help="Legacy centerline clearance when no hull dimensions are available")
    parser.add_argument("--land-clearance-factor", type=float, default=4.0, help="Length multiplier for the hull-aware centerline buffer")
    parser.add_argument("--min-goal-dist", type=float, default=6000.0, help="Strict minimum automatic-goal distance; selected goals must be farther (meters)")
    parser.add_argument("--target-goal-dist", type=float, default=8000.0, help="Preferred automatic-goal distance (meters)")
    parser.add_argument(
        "--max-frames", type=int, default=DEFAULT_MAX_FRAMES,
        help=f"Maximum frame barrier cap (default: {DEFAULT_MAX_FRAMES})",
    )
    parser.add_argument(
        "--no-frame-limit", action="store_true",
        help="Run without a frame cap; use --max-goal-distance as the safety stop",
    )
    parser.add_argument(
        "--max-goal-distance", type=float, default=None,
        help="Stop if the current distance from the goal exceeds this value (meters)",
    )
    parser.add_argument("--arrival-dist", type=float, default=500.0, help="Goal arrival threshold distance in meters (default: 500.0m)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default="predicted_scenario_goal.xml", help="Output XML scenario filename")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    xml_path = args.xml
    if not xml_path or not os.path.exists(xml_path):
        xml_candidates = sorted(glob.glob(os.path.join(args.scenario_dir, "*.xml")))
        if not xml_candidates:
            log_print(f"❌ Error: No XML files found in '{args.scenario_dir}'")
            return
        xml_path = random.choice(xml_candidates)

    res = run_inference_engine(
        xml_path, checkpoint_path=args.checkpoint,
        max_frames=None if args.no_frame_limit else args.max_frames,
        max_distance_from_goal=args.max_goal_distance,
        arrival_dist=args.arrival_dist, min_goal_dist=args.min_goal_dist,
        target_goal_dist=args.target_goal_dist, output_path=args.output, verbose=True,
        goal_x=args.goal_x, goal_y=args.goal_y, goal_dx=args.goal_dx, goal_dy=args.goal_dy,
        goal_mode=args.goal_mode, perp_side=args.perp_side,
        goal_forward_dist=args.goal_forward_dist, goal_perp_dist=args.goal_perp_dist,
         goal_opposite_dist=args.goal_opposite_dist, ego_id=args.ego_id,
         random_ego=args.random_ego, stages=args.stages,
         guidance_action_horizon=args.guidance_action_horizon,
        environment_after_horizon=args.environment_after_horizon,
        extend_surrounding=args.extend_surrounding,
        ego_length=args.ego_length, ego_width=args.ego_width,
         land_clearance=args.land_clearance,
         land_clearance_factor=args.land_clearance_factor,
         allow_legacy_checkpoint=False,
         use_ema=args.use_ema,
    )
    if res:
        log_print(
            f"🎉 SUCCESS! Trajectory predicted: "
            f"final_goal_dist={res['final_goal_dist']:.1f}m, "
            f"steps={res['predicted_steps']}, "
            f"total_collisions={res['total_collisions']}, "
            f"route_progress_corrections={res['route_progress_corrections']}, "
            f"termination={res['termination_reason']}"
        )
        log_print(f"📄 Generated XML: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
