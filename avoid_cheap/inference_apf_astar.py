#!/usr/bin/env python3
"""APF/A* roadmap-guided inference for the avoid_cheap force-free 7D checkpoint.

This adapter uses this package's visibility-roadmap, A*, transition-rejection,
collision-accounting, and XML-writing engine while supplying the epoch-71
7-channel scene representation and local model implementation.

Usage from the directory containing ``avoid_cheap/``:
    python -m avoid_cheap.inference_apf_astar \\
        --xml downloaded_scenarios/scenario_015161.xml

    # With explicit goal:
    python -m avoid_cheap.inference_apf_astar \\
        --xml scenario.xml --goal-x 10000 --goal-y 5000

    # Override defaults:
    python -m avoid_cheap.inference_apf_astar \\
        --xml scenario.xml --land-clearance 100 --guidance-action-horizon 3
"""

import sys
from pathlib import Path
import numpy as np
import torch

AVOID_CHEAP_DIR = str(Path(__file__).resolve().parent)
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(AVOID_CHEAP_DIR).parent))
    __package__ = "avoid_cheap"

from .model import DpVlaConfig, DpVlaModel, DiffusionSDE, NoiseScheduleVP, TimeSampler
from .utils import ZScoreNormalizer
from .checkpoint_contract import validate_checkpoint


# Guidance policy tuned for the avoid_cheap 7D model.
# Shorter horizons and tighter turn angles suit the lighter feature contract.
APF_ASTAR_GUIDANCE_POLICY = {
    # Keep the current A* waypoint as the active intermediate goal.  The
    # local guidance implementation searches ahead for the farthest visible
    # route node, so a positive lookahead can bypass intervening A* nodes when
    # the final goal is directly visible.  Zero means stage_target() may use
    # only the current retained waypoint, then advance after reaching/passing
    # it.  The model still receives its separate 400 m bounded local target.
    "route_lookahead_distance": 1250.0,
    # The cheap checkpoint must receive the actual next A* waypoint. The
    # temporary turn-room target can alternate sides between
    # reconditions and make this model walk away from the retained route.
    "use_turn_room": False,
    # A sampled action that moves behind the current A* node is projected onto
    # the forward route ray. This prevents closed-loop oscillation without
    # changing the checkpoint, tensor contract, or waypoint ordering.
    "enforce_route_progress": True,
    "turn_angle_threshold": 0.8,
    "turn_heading_step": 0.6,
    "turn_room_distance": 750.0,
    "action_horizon": 5,
}
MAX_FRAMES = 20000


def _load_roadmap_inference():
    """Return the package-local roadmap engine."""
    from . import roadmap_inference

    return roadmap_inference


# ---------------------------------------------------------------------------
# 7D force-free scene tensor construction (mirrors the standalone inference.py)
# ---------------------------------------------------------------------------

def _state_values(state):
    position = np.asarray(state.position, dtype=np.float64)
    return (
        float(getattr(state, "velocity", 0.0)),
        float(getattr(state, "velocity_y", 0.0)),
        float(getattr(state, "orientation", 0.0)),
        float(getattr(state, "yaw_rate", 0.0)),
        position,
    )


def _state_time_step(state, fallback):
    """Read the scenario timestamp, matching preparedataset.py."""
    value = getattr(state, "time_step", fallback)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid state.time_step={value!r}") from exc


def _ordered_states(obstacle):
    """Return one state per timestamp in the same order as training."""
    if obstacle is None or not hasattr(obstacle, "initial_state"):
        return []
    states = [obstacle.initial_state]
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None) if prediction is not None else None
    if trajectory is not None:
        states.extend(list(getattr(trajectory, "state_list", [])))
    by_time = {}
    for fallback, state in enumerate(states):
        by_time.setdefault(_state_time_step(state, fallback), state)
    return [by_time[t] for t in sorted(by_time)]


def _state_lookup(states):
    return {_state_time_step(state, i): state for i, state in enumerate(states)}


def _is_anchored_vessel(obstacle):
    obstacle_type = getattr(obstacle, "obstacle_type", None)
    type_name = getattr(obstacle_type, "name", obstacle_type)
    return str(type_name).upper() == "ANCHOREDVESSEL"


def _make_state(position, orientation, velocity, velocity_y, yaw_rate, time_step, template=None):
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
        values = {k: v for k, v in values.items() if k in used_attributes}
    try:
        from commonroad.scenario.state import CustomState as State
        return State(**values)
    except TypeError:
        values.pop("velocity_y", None)
        values.pop("yaw_rate", None)
        from commonroad.scenario.state import CustomState as State
        return State(**values)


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


def _close_polygon_vertices(vertices):
    values = np.asarray(vertices, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    values = values[:, :2]
    values = values[np.isfinite(values).all(axis=1)]
    if len(values) == 0:
        return values.reshape(0, 2)
    if len(values) > 1 and np.linalg.norm(values[0] - values[-1]) > 1e-6:
        values = np.vstack([values, values[0]])
    return values


def _shape_polygon_parts(shape):
    """Extract the same closed polygon components used by the dataset."""
    if shape is None:
        return []
    geometry = getattr(shape, "shapely_object", None)
    if geometry is None:
        geometry = shape
    if hasattr(geometry, "exterior"):
        values = _close_polygon_vertices(np.asarray(geometry.exterior.coords))
        return [values] if len(values) else []
    parts = []
    for component in getattr(geometry, "geoms", ()) or ():
        if hasattr(component, "exterior"):
            values = _close_polygon_vertices(np.asarray(component.exterior.coords))
            if len(values):
                parts.append(values)
    if parts:
        return parts
    values = _close_polygon_vertices(_extract_shape_vertices(shape))
    return [values] if len(values) else []


def _resample_closed_polygon(vertices, n_points=20):
    """Use the training polygon endpoint and arc-length convention exactly."""
    values = _close_polygon_vertices(vertices)
    if len(values) == 0:
        return np.zeros((n_points, 2), dtype=np.float32), np.ones((n_points,), dtype=bool)
    if len(values) <= n_points:
        out = np.zeros((n_points, 2), dtype=np.float32)
        point_mask = np.ones((n_points,), dtype=bool)
        out[:len(values)] = values
        point_mask[:len(values)] = False
        return out, point_mask
    segment_lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if not np.isfinite(total) or total <= 1e-9:
        out = np.zeros((n_points, 2), dtype=np.float32)
        out[:] = values[0]
        return out, np.zeros((n_points,), dtype=bool)
    distances = np.linspace(0.0, total, n_points, endpoint=False)
    result = np.zeros((n_points, 2), dtype=np.float32)
    for i, distance in enumerate(distances):
        segment = min(
            max(int(np.searchsorted(cumulative, distance, side="right") - 1), 0),
            len(segment_lengths) - 1,
        )
        fraction = (distance - cumulative[segment]) / max(segment_lengths[segment], 1e-9)
        result[i] = values[segment] + fraction * (values[segment + 1] - values[segment])
    return result, np.zeros((n_points,), dtype=bool)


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


def _shape_dims(obstacle, default=(120.0, 22.0)):
    shape = getattr(obstacle, "obstacle_shape", None)
    return float(getattr(shape, "length", default[0])), float(getattr(shape, "width", default[1]))


def _transform_to_egocentric(x, y, vx, vy, theta, ego_x, ego_y, ego_theta):
    dx = x - ego_x
    dy = y - ego_y
    c, s = np.cos(-ego_theta), np.sin(-ego_theta)
    return (
        c * dx - s * dy,
        s * dx + c * dy,
        c * vx - s * vy,
        s * vx + c * vy,
        (theta - ego_theta + np.pi) % (2 * np.pi) - np.pi,
    )


def _build_scene_tensors(
    scenario, ego_id, history_states, anchor_x, anchor_y, anchor_theta,
    state_normalizer, map_normalizer, device,
    max_agents=10, max_polylines=20, obs_frames=15, map_points=20,
):
    """Build the 7D force-free context tensors for the avoid_cheap APF/A* adapter."""
    if not history_states:
        raise ValueError("history_states must contain at least one ego state")
    # The local rollout keeps every committed state so it can write the final
    # trajectory.  The checkpoint, however, was trained on exactly the most
    # recent 15 observations.  Restrict all history-dependent tensors to that
    # same window, not only the ego tensor.  Otherwise the agent loop indexes
    # past the fixed [10, 15, 7] contract after the first rollout chunk.
    history_states = list(history_states[-obs_frames:])
    if len(history_states) < obs_frames:
        history_states = [history_states[0]] * (obs_frames - len(history_states)) + history_states

    agents = np.zeros((max_agents, obs_frames, 7), dtype=np.float32)
    agent_mask = np.ones((max_agents,), dtype=bool)
    history_times = [_state_time_step(state, i) for i, state in enumerate(history_states)]
    agent_candidates = []
    for obs in getattr(scenario, "dynamic_obstacles", []):
        if obs.obstacle_id == ego_id:
            continue
        states = _ordered_states(obs)
        state_by_time = _state_lookup(states)
        current = state_by_time.get(history_times[-1])
        # This is deliberately the dataset's inclusion rule.  Do not hold a
        # stale state through a missing history frame or reorder by XML order.
        if not any(time_step in state_by_time for time_step in history_times):
            continue
        if current is None:
            continue
        position = np.asarray(current.position, dtype=np.float64)
        distance = float(np.linalg.norm(position[:2] - np.asarray([anchor_x, anchor_y])))
        agent_candidates.append((distance, int(obs.obstacle_id), obs, state_by_time))
    agent_candidates.sort(key=lambda item: (item[0], item[1]))

    for agent_idx, (_, _, _, state_by_time) in enumerate(agent_candidates[:max_agents]):
        agent_mask[agent_idx] = False
        for frame_idx, time_step in enumerate(history_times):
            st = state_by_time.get(time_step)
            if st is None:
                continue
            u, v, theta, yaw_rate, pos = _state_values(st)
            vx = u * np.cos(theta) - v * np.sin(theta)
            vy = u * np.sin(theta) + v * np.cos(theta)
            rx, ry, rvx, rvy, rtheta = _transform_to_egocentric(
                pos[0], pos[1], vx, vy, theta, anchor_x, anchor_y, anchor_theta
            )
            beta = (np.arctan2(vy, vx) - theta + np.pi) % (2.0 * np.pi) - np.pi
            agents[agent_idx, frame_idx] = [rx, ry, rvx, rvy, rtheta, yaw_rate, beta]

    maps = np.zeros((max_polylines, map_points, 2), dtype=np.float32)
    map_mask = np.ones((max_polylines,), dtype=bool)
    point_mask = np.ones((max_polylines, map_points), dtype=bool)
    map_candidates = []
    for obstacle in getattr(scenario, "static_obstacles", []):
        shape = getattr(obstacle, "obstacle_shape", None)
        for part_idx, closed in enumerate(_shape_polygon_parts(shape)):
            distance = float(np.min(np.linalg.norm(
                closed - np.asarray([anchor_x, anchor_y]), axis=1
            )))
            sampled, sampled_mask = _resample_closed_polygon(closed, n_points=map_points)
            map_candidates.append((
                distance, int(getattr(obstacle, "obstacle_id", 0)), part_idx,
                sampled, sampled_mask,
            ))
    map_candidates.sort(key=lambda item: (item[0], item[1]))

    for map_idx, (_, _, _, sampled, sampled_mask) in enumerate(map_candidates[:max_polylines]):
        for p_idx, point in enumerate(sampled):
            rx, ry = _transform_to_egocentric(
                point[0], point[1], 0.0, 0.0, 0.0, anchor_x, anchor_y, anchor_theta
            )[:2]
            maps[map_idx, p_idx] = [rx, ry]
        map_mask[map_idx] = False
        point_mask[map_idx] = sampled_mask

    ego_features = []
    for idx, st in enumerate(history_states):
        u, v, theta, yaw_rate, pos = _state_values(st)
        vx = u * np.cos(theta) - v * np.sin(theta)
        vy = u * np.sin(theta) + v * np.cos(theta)
        rx, ry, rvx, rvy, rtheta = _transform_to_egocentric(
            pos[0], pos[1], vx, vy, theta, anchor_x, anchor_y, anchor_theta
        )
        beta = (np.arctan2(vy, vx) - theta + np.pi) % (2.0 * np.pi) - np.pi
        ego_features.append([rx, ry, rvx, rvy, rtheta, yaw_rate, beta])

    ego = torch.tensor(ego_features, dtype=torch.float32, device=device).unsqueeze(0)
    agents_t = torch.tensor(agents.tolist(), dtype=torch.float32, device=device).unsqueeze(0)
    maps_t = torch.tensor(maps.tolist(), dtype=torch.float32, device=device).unsqueeze(0)
    agent_mask_t = torch.tensor(agent_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    map_mask_t = torch.tensor(map_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)
    point_mask_t = torch.tensor(point_mask.tolist(), dtype=torch.bool, device=device).unsqueeze(0)

    return (
        state_normalizer.normalize(ego),
        state_normalizer.normalize(agents_t),
        map_normalizer.normalize(maps_t),
        agent_mask_t,
        map_mask_t,
        point_mask_t,
        maps_t,
    )


def _validate_model_boundary_tensors(
    ego_norm, agents_norm, map_norm, agent_mask, map_mask, map_point_mask,
    goal_norm, proprio, encoder_output,
):
    """Fail fast when the adapter sends a tensor outside the checkpoint contract."""
    expected = {
        "ego_norm": ((1, 15, 7), ego_norm),
        "agents_norm": ((1, 10, 15, 7), agents_norm),
        "map_norm": ((1, 20, 20, 2), map_norm),
        "agent_mask": ((1, 10), agent_mask),
        "map_mask": ((1, 20), map_mask),
        "map_point_mask": ((1, 20, 20), map_point_mask),
        "goal_norm": ((1, 2), goal_norm),
        "proprio": ((1, 12), proprio),
        # 15 ego tokens + 10*4 agent tokens + 20*4 map tokens.
        "encoder_hidden_states": ((1, 135, 512), encoder_output.last_hidden_state),
        "attention_mask": ((1, 135), encoder_output.attention_mask),
    }
    for name, (shape, tensor) in expected.items():
        if tuple(tensor.shape) != shape:
            raise ValueError(f"cheap model boundary {name} shape {tuple(tensor.shape)} != {shape}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"cheap model boundary {name} contains non-finite values")
    if encoder_output.attention_mask.dtype != torch.bool:
        raise ValueError("cheap model boundary attention_mask must be bool")
    if agent_mask.dtype != torch.bool or map_mask.dtype != torch.bool or map_point_mask.dtype != torch.bool:
        raise ValueError("cheap model boundary padding masks must be bool")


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


# ---------------------------------------------------------------------------
# Runtime configuration for the package-local roadmap engine
# ---------------------------------------------------------------------------

def configure_apf_astar_runtime():
    """Install the epoch-71 model and feature contract into the local engine."""
    _current = _load_roadmap_inference()

    # The avoid_cheap HighCapacityVectorSceneEncoder already accepts map_point_mask
    # as a keyword argument – no patching needed.

    # Install the 7D model classes and normalizer into both module globals
    # and the run_inference_engine function namespace.
    _current.DpVlaConfig = DpVlaConfig
    _current.DpVlaModel = DpVlaModel
    _current.DiffusionSDE = DiffusionSDE
    _current.NoiseScheduleVP = NoiseScheduleVP
    _current.TimeSampler = TimeSampler
    _current.ZScoreNormalizer = ZScoreNormalizer
    _current._build_scene_tensors = _build_scene_tensors
    _current._validate_model_boundary_tensors = _validate_model_boundary_tensors

    for ns in (_current.run_inference_engine.__globals__, globals()):
        ns["DpVlaConfig"] = DpVlaConfig
        ns["DpVlaModel"] = DpVlaModel
        ns["DiffusionSDE"] = DiffusionSDE
        ns["NoiseScheduleVP"] = NoiseScheduleVP
        ns["TimeSampler"] = TimeSampler
        ns["ZScoreNormalizer"] = ZScoreNormalizer
        ns["_build_scene_tensors"] = _build_scene_tensors
        ns["_validate_model_boundary_tensors"] = _validate_model_boundary_tensors

    # Keep checkpoint validation explicitly bound to this package.
    _current.validate_checkpoint = validate_checkpoint
    for ns in (_current.run_inference_engine.__globals__,):
        ns["validate_checkpoint"] = validate_checkpoint

    # Read the checkpoint-compatible 15 observed frames instead of deriving a
    # synthetic state-zero history from an existing planning problem.
    _current.OBSERVED_HISTORY_MODE = True
    _current.run_inference_engine.__globals__["OBSERVED_HISTORY_MODE"] = True
    # Reuse that history while retaining the cheap checkpoint's normal
    # closed-loop anchor-frame velocity, heading, and yaw propagation.
    _current.LEGACY_ROLLOUT_MODE = False
    _current.run_inference_engine.__globals__["LEGACY_ROLLOUT_MODE"] = False

    # Keep scene, local-goal, and velocity integration in the observed anchor
    # frame. The cheap checkpoint was trained with that frame fixed, so rotating
    # only the conditioning frame toward a route corner changes its contract.
    _current.USE_GUIDANCE_STEERING_FRAME = False
    _current.run_inference_engine.__globals__["USE_GUIDANCE_STEERING_FRAME"] = False
    # Epoch-71 targets are future state channels [vx_anchor, vy_anchor,
    # relative_heading, yaw_rate].  The third channel is a fixed-anchor
    # heading state, not an increment to integrate over dt.
    _current.USE_PREDICTED_RELATIVE_HEADING = True
    _current.run_inference_engine.__globals__["USE_PREDICTED_RELATIVE_HEADING"] = True

    # Apply the guidance policy for this adapter.
    _current.GUIDANCE_POLICY = dict(APF_ASTAR_GUIDANCE_POLICY)
    _current.run_inference_engine.__globals__["GUIDANCE_POLICY"] = dict(
        APF_ASTAR_GUIDANCE_POLICY
    )

    # Point the engine at package-local checkpoint directories when no explicit
    # path is given. Prefer the latest RL post-trained epoch over pretraining.
    def _find_avoid_cheap_checkpoint(*_dirs):
        import glob as _glob, re as _re, os as _os
        results = []
        for priority, name in enumerate((
            "weights",
            "weights_avoid_cheap",
            "weights_avoid_cheap_rl",
        )):
            weights_dir = _os.path.join(AVOID_CHEAP_DIR, name)
            for path in _glob.glob(_os.path.join(weights_dir, "checkpoint_epoch_*.pt")):
                match = _re.search(r"checkpoint_epoch_(\d+)\.pt$", _os.path.basename(path))
                if match:
                    results.append((priority, int(match.group(1)), path))
        return max(results, key=lambda item: (item[0], item[1], item[2]))[2] if results else None

    _current._latest_epoch_checkpoint = _find_avoid_cheap_checkpoint
    _current.run_inference_engine.__globals__["_latest_epoch_checkpoint"] = _find_avoid_cheap_checkpoint

    # Normalizers with 7D config (matching avoid_cheap training).
    state_mean = [0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0]
    state_std  = [100.0, 100.0, 3.0, 1.0, 1.0, 0.05, 0.5]
    map_mean   = [0.0, 0.0]
    map_std    = [2000.0, 2000.0]

    def _make_state_normalizer(mean, std):
        return ZScoreNormalizer(mean=mean, std=std)

    _current.ZScoreNormalizer = _make_state_normalizer
    _current.run_inference_engine.__globals__["ZScoreNormalizer"] = _make_state_normalizer

    # Build the default diffusion SDE (will be overridden by the engine's
    # internal _load_model flow; kept here only as fallback).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _current._avoid_cheap_diffusion = _build_diffusion(device)


# ---------------------------------------------------------------------------
# Package-local CLI
# ---------------------------------------------------------------------------

def main():
    configure_apf_astar_runtime()

    # Resolve the local CLI after installing the adapter contract.
    _current = _load_roadmap_inference()

    def has_option(option):
        return any(arg == option or arg.startswith(option + "=") for arg in sys.argv[1:])

    # Enforce hard rollout cap.
    sys.argv[:] = [arg for arg in sys.argv if arg != "--no-frame-limit"]
    if not has_option("--max-frames"):
        sys.argv.extend(["--max-frames", str(MAX_FRAMES)])
    else:
        for index, arg in enumerate(sys.argv):
            if arg == "--max-frames" and index + 1 < len(sys.argv):
                try:
                    sys.argv[index + 1] = str(min(int(sys.argv[index + 1]), MAX_FRAMES))
                except ValueError:
                    pass
            elif arg.startswith("--max-frames="):
                try:
                    val = min(int(arg.split("=", 1)[1]), MAX_FRAMES)
                    sys.argv[index] = f"--max-frames={val}"
                except ValueError:
                    pass
    if not has_option("--max-goal-distance"):
        sys.argv.extend(["--max-goal-distance", "20000"])
    if not has_option("--arrival-dist"):
        sys.argv.extend(["--arrival-dist", "200"])
    if not has_option("--land-clearance"):
        sys.argv.extend(["--land-clearance", "200"])
    if not has_option("--guidance-action-horizon"):
        sys.argv.extend([
            "--guidance-action-horizon",
            str(APF_ASTAR_GUIDANCE_POLICY["action_horizon"]),
        ])
    _current.main()


if __name__ == "__main__":
    main()
