import os
import tempfile
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import Dataset
# Assuming you use commonocean/commonroad XML readers, or a lightweight custom XML parser
from commonocean.common.file_reader import CommonOceanFileReader


DATASET_CONTRACT_VERSION = 4
CONTEXT_FEATURE_DIM = 7
CONTEXT_FEATURE_CHANNELS = (
    "x", "y", "vx_anchor", "vy_anchor", "relative_heading", "yaw_rate", "drift_angle",
)
CANONICAL_ACTION_CHANNELS = (2, 3, 4, 5)  # [vx_anchor, vy_anchor, relative_heading, yaw_rate]


def _state_time_step(state, fallback):
    """Read the CommonOcean timestamp instead of treating list position as time."""
    value = getattr(state, "time_step", fallback)
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid state.time_step={value!r}") from exc
    return value


def _ordered_states(obstacle):
    """Return one state per actual timestamp in chronological order."""
    if obstacle is None or not hasattr(obstacle, "initial_state"):
        return []
    states = [obstacle.initial_state]
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None) if prediction is not None else None
    if trajectory is not None:
        states.extend(list(getattr(trajectory, "state_list", [])))

    by_time = {}
    for fallback, state in enumerate(states):
        time_step = _state_time_step(state, fallback)
        # The initial state is authoritative when a trajectory redundantly
        # repeats the same timestamp.
        by_time.setdefault(time_step, state)
    return [by_time[t] for t in sorted(by_time)]


def _state_lookup(states):
    return {_state_time_step(state, i): state for i, state in enumerate(states)}


def _elapsed_seconds(previous, current, scenario_dt):
    """Return a finite positive elapsed time from CommonOcean timestamps."""
    previous_t = _state_time_step(previous, 0)
    current_t = _state_time_step(current, previous_t + 1)
    elapsed = (current_t - previous_t) * float(scenario_dt)
    if not np.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError(
            f"invalid state interval ({previous_t} -> {current_t}) for scenario dt={scenario_dt}"
        )
    return float(elapsed)


def close_polygon_vertices(vertices):
    """Return finite polygon vertices with an explicit closing vertex."""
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


def resample_closed_polygon(vertices, n_points=20):
    """Resample a closed polygon with the same endpoint convention as inference.

    The returned mask is ``True`` for padded points and ``False`` for actual
    polygon points.  For polygons shorter than ``n_points`` the explicit
    closing point is retained; longer polygons are uniformly sampled with
    ``endpoint=False`` so the first point is not duplicated.
    """
    n_points = int(n_points)
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    values = close_polygon_vertices(vertices)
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
        segment = min(max(int(np.searchsorted(cumulative, distance, side="right") - 1), 0), len(segment_lengths) - 1)
        fraction = (distance - cumulative[segment]) / max(segment_lengths[segment], 1e-9)
        result[i] = values[segment] + fraction * (values[segment + 1] - values[segment])
    return result, np.zeros((n_points,), dtype=bool)

class AISScenarioDataset(Dataset):
    def __init__(self, scenario_dir, obs_frames=20, pred_frames=20, max_agents=10, max_polylines=20, max_scenarios=None):
        super().__init__()
        if scenario_dir is None:
            raise ValueError("scenario_dir is required")
        self.scenario_dir = str(Path(scenario_dir).expanduser().resolve())
        if not os.path.isdir(self.scenario_dir):
            raise FileNotFoundError(f"scenario directory does not exist: {self.scenario_dir}")
        self.obs_frames = int(obs_frames)
        self.pred_frames = int(pred_frames)
        if self.obs_frames <= 0 or self.pred_frames <= 0:
            raise ValueError("obs_frames and pred_frames must be positive")
        self.window_size = self.obs_frames + self.pred_frames
        self.max_agents = int(max_agents)
        self.max_polylines = int(max_polylines)
        if self.max_agents < 0 or self.max_polylines < 0:
            raise ValueError("max_agents and max_polylines cannot be negative")
        self.max_scenarios = None if max_scenarios is None else int(max_scenarios)
        if self.max_scenarios is not None and self.max_scenarios < 0:
            raise ValueError("max_scenarios cannot be negative")
        cache_override = os.environ.get("AIS_INDEX_CACHE")
        self.cache_file = (
            cache_override
            if cache_override and os.path.isfile(cache_override)
            else (os.path.join(self.scenario_dir, ".index_cache.pkl") if max_scenarios is None else None)
        )
        self.cache_key = {
            "version": DATASET_CONTRACT_VERSION,
            "obs_frames": self.obs_frames,
            "pred_frames": self.pred_frames,
            "max_agents": self.max_agents,
            "max_polylines": self.max_polylines,
            "max_scenarios": self.max_scenarios,
        }
        
        all_files = sorted(
            os.path.join(self.scenario_dir, f)
            for f in os.listdir(self.scenario_dir)
            if f.endswith('.xml')
        )
        if self.max_scenarios is not None and len(all_files) > self.max_scenarios:
            self.scenario_files = all_files[:self.max_scenarios]
        else:
            self.scenario_files = all_files

        self.index_map = []
        
        # Try loading index_map from disk cache to make startup instant
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                import pickle
                with open(self.cache_file, "rb") as f:
                    cached_data = pickle.load(f)
                    cached_files = {
                        os.path.join(self.scenario_dir, os.path.basename(path))
                        for path in cached_data.get("files", set())
                    }
                    self.index_map = cached_data.get("index_map", [])
                    for item in self.index_map:
                        if "file_path" in item:
                            item["file_path"] = os.path.join(
                                self.scenario_dir,
                                os.path.basename(str(item["file_path"])),
                            )
                    cached_key = cached_data.get("cache_key")
                    current_files = set(self.scenario_files)
                    # Older runs wrote a cache without ``cache_key``.  The
                    # index entries themselves are still valid for the
                    # current force-free feature extractor when the manifest
                    # is identical; rebuilding 230k XML files on every DDP
                    # rank otherwise stalls startup for hours on Lustre.
                    legacy_cache_is_compatible = (
                        cached_key is None
                        and bool(self.index_map)
                    )
                    if cached_key != self.cache_key and not legacy_cache_is_compatible:
                        raise ValueError("index cache configuration/version does not match")
                    if legacy_cache_is_compatible:
                        print(
                            f"⚡ Legacy index cache accepted: {len(self.index_map)} "
                            f"windows across {len(cached_files)} scenarios."
                        )
                
                # Check for any new XML files added since cache creation
                new_files = list(current_files - cached_files)
                removed_files = cached_files - current_files
                if removed_files:
                    print(f"Notice index cache has {len(removed_files)} removed scenario files; rebuilding index map...")
                    self._build_index_map()
                elif new_files:
                    print(f"⚡ Instant Cache Loaded ({len(self.index_map)} windows). Indexing {len(new_files)} new XML files...")
                    self._build_index_map(files_to_process=new_files)
                else:
                    print(f"⚡ Instant Cache Loaded: {len(self.index_map)} active sliding windows ready across {len(cached_files)} scenarios.")
            except Exception as e:
                print(f"Notice reading index cache ({e}), rebuilding index map...")
                self._build_index_map()
        else:
            self._build_index_map()

    def _save_cache(self):
        if self.cache_file:
            try:
                import pickle
                cache_dir = os.path.dirname(self.cache_file)
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=cache_dir,
                    prefix=os.path.basename(self.cache_file) + ".",
                    suffix=".tmp", delete=False,
                ) as f:
                    temp_cache = f.name
                    pickle.dump(
                        {
                            "cache_key": self.cache_key,
                            "files": set(self.scenario_files),
                            "index_map": self.index_map,
                        },
                        f,
                    )
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temp_cache, self.cache_file)
            except Exception:
                try:
                    if "temp_cache" in locals() and os.path.exists(temp_cache):
                        os.unlink(temp_cache)
                except OSError:
                    pass

    def refresh(self):
        """Scans scenario_dir for newly generated XML files and incrementally updates the index map."""
        if not os.path.exists(self.scenario_dir):
            return 0
        current_files = set(self.scenario_files)
        new_files = [
            os.path.join(self.scenario_dir, f) for f in os.listdir(self.scenario_dir)
            if f.endswith('.xml') and os.path.join(self.scenario_dir, f) not in current_files
        ]
        if new_files:
            print(f"🔄 Discovered {len(new_files)} new scenario XML files in {self.scenario_dir}. Incrementally indexing new files...")
            self.scenario_files.extend(new_files)
            self._build_index_map(files_to_process=new_files)
        return len(new_files)

    def _build_index_map(self, files_to_process=None):
        """
        Scans XMLs, finds moving ships, and calculates valid sliding windows.
        """
        target_files = files_to_process if files_to_process is not None else self.scenario_files
        total_files = len(target_files)
        if files_to_process is None:
            print(f"Building initial sliding window index map for {total_files} scenario XML files...")
            self.index_map = []
        
        valid_file_count = 0
        for idx, file_path in enumerate(target_files, 1):
            try:
                scenario, _ = CommonOceanFileReader(file_path).open()
            except Exception as e:
                print(f"Skipping corrupted XML file {os.path.basename(file_path)}: {e}")
                continue
            valid_file_count += 1
            if valid_file_count % 50 == 0 or valid_file_count == total_files:
                print(f"📊 Indexed {valid_file_count}/{total_files} scenario XML files ({len(self.index_map)} active sliding windows built)")
            
            # Find all dynamic ships that have valid predictions and are NOT anchored
            try:
                scenario_dt = float(getattr(scenario, "dt"))
            except (TypeError, ValueError, AttributeError):
                scenario_dt = float("nan")
            if not np.isfinite(scenario_dt) or scenario_dt <= 0.0:
                print(f"Skipping {os.path.basename(file_path)}: invalid scenario dt={scenario_dt!r}")
                continue

            moving_ships = [
                obs for obs in scenario.dynamic_obstacles 
                if hasattr(obs, "prediction") and obs.prediction is not None
                and hasattr(obs.prediction, "trajectory") and obs.prediction.trajectory is not None
                and getattr(getattr(obs, "obstacle_type", None), "name", "") != "ANCHOREDVESSEL"
            ]
            
            for ship in moving_ships:
                # Get the length of this specific ship's trajectory
                # Add 1 because initial_state is the first frame, prediction holds the rest
                ship_states = _ordered_states(ship)
                traj_length = len(ship_states)
                
                # Calculate how many full sliding windows fit in this trajectory
                valid_windows = traj_length - self.window_size + 1
                
                for start_frame in range(valid_windows):
                    t_curr = start_frame + self.obs_frames - 1
                    try:
                        # Validate every temporal interval in the complete
                        # window.  A gap is not allowed to masquerade as one
                        # fixed-rate frame.
                        for left, right in zip(
                            ship_states[start_frame:start_frame + self.window_size - 1],
                            ship_states[start_frame + 1:start_frame + self.window_size],
                        ):
                            _elapsed_seconds(left, right, scenario_dt)
                    except ValueError:
                        continue
                    p0 = ship_states[start_frame].position
                    p_curr = ship_states[t_curr].position
                    disp = np.hypot(p0[0] - p_curr[0], p0[1] - p_curr[1])
                    if disp > 8000.0:  # Skip windows with excessive position jump > 8km
                        continue
                    fname = os.path.basename(file_path).lower()
                    if 'opensea' in fname:
                        category = 'opensea'
                    elif 'congested' in fname:
                        category = 'congested'
                    else:
                        category = 'coastal'

                    self.index_map.append({
                        'file_path': file_path,
                        'ego_id': ship.obstacle_id,
                        'start_frame': start_frame,
                        'start_time': _state_time_step(ship_states[start_frame], start_frame),
                        'category': category,
                    })
                    
        print(f"Dataset ready: {len(self.index_map)} total tensors generated from {valid_file_count} valid scenarios (out of {len(self.scenario_files)} files).")
        self._save_cache()

    def __len__(self):
        return len(self.index_map)

    def _extract_state_features(self, state):
        """Extract the force-free 7D state context used by the model."""
        u = float(getattr(state, "velocity", 0.0))
        v = float(getattr(state, "velocity_y", 0.0))
        theta = float(getattr(state, "orientation", 0.0))
        r = float(getattr(state, "yaw_rate", 0.0))
        vx_world = u * np.cos(theta) - v * np.sin(theta)
        vy_world = u * np.sin(theta) + v * np.cos(theta)
        cog = np.arctan2(vy_world, vx_world)

        beta = (cog - theta + np.pi) % (2.0 * np.pi) - np.pi
        return np.array([
            state.position[0], 
            state.position[1], 
            vx_world, 
            vy_world, 
            theta, 
            r,
            beta
        ], dtype=np.float32)

    def _resample_vertices(self, vertices, n_points=20):
        """Resample polygon vertices to uniform arc-length spacing."""
        return resample_closed_polygon(vertices, n_points=n_points)[0]

    def _transform_to_egocentric(self, features, ego_x, ego_y, ego_theta):
        """Applies translation and rotation to center the scene on the ego vessel."""
        if len(features) >= CONTEXT_FEATURE_DIM:
            x, y, vx, vy, theta, yaw_rate, beta = features[:CONTEXT_FEATURE_DIM]
        else:
            x, y, vx, vy, theta, yaw_rate = features[:6]
            beta = 0.0
        
        # Translate
        dx = x - ego_x
        dy = y - ego_y
        
        # Rotate positions
        cos_t = np.cos(-ego_theta)
        sin_t = np.sin(-ego_theta)
        rel_x = cos_t * dx - sin_t * dy
        rel_y = sin_t * dx + cos_t * dy
        
        # Rotate velocities
        rel_vx = cos_t * vx - sin_t * vy
        rel_vy = sin_t * vx + cos_t * vy
        
        # Relative heading
        rel_theta = (theta - ego_theta + np.pi) % (2 * np.pi) - np.pi
        
        return np.array([rel_x, rel_y, rel_vx, rel_vy, rel_theta, yaw_rate, beta], dtype=np.float32)

    def __getitem__(self, idx):
        if not self.index_map:
            raise IndexError("cannot fetch from an empty AISScenarioDataset")
        if idx < 0:
            idx += len(self.index_map)
        if idx < 0 or idx >= len(self.index_map):
            raise IndexError(idx)

        mapping = self.index_map[idx]
        file_path = os.path.abspath(os.path.expanduser(str(mapping["file_path"])))
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"indexed scenario file does not exist: {file_path}")
        scenario, _ = CommonOceanFileReader(file_path).open()
        try:
            scenario_dt = float(getattr(scenario, "dt"))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"scenario has no valid dt: {file_path}") from exc
        if not np.isfinite(scenario_dt) or scenario_dt <= 0.0:
            raise ValueError(f"scenario dt must be finite and positive: {scenario_dt!r}")

        ego_id = mapping["ego_id"]
        ego_vessel = scenario.obstacle_by_id(ego_id)
        if ego_vessel is None:
            raise ValueError(f"indexed ego obstacle #{ego_id} is absent from {file_path}")
        ego_states = _ordered_states(ego_vessel)
        start_frame = int(mapping.get("start_frame", 0))
        end_frame = start_frame + self.window_size
        if start_frame < 0 or end_frame > len(ego_states):
            raise ValueError("indexed window is no longer available in scenario")
        window_states = ego_states[start_frame:end_frame]
        history_states = window_states[:self.obs_frames]
        target_states = window_states[self.obs_frames:]
        anchor_state = history_states[-1]
        ego_x, ego_y = map(float, anchor_state.position[:2])
        ego_theta = float(getattr(anchor_state, "orientation", 0.0))

        ego_len = max(1.0, float(getattr(getattr(ego_vessel, "obstacle_shape", None), "length", 150.0)))

        def features_for(state):
            raw = self._extract_state_features(state)
            return self._transform_to_egocentric(raw, ego_x, ego_y, ego_theta)

        ego_history = np.stack(
            [features_for(state) for state in history_states], axis=0
        ).astype(np.float32)
        ego_target = np.stack(
            [features_for(state) for state in target_states], axis=0
        ).astype(np.float32)

        agents_history = np.zeros((self.max_agents, self.obs_frames, CONTEXT_FEATURE_DIM), dtype=np.float32)
        agent_history_mask = np.ones((self.max_agents, self.obs_frames), dtype=bool)
        agents_future = np.zeros((self.max_agents, self.pred_frames, CONTEXT_FEATURE_DIM), dtype=np.float32)
        agent_future_mask = np.ones((self.max_agents, self.pred_frames), dtype=bool)
        agent_mask = np.ones((self.max_agents,), dtype=bool)
        history_times = [_state_time_step(state, i) for i, state in enumerate(history_states)]
        target_times = [_state_time_step(state, self.obs_frames + i) for i, state in enumerate(target_states)]

        agent_candidates = []
        for obstacle in getattr(scenario, "dynamic_obstacles", []):
            if obstacle.obstacle_id == ego_id:
                continue
            obstacle_states = _ordered_states(obstacle)
            state_by_time = _state_lookup(obstacle_states)
            current = state_by_time.get(history_times[-1])
            if current is None:
                continue
            position = np.asarray(current.position, dtype=np.float64)
            distance = float(np.linalg.norm(position[:2] - np.asarray([ego_x, ego_y])))
            agent_candidates.append((distance, int(obstacle.obstacle_id), obstacle, obstacle_states, state_by_time))
        agent_candidates.sort(key=lambda item: (item[0], item[1]))

        for agent_idx, (_, _, obstacle, obstacle_states, state_by_time) in enumerate(agent_candidates[:self.max_agents]):
            agent_mask[agent_idx] = False
            for i, time_step in enumerate(history_times):
                state = state_by_time.get(time_step)
                if state is None:
                    continue
                raw = self._extract_state_features(state)
                agents_history[agent_idx, i] = self._transform_to_egocentric(raw, ego_x, ego_y, ego_theta)
                agent_history_mask[agent_idx, i] = False
            for i, time_step in enumerate(target_times):
                state = state_by_time.get(time_step)
                if state is None:
                    continue
                raw = self._extract_state_features(state)
                agents_future[agent_idx, i] = self._transform_to_egocentric(raw, ego_x, ego_y, ego_theta)
                agent_future_mask[agent_idx, i] = False

        map_lines = np.zeros((self.max_polylines, 20, 2), dtype=np.float32)
        map_mask = np.ones((self.max_polylines,), dtype=bool)
        map_point_mask = np.ones((self.max_polylines, 20), dtype=bool)

        map_candidates = []
        for obstacle in getattr(scenario, "static_obstacles", []):
            shape = getattr(obstacle, "obstacle_shape", None)
            vertices = getattr(shape, "vertices", None)
            if callable(vertices):
                vertices = vertices()
            if vertices is None and hasattr(shape, "get_vertices"):
                vertices = shape.get_vertices()
            if vertices is None:
                polygon = getattr(shape, "shapely_object", None)
                if polygon is not None and hasattr(polygon, "exterior"):
                    vertices = np.asarray(polygon.exterior.coords)
            closed = close_polygon_vertices(vertices if vertices is not None else [])
            if len(closed) == 0:
                continue
            distance = float(np.min(np.linalg.norm(closed - np.asarray([ego_x, ego_y]), axis=1)))
            sampled, sampled_mask = resample_closed_polygon(closed, n_points=20)
            map_candidates.append((distance, int(getattr(obstacle, "obstacle_id", 0)), sampled, sampled_mask))
        map_candidates.sort(key=lambda item: (item[0], item[1]))

        for line_idx, (_, _, sampled, sampled_mask) in enumerate(map_candidates[:self.max_polylines]):
            map_mask[line_idx] = False
            map_point_mask[line_idx] = sampled_mask
            for point_idx, point in enumerate(sampled):
                raw_features = np.array([point[0], point[1], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                map_lines[line_idx, point_idx] = self._transform_to_egocentric(
                    raw_features, ego_x, ego_y, ego_theta
                )[:2]

        result = {
            "context_feature_dim": torch.tensor(CONTEXT_FEATURE_DIM, dtype=torch.int64),
            "ego_history": torch.tensor(ego_history),
            "agents_history": torch.tensor(agents_history),
            "agent_history_mask": torch.tensor(agent_history_mask),
            "agents_future": torch.tensor(agents_future),
            "agent_future_mask": torch.tensor(agent_future_mask),
            "map_lines": torch.tensor(map_lines),
            "agent_mask": torch.tensor(agent_mask),
            "map_mask": torch.tensor(map_mask),
            "map_point_mask": torch.tensor(map_point_mask),
            "ego_target": torch.tensor(ego_target),
            "action_target": torch.tensor(ego_target[:, CANONICAL_ACTION_CHANNELS]),
            "local_goal": torch.tensor(ego_target[-1, :2], dtype=torch.float32),
            "dt": torch.tensor(scenario_dt, dtype=torch.float32),
            "ego_length": torch.tensor(ego_len, dtype=torch.float32),
        }
        return result
