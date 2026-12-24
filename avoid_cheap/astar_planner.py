#!/usr/bin/env python3
"""Cached, clearance-aware visibility roadmaps for coastline guidance.

Only NumPy and Shapely are required; scenario objects are read by duck typing.
Routes and visibility-checked navigation subgoals provide geometric centerline
guidance around known static land. When both ego dimensions are supplied, the
forbidden centerline geometry is conservatively expanded for that hull. They do
not guarantee vessel maneuverability or collision avoidance with other vessels.
``get_subgoal`` only interpolates path arc length and makes no straight-line
visibility guarantee.
"""

import heapq
import math

import numpy as np
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import polygonize, unary_union

from .maritime_raster import (
    buffer_land_for_hull,
    conservative_hull_radius,
    geometry_from_static_obstacles,
    point_clear_of_forbidden_land,
    transition_clear_of_forbidden_land,
)

try:
    from shapely.validation import make_valid as _make_valid
except ImportError:  # Shapely versions predating make_valid.
    _make_valid = None


# Shapely can represent an analytically coincident line and buffered polygon
# a few ulps apart. Treat that numerical sliver as boundary contact so the
# documented strict visibility boundary remains deterministic.
_VISIBILITY_EPSILON = 1e-9


def _as_position(position):
    """Read a finite 2-D position, including a goal region's center."""
    if position is None:
        return None
    position = getattr(position, "center", position)
    if isinstance(position, Point):
        if position.is_empty:
            return None
        position = (position.x, position.y)
    try:
        coords = np.asarray(position, dtype=float)
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return None
    if coords.shape != (2,) or not np.all(np.isfinite(coords)):
        return None
    return float(coords[0]), float(coords[1])


def _polygon_parts(geometry):
    """Yield repaired polygon components, retaining their interior rings."""
    if geometry is None or getattr(geometry, "is_empty", True):
        return
    if isinstance(geometry, Polygon):
        if geometry.is_valid:
            yield geometry
        else:
            if _make_valid:
                repaired = _make_valid(geometry)
            else:
                # Node crossing boundaries before polygonizing: buffer(0) alone
                # can discard an entire lobe of a self-intersecting coastline.
                repaired = unary_union(list(polygonize(unary_union(geometry.boundary))))
                holes = [Polygon(ring).buffer(0) for ring in geometry.interiors]
                if holes:
                    repaired = repaired.difference(unary_union(holes))
            yield from _polygon_parts(repaired)
    else:
        for component in getattr(geometry, "geoms", ()):
            yield from _polygon_parts(component)


def _shape_polygons(shape):
    """Support polygon/multipolygon shapes and lightweight vertices-only shapes."""
    if shape is None:
        return []
    try:
        geometry = getattr(shape, "shapely_object", shape)
    except (AttributeError, TypeError, ValueError, NotImplementedError):
        geometry = None
    polygons = list(_polygon_parts(geometry))
    if polygons:
        return polygons
    vertices = getattr(shape, "vertices", None)
    if vertices is None:
        return []
    try:
        return list(_polygon_parts(Polygon(vertices)))
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return []


def _as_path(path):
    try:
        points = np.asarray(path, dtype=float)
    except (TypeError, ValueError, OverflowError, NotImplementedError):
        return None
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        return None
    return points


def compute_centerline_buffer(ego_length, ego_width, land_clearance_factor=4.0):
    """Return the conservative static-land centerline buffer for an ego hull.

    The hull-aware visibility predicate treats a centerline as unsafe when it
    enters this distance from land.  The expression intentionally includes a
    four-length operational margin and a half-diagonal footprint term:

    ``factor * ego_length + hypot(ego_length, ego_width) / 2``. The default
    factor is four, yielding the documented four-length boundary.

    ``None`` dimensions mean that the caller requested the legacy planner
    behavior.  Both dimensions must be present to activate hull-aware mode.
    """
    if ego_length is None and ego_width is None:
        return None
    if ego_length is None or ego_width is None:
        raise ValueError("ego_length and ego_width must be supplied together")
    try:
        length = float(ego_length)
        width = float(ego_width)
        factor = float(land_clearance_factor)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Hull dimensions and land_clearance_factor must be numeric") from None
    if (not math.isfinite(length) or not math.isfinite(width) or
            length < 0.0 or width < 0.0):
        raise ValueError("Hull dimensions must be finite and nonnegative")
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("land_clearance_factor must be finite and positive")
    return factor * length + math.hypot(length, width) / 2.0


def compute_reward_hull_buffer(ego_length, ego_width, land_margin=0.0):
    """Return the conservative circular footprint used by RL reward rasters."""
    if ego_length is None and ego_width is None:
        return None
    if ego_length is None or ego_width is None:
        raise ValueError("ego_length and ego_width must be supplied together")
    return conservative_hull_radius(ego_length, ego_width, land_margin)


class WaypointRegion:
    """
    Spatial tolerance zone around a planned waypoint.
    Ego ship enters this region → waypoint considered reached.
    """

    def __init__(self, center_x, center_y, radius=50.0):
        self.center = (float(center_x), float(center_y))
        self.radius = float(radius)
        self.reached = False

    def contains(self, position):
        """Check if position is inside this waypoint region"""
        dx = position[0] - self.center[0]
        dy = position[1] - self.center[1]
        return math.hypot(dx, dy) <= self.radius

    def distance_to_center(self, position):
        """Distance from position to region center"""
        return math.hypot(position[0] - self.center[0],
                         position[1] - self.center[1])

    def __repr__(self):
        return f"WaypointRegion(center={self.center}, radius={self.radius}, reached={self.reached})"


class CoastlineGraphPlanner:
    """A* over coastline and bounded open-water lattice nodes.

    Closed forbidden land is conservatively mitre-buffered by the hull-aware
    centerline buffer when dimensions are present, otherwise by
    ``max(min_clearance, edge_clearance)``. Corner nodes receive a small extra
    offset so neither nodes nor edges touch that buffer. Hole boundaries are
    included. A bounded hexagonal/triangular open-water lattice supplies
    interior navigation choices, so routes are not forced to follow coastline
    vertices. Tiny passages can be lost to the conservative buffers/offset.

    Call ``build_graph`` when land or clearance changes, then ``plan`` for each
    new endpoint pair. Open-water nodes are generated across the finite
    scenario/map envelope plus ``open_water_margin``. Lattice edges are local
    six-neighbor connections; coastline boundary nodes retain ring edges.
    Query endpoints connect only to nearby roadmap nodes, preventing a long
    visible start-to-goal edge from bypassing lattice traversal.
    All coordinates are planar meters.

    A goal-conditioned potential field is recomputed after each endpoint query.
    Coastline nodes are fixed at a high potential and the goal is fixed at the
    minimum potential. Interior values are relaxed by dynamic programming with
    the inverse-distance transition field

    ``1 / distance_to_coastline - 1 / distance_to_goal``.

    The geometric neighbor-edge distance is propagated with that field. This is
    the finite cost-to-go form of the requested recurrence; without that term,
    the undirected graph would contain negative cycles because the attractive
    term is paid repeatedly while traversing a cycle. A* then multiplies each
    geometric edge by a positive function of its endpoint potentials, so lower
    potential routes are preferred while the Euclidean heuristic remains
    admissible.
    """

    def __init__(self, min_clearance=50.0, edge_clearance=30.0,
                 ego_length=None, ego_width=None,
                 land_clearance_factor=4.0,
                 use_reward_hull_buffer=False,
                 open_water_spacing=600.0, open_water_margin=1200.0,
                 endpoint_connection_radius=None,
                 coastline_potential=1_000_000.0, goal_potential=0.0,
                 potential_edge_weight=20.0, potential_max_iterations=1000,
                 potential_tolerance=1e-6,
                 potential_distance_epsilon=1.0):
        """
        Initialize the coastline graph planner.

        Args:
            min_clearance: Requested coastline clearance for nodes, in meters.
            edge_clearance: Requested coastline clearance for edges, in meters.
                The larger clearance is enforced for both nodes and edges.
            ego_length: Optional ego hull length in meters. Supplying it with
                ``ego_width`` enables the hull-aware centerline predicate.
            ego_width: Optional ego hull width in meters.
            land_clearance_factor: Positive multiplier for the conservative
                hull buffer. It is ignored when both dimensions are absent.
            open_water_spacing: Center-to-center distance of the interior
                hexagonal lattice in meters. It must exceed the model's
                400-meter local target distance.
            open_water_margin: Margin around the complete scenario/map extent
                used as the finite safe boundary for open-water
                discretization. The resulting domain covers the complete
                scenario extent, not only the corridor between the current
                start and goal.
            endpoint_connection_radius: Maximum distance from a query endpoint
                to a static roadmap node. ``None`` uses 2 lattice spacings.
            coastline_potential: Fixed high potential assigned to coastline
                boundary nodes.
            goal_potential: Fixed minimum potential assigned to the goal node.
            potential_edge_weight: Nonnegative multiplier for endpoint
                potential when converting geometric edges into A* weights.
            potential_max_iterations: Maximum dynamic-programming relaxation
                iterations for a goal query.
            potential_tolerance: Convergence tolerance for potential updates.
            potential_distance_epsilon: Positive distance floor used by the
                inverse-distance transition terms.
        """
        self.min_clearance = float(min_clearance)
        self.edge_clearance = float(edge_clearance)
        if any(not math.isfinite(value) or value < 0 for value in
                (self.min_clearance, self.edge_clearance)):
            raise ValueError("Clearances must be finite and nonnegative")
        self.ego_length = None if ego_length is None else float(ego_length)
        self.ego_width = None if ego_width is None else float(ego_width)
        self.land_clearance_factor = float(land_clearance_factor)
        self.use_reward_hull_buffer = bool(use_reward_hull_buffer)
        self.open_water_spacing = float(open_water_spacing)
        self.open_water_margin = float(open_water_margin)
        if (not math.isfinite(self.open_water_spacing) or
                self.open_water_spacing <= 400.0):
            raise ValueError("open_water_spacing must be finite and greater than 400 m")
        if (not math.isfinite(self.open_water_margin) or
                self.open_water_margin < 0.0):
            raise ValueError("open_water_margin must be finite and nonnegative")
        if endpoint_connection_radius is None:
            self.endpoint_connection_radius = 2.0 * self.open_water_spacing
        else:
            try:
                self.endpoint_connection_radius = float(endpoint_connection_radius)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    "endpoint_connection_radius must be finite and positive"
                ) from None
            if (not math.isfinite(self.endpoint_connection_radius) or
                    self.endpoint_connection_radius <= 0.0):
                raise ValueError(
                    "endpoint_connection_radius must be finite and positive"
                )
        self.coastline_potential = float(coastline_potential)
        self.goal_potential = float(goal_potential)
        self.potential_edge_weight = float(potential_edge_weight)
        try:
            self.potential_max_iterations = int(potential_max_iterations)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("potential_max_iterations must be a positive integer") from None
        self.potential_tolerance = float(potential_tolerance)
        self.potential_distance_epsilon = float(potential_distance_epsilon)
        if (not math.isfinite(self.coastline_potential) or
                not math.isfinite(self.goal_potential) or
                self.coastline_potential <= self.goal_potential):
            raise ValueError("coastline_potential must be finite and greater than goal_potential")
        if (not math.isfinite(self.potential_edge_weight) or
                self.potential_edge_weight < 0.0):
            raise ValueError("potential_edge_weight must be finite and nonnegative")
        if self.potential_max_iterations <= 0:
            raise ValueError("potential_max_iterations must be a positive integer")
        if (not math.isfinite(self.potential_tolerance) or
                self.potential_tolerance < 0.0):
            raise ValueError("potential_tolerance must be finite and nonnegative")
        if (not math.isfinite(self.potential_distance_epsilon) or
                self.potential_distance_epsilon <= 0.0):
            raise ValueError("potential_distance_epsilon must be finite and positive")
        if self.use_reward_hull_buffer:
            footprint = compute_reward_hull_buffer(
                self.ego_length, self.ego_width, self.min_clearance
            )
            self.centerline_buffer = footprint
        else:
            self.centerline_buffer = compute_centerline_buffer(
                self.ego_length, self.ego_width, self.land_clearance_factor
            )
        # Dimensions select the hull-aware contract. Without them, retain the
        # historical scalar clearance exactly, including its min/edge behavior.
        self.effective_clearance = (
            self.centerline_buffer
            if self.centerline_buffer is not None
            else max(self.min_clearance, self.edge_clearance)
        )
        # Public aliases make the active safety contract easy to report from
        # inference without requiring callers to reconstruct the formula.
        self.hull_clearance = self.centerline_buffer
        self.land_clearance = self.effective_clearance
        self.graph = None
        self.node_coords = None
        self.shapely_polys = None
        self.coastline_geometry = None
        self.unified_land = None
        self.static_graph = None
        self.static_node_coords = None
        self.start_node_id = None
        self.goal_node_id = None
        self.open_water_bounds = None
        self._scenario_bounds = None
        self.open_water_node_coords = np.empty((0, 2), dtype=float)
        self.coastline_node_count = 0
        self.open_water_node_count = 0
        self._base_node_coords = np.empty((0, 2), dtype=float)
        self._base_edges = set()
        self._open_water_lattice = {}
        self.node_potentials = None
        self.normalized_node_potentials = None
        self.potential_normalization_min = None
        self.potential_normalization_max = None
        self.potential_iterations = 0
        self.potential_converged = False
        self.last_path_node_ids = None

    def build_graph(self, scenario, start_position=None, goal_position=None,
                    planning_problem_set=None, ego_id=None):
        """Build static topology, then attach the resolved query endpoints.

        Explicit non-None endpoints take priority, even when invalid. Otherwise
        use the selected planning problem's initial state/goal, or a dynamic
        obstacle's initial state for the legacy start fallback. ``ego_id`` selects
        a matching vessel/problem; without it the first planning problem (or
        first dynamic obstacle) is used. PPS may be supplied separately or as
        ``scenario.planning_problem_set``; goals support ``goal``/``goal_region``.
        Missing goals are never inferred from land or corner nodes.

        Returns the legacy tuple ``(graph, node_coords, shapely_polys,
        unified_land)``. ``shapely_polys`` contains repaired, unbuffered polygon
        parts; ``unified_land`` is the closed forbidden clearance geometry (or
        None in open water). Endpoint IDs are stored explicitly on the planner.
        """
        self.shapely_polys = list(_polygon_parts(geometry_from_static_obstacles(
            getattr(scenario, "static_obstacles", ()) or ()
        )))

        clearance = self.effective_clearance
        self.coastline_geometry = None
        self.unified_land = None
        nodes = []
        base_edges = set()
        if self.shapely_polys:
            land = unary_union(self.shapely_polys)
            self.coastline_geometry = land
            if self.use_reward_hull_buffer:
                self.unified_land = buffer_land_for_hull(
                    land, self.ego_length, self.ego_width, self.min_clearance
                )
            else:
                self.unified_land = land.buffer(clearance, join_style=2)
            # Strictly outside the forbidden buffer, not on its unsafe boundary.
            # Offset hole rings as well as outer rings, preserving water pockets.
            node_offset = max(0.001, clearance * 1e-4)
            node_geometry = self.unified_land.buffer(node_offset, join_style=2)
            seen = {}
            for polygon in _polygon_parts(node_geometry):
                for ring in (polygon.exterior, *polygon.interiors):
                    ring_node_ids = []
                    for vertex in list(ring.coords)[:-1]:
                        position = (float(vertex[0]), float(vertex[1]))
                        if self.point_is_clear(position):
                            if position not in seen:
                                seen[position] = len(nodes)
                                nodes.append(position)
                            ring_node_ids.append(seen[position])
                    if len(ring_node_ids) > 1:
                        for first, second in zip(
                                ring_node_ids,
                                ring_node_ids[1:] + ring_node_ids[:1]):
                            if first != second:
                                base_edges.add(tuple(sorted((first, second))))

        start, goal = self._resolve_endpoints(
            scenario, start_position, goal_position, planning_problem_set, ego_id)
        self._scenario_bounds = self._compute_scenario_bounds(
            scenario, start, goal
        )
        self._base_node_coords = np.asarray(nodes, dtype=float).reshape((-1, 2))
        self._base_edges = base_edges
        self.coastline_node_count = len(nodes)
        self.open_water_bounds = None
        self.open_water_node_coords = np.empty((0, 2), dtype=float)
        self._open_water_lattice = {}
        self._ensure_open_water_domain(start, goal)
        self._rebuild_static_graph()
        self._connect_endpoints(start, goal)
        return self.graph, self.node_coords, self.shapely_polys, self.unified_land

    def _compute_scenario_bounds(self, scenario, start_position, goal_position):
        """Return a finite map envelope covering the complete scenario.

        Static land bounds define the map when land is available. Dynamic
        vessel states and query endpoints are included as well so the lattice
        does not clip navigable water used by the scenario or a later replan.
        """
        points = []
        for polygon in self.shapely_polys or ():
            min_x, min_y, max_x, max_y = polygon.bounds
            points.extend(((min_x, min_y), (max_x, max_y)))

        for obstacle in getattr(scenario, "dynamic_obstacles", ()) or ():
            states = [getattr(obstacle, "initial_state", None)]
            prediction = getattr(obstacle, "prediction", None)
            trajectory = getattr(prediction, "trajectory", None)
            states.extend(getattr(trajectory, "state_list", ()) or ())
            for state in states:
                position = _as_position(getattr(state, "position", None))
                if position is not None:
                    points.append(position)

        for position in (start_position, goal_position):
            position = _as_position(position)
            if position is not None:
                points.append(position)

        if not points:
            return None
        coordinates = np.asarray(points, dtype=float)
        return (
            float(np.min(coordinates[:, 0]) - self.open_water_margin),
            float(np.min(coordinates[:, 1]) - self.open_water_margin),
            float(np.max(coordinates[:, 0]) + self.open_water_margin),
            float(np.max(coordinates[:, 1]) + self.open_water_margin),
        )

    def _ensure_open_water_domain(self, start_position, goal_position):
        """Create the finite open-water lattice envelope for a query pair."""
        start = _as_position(start_position)
        goal = _as_position(goal_position)
        if start is None and goal is None and self._scenario_bounds is None:
            return False

        bounds = self._scenario_bounds
        if bounds is None:
            # Open-water scenarios without static land still need a finite
            # endpoint envelope. This preserves the previous fallback.
            points = [position for position in (start, goal) if position is not None]
            if not points:
                return False
            coordinates = np.asarray(points, dtype=float)
            bounds = (
                float(np.min(coordinates[:, 0]) - self.open_water_margin),
                float(np.min(coordinates[:, 1]) - self.open_water_margin),
                float(np.max(coordinates[:, 0]) + self.open_water_margin),
                float(np.max(coordinates[:, 1]) + self.open_water_margin),
            )

        # A replan may begin outside the original scenario envelope. Expand
        # the cached map boundary rather than silently dropping the new query.
        query_points = [position for position in (start, goal) if position is not None]
        if query_points:
            coordinates = np.asarray(query_points, dtype=float)
            bounds = (
                min(bounds[0], float(np.min(coordinates[:, 0]) - self.open_water_margin)),
                min(bounds[1], float(np.min(coordinates[:, 1]) - self.open_water_margin)),
                max(bounds[2], float(np.max(coordinates[:, 0]) + self.open_water_margin)),
                max(bounds[3], float(np.max(coordinates[:, 1]) + self.open_water_margin)),
            )

        min_x, min_y, max_x, max_y = bounds
        requested = (min_x, min_y, max_x, max_y)
        if (self.open_water_bounds is not None and
                self.open_water_bounds[0] <= requested[0] and
                self.open_water_bounds[1] <= requested[1] and
                self.open_water_bounds[2] >= requested[2] and
                self.open_water_bounds[3] >= requested[3]):
            return False

        spacing = self.open_water_spacing
        row_step = math.sqrt(3.0) * spacing / 2.0
        lattice = {}
        row = 0
        y = min_y
        while y <= max_y + 1e-9:
            x_offset = 0.5 * spacing if row % 2 else 0.0
            col = 0
            x = min_x + x_offset
            while x <= max_x + 1e-9:
                position = (float(x), float(y))
                if self.point_is_clear(position):
                    lattice[(row, col)] = position
                col += 1
                x = min_x + x_offset + col * spacing
            row += 1
            y = min_y + row * row_step

        self.open_water_bounds = requested
        self._open_water_lattice = lattice
        self.open_water_node_coords = np.asarray(
            list(lattice.values()), dtype=float
        ).reshape((-1, 2))
        self.open_water_node_count = len(lattice)
        return True

    def _rebuild_static_graph(self):
        """Combine coastline ring edges with local open-water lattice edges."""
        nodes = [tuple(point) for point in self._base_node_coords]
        edges = set(self._base_edges)
        lattice_ids = {}
        for key, position in self._open_water_lattice.items():
            lattice_ids[key] = len(nodes)
            nodes.append(position)

        # Triangular connectivity is the edge graph of a regular hexagonal
        # tiling: each interior point has six neighbors at the configured
        # spacing. Keep only forward pairs to avoid duplicate edges.
        for (row, col), node_id in lattice_ids.items():
            neighbors = [(row, col + 1)]
            if row % 2 == 0:
                neighbors.extend(((row + 1, col), (row + 1, col - 1)))
            else:
                neighbors.extend(((row + 1, col), (row + 1, col + 1)))
            for neighbor_key in neighbors:
                neighbor_id = lattice_ids.get(neighbor_key)
                if neighbor_id is None:
                    continue
                if self.segment_is_clear(nodes[node_id], nodes[neighbor_id]):
                    edges.add(tuple(sorted((node_id, neighbor_id))))

        # Connect coastline boundary nodes to nearby water cells. This keeps
        # obstacle detours connected without restoring the old all-pairs
        # coastline visibility cost.
        if lattice_ids and self._base_node_coords.size:
            bucket_size = self.open_water_spacing
            buckets = {}
            for key, node_id in lattice_ids.items():
                position = nodes[node_id]
                bucket = (math.floor(position[0] / bucket_size),
                          math.floor(position[1] / bucket_size))
                buckets.setdefault(bucket, []).append(node_id)
            connection_radius = self.open_water_spacing * 1.5
            for base_id, position in enumerate(nodes[:len(self._base_node_coords)]):
                bx = math.floor(position[0] / bucket_size)
                by = math.floor(position[1] / bucket_size)
                for ix in range(bx - 2, bx + 3):
                    for iy in range(by - 2, by + 3):
                        for water_id in buckets.get((ix, iy), ()):
                            water_position = nodes[water_id]
                            if math.hypot(position[0] - water_position[0],
                                          position[1] - water_position[1]) > connection_radius:
                                continue
                            if self.segment_is_clear(position, water_position):
                                edges.add(tuple(sorted((base_id, water_id))))

        self.static_node_coords = np.asarray(nodes, dtype=float).reshape((-1, 2))
        self.static_graph = {i: [] for i in range(len(nodes))}
        for first, second in edges:
            distance = math.hypot(
                nodes[first][0] - nodes[second][0],
                nodes[first][1] - nodes[second][1],
            )
            self.static_graph[first].append((second, distance))
            self.static_graph[second].append((first, distance))

    def point_is_clear(self, position):
        """Whether a finite point is strictly outside the closed forbidden land."""
        position = _as_position(position)
        if position is None:
            return False
        if self.unified_land is None:
            return True
        return point_clear_of_forbidden_land(self.unified_land, position)

    def segment_is_clear(self, start, goal):
        """Continuously check the entire closed segment; touching land is unsafe.

        Uses exactly the same forbidden geometry as ``point_is_clear``. There
        are no distance caps or sampling gaps, and zero-length segments use the
        point predicate.
        """
        start, goal = _as_position(start), _as_position(goal)
        if start is None or goal is None:
            return False
        if start == goal:
            return self.point_is_clear(start)
        if self.unified_land is None:
            return True
        return transition_clear_of_forbidden_land(self.unified_land, start, goal)

    def transition_is_clear(self, start, goal):
        """Check a generated centerline transition with the active predicate.

        This named alias makes the rollout safety boundary explicit at the
        inference call site. It is equivalent to ``segment_is_clear`` and thus
        remains continuous (no sampling gaps) in both legacy and hull modes.
        """
        return self.segment_is_clear(start, goal)

    @staticmethod
    def _resolve_endpoints(scenario, start, goal, planning_problem_set, ego_id):
        source = planning_problem_set
        if source is None:
            source = getattr(scenario, "planning_problem_set", None)
        problems = getattr(source, "planning_problem_dict", source)
        problem = None
        if isinstance(problems, dict):
            if ego_id is not None:
                problem = problems.get(ego_id)
            problems = list(problems.values())
        elif problems is None:
            problems = []
        elif hasattr(problems, "initial_state"):
            problems = [problems]
        else:
            try:
                problems = list(problems)
            except TypeError:
                problems = []
        if problem is None:
            problem = next((item for item in problems if ego_id is None or
                            getattr(item, "planning_problem_id", None) == ego_id), None)

        if start is None:
            obstacles = list(getattr(scenario, "dynamic_obstacles", ()) or ())
            selected_id = ego_id if ego_id is not None else getattr(
                problem, "planning_problem_id", None)
            obstacle = next((item for item in obstacles if selected_id is not None and
                             getattr(item, "obstacle_id", None) == selected_id), None)
            # An explicit ego selection uses its actual scenario initial state.
            if ego_id is not None and obstacle is not None:
                start = getattr(getattr(obstacle, "initial_state", None), "position", None)
            if start is None:
                start = getattr(getattr(problem, "initial_state", None), "position", None)
            if start is None:
                if obstacle is None and ego_id is None:
                    obstacle = next(iter(obstacles), None)
                start = getattr(getattr(obstacle, "initial_state", None), "position", None)

        if goal is None:
            region = getattr(problem, "goal", None)
            if region is None:
                region = getattr(problem, "goal_region", None)
            for state in getattr(region, "state_list", ()) or ():
                position = _as_position(getattr(state, "position", None))
                if position is not None:
                    goal = position
                    break
        return start, goal

    def _connect_endpoints(self, start_position, goal_position):
        """Attach query endpoints locally and apply goal-conditioned weights.

        Endpoint-to-every-node visibility was previously used here. In open
        water that creates a direct start-to-goal edge regardless of its
        length, so A* can return only ``[start, goal]`` and never traverse the
        roadmap. Query endpoints now connect only to nearby static roadmap
        nodes. They are also excluded from each other's candidate set, so a
        long direct query edge cannot bypass the lattice.
        """
        self.graph = {i: list(edges) for i, edges in self.static_graph.items()}
        nodes = [tuple(position) for position in self.static_node_coords]
        node_ids = {position: i for i, position in enumerate(nodes)}
        endpoint_ids = set()
        connection_radius = self.endpoint_connection_radius

        def attach(position):
            position = _as_position(position)
            if position is None or not self.point_is_clear(position):
                return None
            if position in node_ids:
                node_id = node_ids[position]
                endpoint_ids.add(node_id)
                return node_id
            node_id = len(nodes)
            self.graph[node_id] = []
            for other_id, other in enumerate(nodes):
                if other_id in endpoint_ids:
                    continue
                distance = math.hypot(position[0] - other[0],
                                      position[1] - other[1])
                if distance > connection_radius + _VISIBILITY_EPSILON:
                    continue
                if self.segment_is_clear(position, other):
                    self.graph[node_id].append((other_id, distance))
                    self.graph[other_id].append((node_id, distance))
            nodes.append(position)
            node_ids[position] = node_id
            endpoint_ids.add(node_id)
            return node_id

        self.start_node_id = attach(start_position)
        self.goal_node_id = attach(goal_position)
        self.node_coords = np.asarray(nodes, dtype=float).reshape((-1, 2))
        self.last_path_node_ids = None
        self._compute_potential_field()
        self._apply_potential_edge_weights()

    def _compute_potential_field(self):
        """Solve the goal-conditioned node potential by iterative relaxation.

        For each non-boundary node ``i`` the update is:

        ``P[i] = min(P[j] + distance(i, j)) +
                1 / d_coast(i) - 1 / d_goal(i)``.

        The requested inverse-distance terms are evaluated at the node being
        updated. Coastline nodes are fixed at ``coastline_potential`` and the
        goal node is fixed at ``goal_potential``. The geometric edge distance
        is the propagation cost that makes this Bellman relaxation bounded on
        an undirected graph.
        """
        self.node_potentials = None
        self.normalized_node_potentials = None
        self.potential_normalization_min = None
        self.potential_normalization_max = None
        self.potential_iterations = 0
        self.potential_converged = False
        if (self.node_coords is None or len(self.node_coords) == 0 or
                self.goal_node_id is None or self.graph is None):
            return
        goal_id = self.goal_node_id
        if not isinstance(goal_id, (int, np.integer)) or goal_id not in self.graph:
            return

        node_count = len(self.node_coords)
        coastline_count = min(self.coastline_node_count, node_count)
        coastline_ids = np.arange(coastline_count, dtype=int)
        fixed_coastline = np.zeros(node_count, dtype=bool)
        fixed_coastline[coastline_ids] = True
        fixed_coastline[goal_id] = False

        if self.coastline_geometry is None:
            coast_distances = np.full(node_count, np.inf, dtype=float)
        else:
            coast_distances = np.asarray([
                self.coastline_geometry.distance(Point(position))
                for position in self.node_coords
            ], dtype=float)
        goal_position = self.node_coords[goal_id]
        goal_distances = np.linalg.norm(self.node_coords - goal_position, axis=1)
        epsilon = self.potential_distance_epsilon
        coast_term = np.where(
            np.isfinite(coast_distances),
            1.0 / np.maximum(coast_distances, epsilon),
            0.0,
        )
        goal_term = 1.0 / np.maximum(goal_distances, epsilon)
        local_transition = coast_term - goal_term

        potentials = np.full(node_count, np.inf, dtype=float)
        potentials[goal_id] = self.goal_potential
        potentials[fixed_coastline] = self.coastline_potential
        # The goal boundary condition takes priority if it is also indexed as
        # a static node, which can happen when a query equals a graph vertex.
        potentials[goal_id] = self.goal_potential

        # This is a label-setting dynamic program: each heap relaxation is the
        # Bellman update for one neighboring node. It produces the same
        # min-neighbor recurrence as a full value-iteration sweep, but avoids
        # rescanning the complete full-map lattice on every iteration.
        open_set = [(self.goal_potential, goal_id)]
        processed = set()
        relaxation_limit = max(self.potential_max_iterations, node_count + 1)
        while open_set and self.potential_iterations < relaxation_limit:
            current_potential, current_id = heapq.heappop(open_set)
            if current_id in processed:
                continue
            if current_potential > potentials[current_id] + self.potential_tolerance:
                continue
            processed.add(current_id)
            self.potential_iterations += 1

            for neighbor_id, edge_distance in self.graph.get(current_id, ()):
                if neighbor_id == goal_id or fixed_coastline[neighbor_id]:
                    continue
                # Keep transitions nonnegative. The inverse-distance attraction
                # is bounded by epsilon, while the geometric propagation cost
                # prevents negative cycles in the undirected graph.
                transition_cost = max(
                    0.0,
                    edge_distance + local_transition[neighbor_id],
                )
                candidate = max(
                    self.goal_potential,
                    current_potential + transition_cost,
                )
                if candidate + self.potential_tolerance < potentials[neighbor_id]:
                    potentials[neighbor_id] = candidate
                    heapq.heappush(open_set, (candidate, neighbor_id))

        if not open_set:
            self.potential_converged = True

        # Disconnected nodes receive the same high fallback as coastline
        # nodes; they cannot be goal-seeking and should not be preferred.
        potentials[~np.isfinite(potentials)] = self.coastline_potential
        potentials[goal_id] = self.goal_potential
        potentials[fixed_coastline] = self.coastline_potential
        potentials[goal_id] = self.goal_potential
        self.node_potentials = potentials

    def _apply_potential_edge_weights(self):
        """Convert node potentials into positive A* edge weights.

        The geometric edge length remains the base cost. Its multiplier is
        ``1 + potential_edge_weight * mean(normalized endpoint potentials)``;
        consequently, edges through low-potential water stay cheap and edges
        touching high-potential coastline nodes become expensive. Since every
        multiplier is at least one, the straight-line heuristic remains a
        valid lower bound for A*.
        """
        if (self.graph is None or self.node_potentials is None or
                len(self.node_potentials) != len(self.node_coords)):
            return
        potentials = np.asarray(self.node_potentials, dtype=float)
        finite = np.isfinite(potentials)
        if not np.any(finite):
            return
        coastline_count = min(self.coastline_node_count, len(potentials))
        coastline_nodes = np.zeros(len(potentials), dtype=bool)
        coastline_nodes[:coastline_count] = True
        # The fixed coastline boundary is intentionally much higher than the
        # traversable-water field. Do not let that boundary compress all
        # open-water values into the same normalized color/cost range.
        water_values = finite & ~coastline_nodes
        water_values &= potentials < self.coastline_potential
        if not np.any(water_values):
            water_values = finite & ~coastline_nodes
        if not np.any(water_values):
            water_values = finite
        minimum = float(np.min(potentials[water_values]))
        maximum = float(np.max(potentials[water_values]))
        self.potential_normalization_min = minimum
        self.potential_normalization_max = maximum
        if maximum - minimum <= self.potential_tolerance:
            normalized = np.zeros_like(potentials)
        else:
            normalized = np.clip(
                (potentials - minimum) / (maximum - minimum), 0.0, 1.0
            )
        normalized[~finite] = 1.0
        normalized[coastline_nodes] = 1.0
        normalized[potentials >= self.coastline_potential] = 1.0
        self.normalized_node_potentials = normalized

        weighted_graph = {}
        for node_id, edges in self.graph.items():
            weighted_edges = []
            for neighbor, geometric_distance in edges:
                endpoint_potential = 0.5 * (
                    normalized[node_id] + normalized[neighbor]
                )
                multiplier = 1.0 + self.potential_edge_weight * endpoint_potential
                weighted_edges.append((neighbor, geometric_distance * multiplier))
            weighted_graph[node_id] = weighted_edges
        self.graph = weighted_graph

    def plan(self, start_position, goal_position):
        """Attach fresh endpoints and run A*, reusing cached static topology.

        Returns coordinate waypoints or None for an unbuilt graph, invalid or
        unavailable endpoints, or disconnected water regions. Query nodes replace
        the previous query; ``compute_path()`` subsequently uses these endpoints.
        """
        if self.static_graph is None:
            return None
        if self._ensure_open_water_domain(start_position, goal_position):
            self._rebuild_static_graph()
        self._connect_endpoints(start_position, goal_position)
        return self.compute_path()

    def compute_path(self, start_node_id=None, goal_node_id=None):
        """Run A* using the stored endpoint IDs unless IDs are supplied.

        Args:
            start_node_id: Optional explicit index into node_coords.
            goal_node_id: Optional explicit index into node_coords.

        Returns:
            List of [x, y] waypoints, or None for unavailable, invalid, or
            disconnected endpoints (including empty graphs). Coincident valid
            start/goal positions produce a one-waypoint path.
        """
        self.last_path_node_ids = None
        if not self.graph or self.node_coords is None or len(self.node_coords) == 0:
            return None

        if start_node_id is None:
            start_node_id = self.start_node_id
        if goal_node_id is None:
            goal_node_id = self.goal_node_id
        for node_id in (start_node_id, goal_node_id):
            if (not isinstance(node_id, (int, np.integer)) or
                    node_id not in self.graph or not 0 <= node_id < len(self.node_coords)):
                return None
            if not self.point_is_clear(self.node_coords[node_id]):
                return None
        if np.array_equal(self.node_coords[start_node_id], self.node_coords[goal_node_id]):
            self.last_path_node_ids = [int(start_node_id)]
            return [self.node_coords[start_node_id].tolist()]

        def heuristic(node_id):
            return math.hypot(
                self.node_coords[node_id][0] - self.node_coords[goal_node_id][0],
                self.node_coords[node_id][1] - self.node_coords[goal_node_id][1])

        open_set = [(heuristic(start_node_id), start_node_id)]
        came_from = {}
        g_score = {start_node_id: 0.0}
        visited = set()

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal_node_id:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start_node_id)
                path.reverse()
                self.last_path_node_ids = [int(node_id) for node_id in path]
                return [self.node_coords[i].tolist() for i in path]

            if current in visited:
                continue
            visited.add(current)

            for neighbor, edge_dist in self.graph.get(current, []):
                if neighbor in visited:
                    continue

                tentative_g = g_score[current] + edge_dist

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    heapq.heappush(open_set, (tentative_g + heuristic(neighbor), neighbor))

        return None  # No path found

    def get_subgoal(self, path, current_idx, lookahead_dist=1500.0):
        """Interpolate arc length forward from ``path[current_idx]``.

        Returns the final waypoint when lookahead exceeds the remaining path,
        or None for invalid input/no following waypoint. Zero-length segments
        are skipped. This geometric path interpolation does NOT guarantee that
        a direct segment from the vessel to the target is clear; use
        ``navigation_subgoal`` for visibility-aware steering guidance.
        """
        points = _as_path(path)
        if (points is None or not isinstance(current_idx, (int, np.integer)) or
                not 0 <= current_idx < len(points) - 1):
            return None
        try:
            remaining = float(lookahead_dist)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(remaining) or remaining < 0:
            return None
        if remaining == 0:
            return points[current_idx].tolist()
        for i in range(current_idx + 1, len(points)):
            start, goal = points[i - 1], points[i]
            delta = goal - start
            segment_length = math.hypot(delta[0], delta[1])
            if segment_length == 0:
                continue
            if remaining <= segment_length:
                return (start + (remaining / segment_length) * delta).tolist()
            remaining -= segment_length
        return points[-1].tolist()

    def navigation_subgoal(self, path, ego_position, current_idx=1,
                           lookahead_dist=400.0):
        """Choose the highest-index remaining waypoint visible from the ego.

        Return ``(target, next_idx)``. The target lies on the clear straight
        segment toward that waypoint, at most ``lookahead_dist`` meters away;
        ``next_idx`` is the chosen waypoint index even when the target is clipped.
        Indices never move backward. If no remaining waypoint is visible (or
        inputs are invalid/exhausted), return ``(None, current_idx)`` so the caller
        can replan rather than cut a blocked corner. Boundary contact is unsafe.

        This checks centerline geometry only, not vessel dynamics or collisions
        with moving obstacles. The caller controls motion and route completion.
        """
        points = _as_path(path)
        ego = _as_position(ego_position)
        if (points is None or ego is None or
                not isinstance(current_idx, (int, np.integer)) or
                not 0 <= current_idx < len(points) or not self.point_is_clear(ego)):
            return None, current_idx
        try:
            lookahead = float(lookahead_dist)
        except (TypeError, ValueError):
            return None, current_idx
        if not math.isfinite(lookahead) or lookahead < 0:
            return None, current_idx

        ego = np.asarray(ego, dtype=float)
        for waypoint_idx in range(len(points) - 1, current_idx - 1, -1):
            waypoint = points[waypoint_idx]
            if not self.segment_is_clear(ego, waypoint):
                continue
            delta = waypoint - ego
            distance = math.hypot(delta[0], delta[1])
            target = waypoint.copy()
            if distance > lookahead:
                target = ego + (lookahead / distance) * delta
            # Check the actual rounded target as well as the full waypoint ray.
            if self.segment_is_clear(ego, target):
                return target.tolist(), waypoint_idx
        return None, current_idx


if __name__ == "__main__":
    print("A* Coastline-Aware Path Planner for Maritime Navigation")
    print("Key Features:")
    print("  • Visibility graph construction with safety margins")
    print("  • A* path planning avoiding land polygons")
    print("  • Waypoint region generation for flexible navigation")
    print("  • Subgoal selection for local planning")
    print()
    print("Usage: Import CoastlineGraphPlanner class for use in inference.py")
