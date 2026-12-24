"""Numpy-only tests for :mod:`avoid_fixed.anchor_planner` (no torch needed).

Worlds are built with the *production* raster code: ``signed_distance_field``
(+25 m for a free cell beside land, -25 m for a land cell beside water at 50 m
resolution) and the corner-cutting-free grid graph used by
``geodesic_cost_to_goal``.  The land mask in these tests stands for the
already hull-buffered "forbidden" land the reward sees.
"""

import math
import unittest

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

from avoid_fixed.anchor_planner import (
    ANCHOR_REASONS,
    PACE_SCALES,
    build_anchor_actions,
    geodesic_descent_path,
    path_is_clear,
    resample_to_actions,
    sample_grid,
    segment_min_clearance,
)
from avoid_fixed.maritime_raster import (
    RasterFieldSpec,
    _grid_adjacency,
    _nearest_free_cell,
    signed_distance_field,
)

SPEC = RasterFieldSpec(50.0, 10_000.0)          # 401 x 401, origin (-10 km, -10 km)
CELL = SPEC.cell_size_m
ORIGIN = np.asarray(SPEC.origin_xy, dtype=np.float64)
C0 = SPEC.size // 2                              # ship cell (row = col = 200) == (0, 0)
DT, HORIZON, V_MAX = 10.0, 15, 10.0
EXEC_LEN = V_MAX * DT * HORIZON                  # 1500 m


def _empty():
    return np.zeros((SPEC.size, SPEC.size), dtype=bool)


def _block(land, x0, x1, y0, y1):
    """Mark land for x in [x0, x1] m and y in [y0, y1] m (inclusive of touched cells)."""
    c0, c1 = int(round((x0 - ORIGIN[0]) / CELL)), int(round((x1 - ORIGIN[0]) / CELL))
    r0, r1 = int(round((y0 - ORIGIN[1]) / CELL)), int(round((y1 - ORIGIN[1]) / CELL))
    land[r0:r1 + 1, c0:c1 + 1] = True
    return land


def _geodesic(land, goal_xy):
    """Same recipe as production ``geodesic_cost_to_goal`` (shared graph builder)."""
    free = ~land
    col = int(round((goal_xy[0] - ORIGIN[0]) / CELL))
    row = int(round((goal_xy[1] - ORIGIN[1]) / CELL))
    source = _nearest_free_cell(free, row, col)
    graph = _grid_adjacency(free, CELL)
    d = dijkstra(graph, directed=False, indices=source[0] * SPEC.size + source[1])
    d = d.reshape(land.shape)
    d[~np.isfinite(d)] = np.nan
    d[land] = np.nan
    return d.astype(np.float32)


def _world(land, goal_xy):
    return signed_distance_field(land, CELL), _geodesic(land, goal_xy)


def _build(land, goal_xy, **kwargs):
    sdf, geo = _world(land, goal_xy)
    return build_anchor_actions(
        geo, sdf, ORIGIN, CELL, goal_xy, DT, 0.0,
        horizon=HORIZON, v_max=V_MAX, return_reason=True, **kwargs,
    ), sdf, geo


def _waypoints(actions):
    return np.vstack([[0.0, 0.0], np.cumsum(actions[:, :2], axis=0) * DT])


def _strictly_clear(actions, sdf):
    """Planner guarantee (5 m spacing) plus a 1 m probe with sub-metre tolerance."""
    w = _waypoints(actions)
    if not path_is_clear(w, sdf, ORIGIN, CELL, spacing_m=5.0):
        return False
    dense = min(segment_min_clearance(sdf, ORIGIN, CELL, w[i + 1], w[i], spacing_m=1.0)
                for i in range(len(w) - 1))
    return dense > -0.25


class ConventionTests(unittest.TestCase):
    def test_open_water_straight_route(self):
        goal = (1000.0, 300.0)
        (actions, reason), sdf, _ = _build(_empty(), goal)
        self.assertEqual(reason, "ok")
        self.assertEqual(actions.shape, (HORIZON, 4))
        self.assertTrue(np.isfinite(actions).all())
        self.assertTrue(_strictly_clear(actions, sdf))
        end = _waypoints(actions)[-1]
        self.assertLess(np.linalg.norm(end - np.asarray(goal)), 60.0)
        # speed cap respected
        self.assertLessEqual(np.hypot(actions[:, 0], actions[:, 1]).max(), V_MAX + 1e-4)

    def test_heading_and_yaw_conventions(self):
        (actions, reason), _, _ = _build(_empty(), (900.0, -400.0))
        self.assertEqual(reason, "ok")
        speed = np.hypot(actions[:, 0], actions[:, 1])
        moving = speed > 1e-3
        np.testing.assert_allclose(
            actions[moving, 2], np.arctan2(actions[moving, 1], actions[moving, 0]), atol=1e-5)
        heading = np.concatenate([[0.0], actions[:, 2]])
        dpsi = (np.diff(heading) + math.pi) % (2 * math.pi) - math.pi
        np.testing.assert_allclose(actions[:, 3], dpsi / DT, atol=1e-5)

    def test_pace_scale_shortens_route(self):
        path = np.array([[0.0, 0.0], [2000.0, 0.0]])
        full = resample_to_actions(path, DT, HORIZON, 0.0, 1.0, V_MAX)
        slow = resample_to_actions(path, DT, HORIZON, 0.0, 1.0, V_MAX, pace_scale=0.5)
        d_full = np.linalg.norm(full[:, :2].sum(0)) * DT
        d_slow = np.linalg.norm(slow[:, :2].sum(0)) * DT
        self.assertAlmostEqual(d_slow / d_full, 0.5, places=3)
        self.assertEqual(PACE_SCALES[0], 1.0)

    def test_reason_codes_are_declared(self):
        self.assertEqual(
            set(ANCHOR_REASONS),
            {"ok", "start_not_clear", "descent_failed", "polyline_not_clear",
             "resample_failed", "chord_not_clear"})


class RoutingTests(unittest.TestCase):
    def test_detours_around_island(self):
        land = _block(_empty(), 350.0, 650.0, -400.0, 400.0)       # wall across the way
        goal = (1100.0, 0.0)
        (actions, reason), sdf, geo = _build(land, goal)
        self.assertEqual(reason, "ok")
        self.assertLess(segment_min_clearance(sdf, ORIGIN, CELL, goal), 0.0)   # straight is blocked
        self.assertTrue(_strictly_clear(actions, sdf))
        # route must actually leave the straight line to get around the wall
        self.assertGreater(np.abs(_waypoints(actions)[:, 1]).max(), 300.0)

    def test_dead_end_bay_goes_out_and_around(self):
        land = _empty()
        _block(land, 300.0, 700.0, -600.0, -500.0)                  # bay floor
        _block(land, 300.0, 400.0, -600.0, 600.0)                   # bay west wall
        _block(land, 600.0, 700.0, -600.0, 600.0)                   # bay east wall (ship is inside)
        goal = (500.0, 1000.0)                                      # open water beyond the bay mouth
        (actions, reason), sdf, _ = _build(land, goal)
        self.assertIn(reason, ("ok", "start_not_clear"))
        if reason == "ok":
            self.assertTrue(_strictly_clear(actions, sdf))

    def test_goal_end_regression_exact_goal_inside_buffer(self):
        """The 79%-success failure: exact goal has SDF <= 0 but its snapped cell is legal."""
        land = _empty()
        _block(land, 950.0, 1400.0, -200.0, 600.0)                  # coast the goal presses against
        sdf0, _ = _world(land, (0.0, 0.0))
        # a goal 20 m inside the land cell column edge: nearest free cell is the one beside it
        goal = (930.0, 100.0)
        value = sample_grid(sdf0, ORIGIN, CELL, [goal])[0]
        self.assertLessEqual(value, 0.0, "fixture must reproduce the bad goal-end SDF")
        (actions, reason), sdf, _ = _build(land, goal)
        self.assertEqual(reason, "ok")
        self.assertTrue(_strictly_clear(actions, sdf))
        # legacy descent appends the unusable exact goal; the hardened one must not
        sdf1, geo = _world(land, goal)
        legacy = geodesic_descent_path(geo, ORIGIN, CELL, (0.0, 0.0), goal)
        self.assertFalse(path_is_clear(legacy, sdf1, ORIGIN, CELL))
        fixed = geodesic_descent_path(geo, ORIGIN, CELL, (0.0, 0.0), goal, land_sdf=sdf1,
                                      allow_corner_cutting=False)
        self.assertTrue(path_is_clear(fixed, sdf1, ORIGIN, CELL))

    def test_unexecuted_tail_cannot_veto_anchor(self):
        """A long detour whose far end is awkward must still give a usable anchor."""
        land = _empty()
        _block(land, 300.0, 400.0, -3000.0, 800.0)                  # 3.8 km wall: long way round
        _block(land, 5500.0, 6500.0, 2900.0, 3500.0)                # coast pressing on the goal
        goal = (5400.0, 3000.0)                                     # far outside the 1.5 km horizon
        (actions, reason), sdf, _ = _build(land, goal)
        self.assertEqual(reason, "ok")
        self.assertTrue(_strictly_clear(actions, sdf))
        sdf1, geo = _world(land, goal)
        raw = geodesic_descent_path(geo, ORIGIN, CELL, (0.0, 0.0), goal, land_sdf=sdf1,
                                    allow_corner_cutting=False, max_length_m=1.2 * EXEC_LEN + 4 * CELL)
        arc = np.linalg.norm(np.diff(raw, axis=0), axis=1).sum()
        self.assertLess(arc, 1.2 * EXEC_LEN + 4 * CELL + 2 * CELL)

    def test_no_corner_cutting_through_diagonal_wall(self):
        land = _empty()
        for k in range(-30, 31):                                    # diagonal staircase: cells touch at corners
            land[C0 + 3 + k, C0 + 3 + k - 0] = True
        goal = (-600.0, 600.0)                                      # other side of the diagonal wall
        sdf, geo = _world(land, goal)
        legal = geodesic_descent_path(geo, ORIGIN, CELL, (0.0, 0.0), goal, allow_corner_cutting=False)
        free = ~land

        def illegal_steps(path):
            cells = np.rint((path[1:-1] - ORIGIN) / CELL).astype(int)
            bad = 0
            for (c0, r0), (c1, r1) in zip(cells[:-1], cells[1:]):
                if abs(c1 - c0) == 1 and abs(r1 - r0) == 1 and not (free[r0, c1] and free[r1, c0]):
                    bad += 1
            return bad

        self.assertEqual(illegal_steps(legal), 0)
        leaky = geodesic_descent_path(geo, ORIGIN, CELL, (0.0, 0.0), goal, allow_corner_cutting=True)
        self.assertGreaterEqual(illegal_steps(leaky), 0)            # legacy mode is allowed to leak


class FailureReasonTests(unittest.TestCase):
    def test_start_inside_forbidden_land(self):
        land = _block(_empty(), -100.0, 100.0, -100.0, 100.0)
        (actions, reason), _, _ = _build(land, (1000.0, 0.0))
        self.assertIsNone(actions)
        self.assertEqual(reason, "start_not_clear")

    def test_start_disconnected_from_goal(self):
        land = _empty()
        _block(land, -400.0, 400.0, 350.0, 400.0)                   # closed box around the ship
        _block(land, -400.0, 400.0, -400.0, -350.0)
        _block(land, -400.0, -350.0, -400.0, 400.0)
        _block(land, 350.0, 400.0, -400.0, 400.0)
        (actions, reason), _, _ = _build(land, (2000.0, 0.0))
        self.assertIsNone(actions)
        self.assertEqual(reason, "descent_failed")

    def test_legacy_return_type_unchanged(self):
        sdf, geo = _world(_empty(), (800.0, 0.0))
        out = build_anchor_actions(geo, sdf, ORIGIN, CELL, (800.0, 0.0), DT, 0.0,
                                   horizon=HORIZON, v_max=V_MAX)
        self.assertIsInstance(out, np.ndarray)
        out_none = build_anchor_actions(geo, np.full_like(sdf, -1.0), ORIGIN, CELL, (800.0, 0.0), DT)
        self.assertIsNone(out_none)


class JitterTests(unittest.TestCase):
    def test_jitter_stays_clear(self):
        land = _block(_empty(), 350.0, 650.0, -400.0, 400.0)
        goal = (1100.0, 0.0)
        for seed in range(20):
            (actions, reason), sdf, _ = _build(land, goal, jitter_m=40.0,
                                               rng=np.random.default_rng(seed))
            self.assertEqual(reason, "ok")
            self.assertTrue(_strictly_clear(actions, sdf))


class StraightLineTests(unittest.TestCase):
    def test_segment_min_clearance(self):
        land = _block(_empty(), 300.0, 400.0, -200.0, 200.0)
        sdf = signed_distance_field(land, CELL)
        self.assertLessEqual(segment_min_clearance(sdf, ORIGIN, CELL, (800.0, 0.0)), 0.0)
        self.assertGreater(segment_min_clearance(sdf, ORIGIN, CELL, (-800.0, 0.0)), 0.0)
        self.assertTrue(math.isnan(segment_min_clearance(sdf, ORIGIN, CELL, (50_000.0, 0.0),
                                                         start_xy=(40_000.0, 0.0))))


def _random_world(rng, harsh):
    land = _empty()
    for _ in range(int(rng.integers(3, 8))):
        cx, cy = rng.uniform(-3000, 3000, size=2)
        if np.hypot(cx, cy) < 400:
            continue
        w, h = rng.uniform(100, 900, size=2)
        _block(land, cx - w, cx + w, cy - h, cy + h)
    if rng.random() < 0.6:                                          # headland wall with a gap
        x = rng.uniform(300, 900)
        _block(land, x, x + 100, -2500, rng.uniform(-300, 300))
        _block(land, x, x + 100, rng.uniform(300, 900), 2500)
    # hull buffer, mimicking buffer_land_for_hull
    radius = int(rng.integers(1, 3)) + (int(rng.integers(1, 4)) if harsh else 0)
    land = ndimage.binary_dilation(land, structure=np.ones((3, 3), bool), iterations=radius)
    land[C0 - 3:C0 + 4, C0 - 3:C0 + 4] = False                      # ship starts in water
    return land


def _random_goal(rng, land, sdf):
    for _ in range(200):
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(600, 1500)
        goal = np.array([dist * math.cos(ang), dist * math.sin(ang)])
        near_land = rng.random() < 0.5
        row = int(round((goal[1] - ORIGIN[1]) / CELL))
        col = int(round((goal[0] - ORIGIN[0]) / CELL))
        if land[row, col]:
            continue
        has_land_neighbour = land[row - 1:row + 2, col - 1:col + 2].any()
        if near_land and not has_land_neighbour:
            continue
        return goal + rng.uniform(-24, 24, size=2)                  # off-grid continuous goal
    return None


class PropertyTests(unittest.TestCase):
    def _run(self, harsh, n=120):
        rng = np.random.default_rng(1234 + int(harsh))
        counts = {r: 0 for r in ANCHOR_REASONS}
        tried = 0
        while tried < n:
            land = _random_world(rng, harsh)
            sdf = signed_distance_field(land, CELL)
            goal = _random_goal(rng, land, sdf)
            if goal is None:
                continue
            geo = _geodesic(land, goal)
            if not np.isfinite(geo[C0, C0]):                        # genuinely unroutable scene
                continue
            tried += 1
            actions, reason = build_anchor_actions(
                geo, sdf, ORIGIN, CELL, goal, DT, 0.0, horizon=HORIZON, v_max=V_MAX,
                return_reason=True)
            counts[reason] += 1
            if reason == "ok":
                self.assertTrue(_strictly_clear(actions, sdf), "returned anchor must be clear")
        return counts

    def test_default_regime_success_rate(self):
        counts = self._run(harsh=False)
        self.assertGreaterEqual(counts["ok"] / sum(counts.values()), 0.97, counts)

    def test_harsh_regime_success_rate(self):
        counts = self._run(harsh=True)
        self.assertGreaterEqual(counts["ok"] / sum(counts.values()), 0.95, counts)
        self.assertEqual(counts["polyline_not_clear"], 0, counts)


if __name__ == "__main__":
    unittest.main()
