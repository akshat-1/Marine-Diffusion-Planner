import unittest

import numpy as np

try:
    from shapely.geometry import LineString, Point, Polygon
except ModuleNotFoundError:  # pragma: no cover - environment-dependent
    LineString = Point = Polygon = None

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from avoid_cheap.maritime_raster import build_navigation_rasters
    from avoid_cheap.reward_fn import compute_maritime_rewards


def _trajectory(x=(10.0, 20.0, 30.0), heading=0.0, yaw_rate=0.0):
    points = torch.tensor(x, dtype=torch.float32).reshape(1, -1, 1)
    points = torch.cat((points, torch.zeros_like(points)), dim=-1)
    heading_channel = torch.full((1, points.shape[1], 1), heading)
    yaw_channel = torch.full((1, points.shape[1], 1), yaw_rate)
    return torch.cat((points, heading_channel, yaw_channel), dim=-1)


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class MaritimeRewardTests(unittest.TestCase):
    @staticmethod
    def _grid_tensor(values):
        return torch.as_tensor(values, dtype=torch.float32).unsqueeze(0)

    def test_dt_and_empty_horizon_are_validated(self):
        with self.assertRaises(ValueError):
            compute_maritime_rewards(_trajectory(), torch.zeros(1, 2), dt=0.0)
        with self.assertRaises(ValueError):
            compute_maritime_rewards(torch.empty(1, 0, 4), torch.zeros(1, 2))

    def test_polygon_geometry_and_point_mask(self):
        # The centre of the square is inside; its vertices are all 7.07 m away.
        square = torch.tensor([[[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]]])
        map_mask = torch.zeros(1, 1, dtype=torch.bool)
        points_inside = torch.tensor([[[5.0, 5.0, 0.0, 0.0]]])
        points_outside = torch.tensor([[[30.0, 5.0, 0.0, 0.0]]])
        _, inside = compute_maritime_rewards(
            points_inside,
            torch.zeros(1, 2),
            static_map_lines=square,
            static_map_mask=map_mask,
            return_components=True,
        )
        _, outside = compute_maritime_rewards(
            points_outside,
            torch.zeros(1, 2),
            static_map_lines=square,
            static_map_mask=map_mask,
            return_components=True,
        )
        self.assertLess(float(inside["clearance_min"][0]), 0.0)
        self.assertGreater(float(outside["clearance_min"][0]), 0.0)
        self.assertLess(float(inside["r_land"][0]), float(outside["r_land"][0]))

    def test_static_obstacle_list_uses_polygon_edges(self):
        polygon = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        inside = torch.tensor([[[5.0, 5.0, 0.0, 0.0]]])
        outside = torch.tensor([[[30.0, 5.0, 0.0, 0.0]]])
        _, inside_c = compute_maritime_rewards(
            inside, torch.zeros(1, 2), static_obstacles_list=[polygon], return_components=True
        )
        _, outside_c = compute_maritime_rewards(
            outside, torch.zeros(1, 2), static_obstacles_list=[polygon], return_components=True
        )
        self.assertLess(float(inside_c["clearance_min"]), 0.0)
        self.assertGreater(float(outside_c["clearance_min"]), 0.0)

    def test_padding_does_not_change_traffic_reduction(self):
        pred = _trajectory()
        goal = torch.zeros(1, 2)
        valid_agent = torch.zeros(1, 1, 3, 6)
        valid_agent[..., 0] = 50.0
        valid_agent[..., 2] = -2.0
        valid_agent[..., 4] = 1.0
        one, one_components = compute_maritime_rewards(
            pred,
            goal,
            surrounding_agents=valid_agent,
            return_components=True,
        )

        padded = torch.cat((valid_agent, torch.zeros(1, 1, 3, 6)), dim=1)
        padded_mask = torch.tensor([[False, True]])
        two, two_components = compute_maritime_rewards(
            pred,
            goal,
            surrounding_agents=padded,
            agent_mask=padded_mask,
            return_components=True,
        )
        self.assertTrue(torch.allclose(one, two, atol=1e-5))
        self.assertTrue(torch.allclose(one_components["r_traffic"], two_components["r_traffic"], atol=1e-5))

    def test_heading_channel_not_velocity_course(self):
        # Position/course is identical.  Only the explicit action heading is
        # changed, which changes the ship-domain geometry.
        agents = torch.zeros(1, 1, 3, 6)
        # Close enough for the heading-dependent ship-domain ellipse to be
        # active for one orientation but not the other.
        agents[..., 0] = 150.0
        agents[..., 1] = 100.0
        agents[..., 4] = 1.0
        agents[..., 2] = -1.0
        straight, straight_c = compute_maritime_rewards(
            _trajectory(heading=0.0), torch.zeros(1, 2), surrounding_agents=agents, return_components=True
        )
        turned, turned_c = compute_maritime_rewards(
            _trajectory(heading=torch.pi / 2), torch.zeros(1, 2), surrounding_agents=agents, return_components=True
        )
        self.assertFalse(torch.allclose(straight_c["r_traffic"], turned_c["r_traffic"]))
        self.assertFalse(torch.allclose(straight, turned))

    def test_initial_velocity_is_used_for_first_acceleration(self):
        pred = _trajectory(x=(10.0, 20.0))
        _, from_rest = compute_maritime_rewards(
            pred, torch.zeros(1, 2), initial_velocity=torch.zeros(1, 2), return_components=True
        )
        _, already_moving = compute_maritime_rewards(
            pred, torch.zeros(1, 2), initial_velocity=torch.tensor([[10.0, 0.0]]), return_components=True
        )
        self.assertLess(float(from_rest["r_kinematics"]), float(already_moving["r_kinematics"]))

    def test_initial_heading_is_used_for_first_heading_acceleration(self):
        pred = _trajectory(x=(10.0, 20.0), heading=0.0, yaw_rate=0.0)
        _, aligned = compute_maritime_rewards(
            pred, torch.zeros(1, 2), initial_heading=torch.zeros(1), return_components=True
        )
        _, misaligned = compute_maritime_rewards(
            pred,
            torch.zeros(1, 2),
            initial_heading=torch.full((1,), torch.pi / 2),
            return_components=True,
        )
        self.assertLess(float(misaligned["r_comfort"]), float(aligned["r_comfort"]))

    def test_cpa_and_overtaking_use_convergence(self):
        pred = _trajectory(x=(10.0, 20.0, 30.0))
        closing = torch.zeros(1, 1, 3, 6)
        closing[..., 0] = 50.0
        closing[..., 2] = -10.0
        closing[..., 4] = 1.0
        _, closing_c = compute_maritime_rewards(
            pred, torch.zeros(1, 2), surrounding_agents=closing, return_components=True
        )
        diverging = closing.clone()
        diverging[..., 2] = 10.0
        _, diverging_c = compute_maritime_rewards(
            pred, torch.zeros(1, 2), surrounding_agents=diverging, return_components=True
        )
        self.assertLess(float(closing_c["r_cpa"]), float(diverging_c["r_cpa"]))

        overtaken = closing.clone()
        overtaken[..., 0] = 50.0
        overtaken[..., 2] = 5.0
        _, overtaking_c = compute_maritime_rewards(
            pred, torch.zeros(1, 2), surrounding_agents=overtaken, return_components=True
        )
        self.assertGreater(float(overtaking_c["overtaking_fraction"]), 0.0)

    def test_dense_segment_sampling_detects_crossing_between_waypoints(self):
        # No waypoint lies in the strip, so a waypoint-only reward would miss
        # this crossing. Grid row is y, grid column is x.
        x = torch.linspace(-100.0, 100.0, 9)
        y = torch.linspace(-100.0, 100.0, 9)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        sdf = torch.abs(xx) - 15.0
        pred = torch.tensor([[[-75.0, 0.0, 0.0, 0.0], [75.0, 0.0, 0.0, 0.0]]])
        _, components = compute_maritime_rewards(
            pred,
            torch.tensor([[100.0, 0.0]]),
            land_sdf=sdf.unsqueeze(0),
            raster_origin_xy=torch.tensor([[-100.0, -100.0]]),
            raster_cell_size_m=torch.tensor([25.0]),
            segment_sample_spacing_m=25.0,
            return_components=True,
        )
        self.assertTrue(bool(components["crossing_flag"][0]))
        self.assertLessEqual(float(components["segment_clearance_min"][0]), 0.0)
        self.assertGreater(float(components["penetration_depth_max"][0]), 0.0)

    def test_raster_sdf_takes_precedence_over_compressed_map(self):
        pred = _trajectory(x=(10.0, 20.0))
        safe_sdf = torch.full((1, 5, 5), 500.0)
        fake_land = torch.tensor(
            [[[[0.0, -20.0], [30.0, -20.0], [30.0, 20.0], [0.0, 20.0]]]]
        )
        _, components = compute_maritime_rewards(
            pred,
            torch.zeros(1, 2),
            static_map_lines=fake_land,
            static_map_mask=torch.zeros(1, 1, dtype=torch.bool),
            land_sdf=safe_sdf,
            raster_origin_xy=torch.tensor([[-100.0, -100.0]]),
            raster_cell_size_m=50.0,
            return_components=True,
        )
        self.assertFalse(bool(components["crossing_flag"][0]))
        self.assertEqual(float(components["r_land"][0]), 0.0)

    def test_geodesic_reward_uses_cost_to_go_progress(self):
        x = torch.linspace(-100.0, 100.0, 9)
        y = torch.linspace(-100.0, 100.0, 9)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        geodesic = 100.0 - xx
        safe_sdf = torch.full_like(geodesic, 500.0)
        forward = torch.tensor([[[25.0, 0.0, 0.0, 0.0], [50.0, 0.0, 0.0, 0.0]]])
        backward = torch.tensor([[[-25.0, 0.0, 0.0, 0.0], [-50.0, 0.0, 0.0, 0.0]]])
        kwargs = dict(
            local_goals=torch.tensor([[100.0, 0.0]]),
            land_sdf=safe_sdf.unsqueeze(0),
            geodesic_cost=geodesic.unsqueeze(0),
            raster_origin_xy=torch.tensor([[-100.0, -100.0]]),
            raster_cell_size_m=25.0,
            return_components=True,
        )
        _, forward_c = compute_maritime_rewards(forward, **kwargs)
        _, backward_c = compute_maritime_rewards(backward, **kwargs)
        self.assertGreater(float(forward_c["r_geodesic"]), 0.0)
        self.assertLess(float(backward_c["r_geodesic"]), 0.0)
        self.assertGreater(
            float(forward_c["geodesic_progress_m"]),
            float(backward_c["geodesic_progress_m"]),
        )


@unittest.skipUnless(
    torch is not None and Polygon is not None,
    "PyTorch and Shapely are required",
)
class RasterGeometryValidationTests(unittest.TestCase):
    class _Shape:
        def __init__(self, polygon):
            self.shapely_object = polygon

    class _Obstacle:
        def __init__(self, polygon):
            self.obstacle_shape = RasterGeometryValidationTests._Shape(polygon)

    def test_random_point_sdf_sign_and_error_against_exact_shapely(self):
        land = Polygon([(-180.0, -130.0), (170.0, -110.0), (140.0, 160.0), (-160.0, 140.0)])
        raster = build_navigation_rasters(
            [self._Obstacle(land)],
            anchor_xy=(0.0, 0.0),
            anchor_heading=0.0,
            goal_xy_local=(400.0, 0.0),
            ego_length_m=0.0,
            ego_width_m=0.0,
            cell_size_m=10.0,
            half_extent_m=500.0,
            compute_geodesic=False,
        )
        rng = np.random.default_rng(7)
        points = rng.uniform(-450.0, 450.0, size=(500, 2))
        # Avoid the narrow boundary band where conservative all-touched cells
        # intentionally trade metric precision for no false-negative crossings.
        exact = np.asarray([
            (-land.boundary.distance(Point(*point)) if land.covers(Point(*point))
             else land.distance(Point(*point)))
            for point in points
        ])
        keep = np.abs(exact) >= 20.0
        points = points[keep]
        exact = exact[keep]
        # Query one waypoint at a time so the public clearance diagnostic
        # directly exposes that point's interpolated SDF value.
        sampled = []
        for point in points:
            one = torch.tensor([[[point[0], point[1], 0.0, 0.0]]], dtype=torch.float32)
            _, one_c = compute_maritime_rewards(
                one,
                torch.tensor([[400.0, 0.0]]),
                land_sdf=torch.from_numpy(raster["land_sdf"]).unsqueeze(0),
                raster_origin_xy=torch.from_numpy(raster["origin_xy"]).unsqueeze(0),
                raster_cell_size_m=float(raster["cell_size_m"]),
                return_components=True,
            )
            sampled.append(float(one_c["clearance_min"]))
        sampled = np.asarray(sampled)
        self.assertTrue(np.array_equal(sampled < 0.0, exact < 0.0))
        self.assertLess(float(np.percentile(np.abs(sampled - exact), 95)), 20.0)

    def test_crossing_flags_match_exact_buffered_geometry(self):
        land = Polygon([(-35.0, -200.0), (35.0, -200.0), (35.0, 200.0), (-35.0, 200.0)])
        hull_radius = 10.0
        buffered = land.buffer(hull_radius, join_style=2)
        raster = build_navigation_rasters(
            [self._Obstacle(land)],
            anchor_xy=(-300.0, 0.0),
            anchor_heading=0.0,
            goal_xy_local=(600.0, 0.0),
            ego_length_m=2.0 * hull_radius,
            ego_width_m=5.0,
            cell_size_m=10.0,
            half_extent_m=700.0,
        )
        rng = np.random.default_rng(11)
        endpoints = rng.uniform([-250.0, -300.0], [650.0, 300.0], size=(120, 2))
        predictions = torch.zeros((len(endpoints), 1, 4), dtype=torch.float32)
        predictions[:, 0, :2] = torch.from_numpy(endpoints.astype(np.float32))
        exact = np.asarray([
            LineString([(-300.0, 0.0), tuple(point + np.array([-300.0, 0.0]))]).intersects(buffered)
            for point in endpoints
        ])
        _, components = compute_maritime_rewards(
            predictions,
            torch.from_numpy(endpoints.astype(np.float32)),
            land_sdf=torch.from_numpy(raster["land_sdf"]).unsqueeze(0).expand(len(endpoints), -1, -1),
            raster_origin_xy=torch.from_numpy(raster["origin_xy"]).unsqueeze(0).expand(len(endpoints), -1),
            raster_cell_size_m=float(raster["cell_size_m"]),
            segment_sample_spacing_m=10.0,
            return_components=True,
        )
        observed = components["crossing_flag"].cpu().numpy()
        false_negatives = np.count_nonzero(exact & ~observed)
        self.assertEqual(false_negatives, 0)
        self.assertGreater(float(np.mean(observed == exact)), 0.95)


if __name__ == "__main__":
    unittest.main()
