from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from avoid_cheap.astar_planner import CoastlineGraphPlanner
from avoid_cheap.maritime_raster import (
    buffer_land_for_hull,
    transition_clear_of_forbidden_land,
)
from avoid_cheap.roadmap_inference import _VisibilityRoadmapGuidance


def _obstacle(vertices, obstacle_id=1):
    geometry = Polygon(vertices)
    return SimpleNamespace(
        obstacle_id=obstacle_id,
        obstacle_shape=SimpleNamespace(
            shapely_object=geometry,
            vertices=np.asarray(vertices, dtype=np.float64),
        ),
    )


def _planner(obstacles, *, length=2.0, width=1.0, margin=0.0):
    planner = CoastlineGraphPlanner(
        min_clearance=margin,
        edge_clearance=0.0,
        ego_length=length,
        ego_width=width,
        use_reward_hull_buffer=True,
        open_water_spacing=500.0,
        open_water_margin=1200.0,
        endpoint_connection_radius=1000.0,
        potential_edge_weight=0.0,
    )
    scenario = SimpleNamespace(
        static_obstacles=list(obstacles),
        dynamic_obstacles=[],
    )
    planner.build_graph(scenario)
    return planner


def test_thin_island_crossing_is_rejected_continuously():
    land = Polygon([(-0.05, -2.0), (0.05, -2.0), (0.05, 2.0), (-0.05, 2.0)])
    forbidden = buffer_land_for_hull(land, ego_length_m=0.02, ego_width_m=0.02)

    assert not transition_clear_of_forbidden_land(forbidden, (-2.0, 0.0), (2.0, 0.0))
    assert transition_clear_of_forbidden_land(forbidden, (-2.0, 3.0), (2.0, 3.0))


def test_diagonal_corner_cut_is_rejected_even_when_endpoints_are_clear():
    planner = _planner([_obstacle([(0, 0), (2, 0), (2, 2), (0, 2)])])
    start = np.array([-2.0, -2.0])
    end = np.array([4.0, 4.0])

    assert planner.point_is_clear(start)
    assert planner.point_is_clear(end)
    assert not planner.transition_is_clear(start, end)


def test_full_resolution_obstacle_beyond_model_polyline_cap_blocks_route():
    harmless = [
        _obstacle([(20 + i, 20), (20.5 + i, 20), (20.5 + i, 20.5), (20 + i, 20.5)], i)
        for i in range(20)
    ]
    hidden_from_model_tensor = _obstacle(
        [(-0.2, -4.0), (0.2, -4.0), (0.2, 4.0), (-0.2, 4.0)],
        obstacle_id=999,
    )
    planner = _planner(harmless + [hidden_from_model_tensor], length=0.2, width=0.1)

    assert not planner.transition_is_clear((-4.0, 0.0), (4.0, 0.0))


def test_reward_hull_buffer_and_land_margin_define_forbidden_boundary():
    planner = _planner(
        [_obstacle([(0, -1), (1, -1), (1, 1), (0, 1)])],
        length=4.0,
        width=1.0,
        margin=3.0,
    )

    assert planner.centerline_buffer == pytest.approx(5.0)
    assert not planner.point_is_clear((-5.0, 0.0))
    assert planner.point_is_clear((-5.01, 0.0))


def test_generated_transition_rejection_replans_without_committing_position():
    planner = _planner(
        [_obstacle([(-0.2, -4), (0.2, -4), (0.2, 4), (-0.2, 4)])],
        length=0.2,
        width=0.1,
    )
    guidance = _VisibilityRoadmapGuidance.create(
        planner,
        start_position=np.array([-4.0, 0.0]),
        goal_position=np.array([4.0, 0.0]),
        allow_unroutable_fallback=False,
    )
    committed_before = guidance.last_safe_position.copy()

    assert not planner.transition_is_clear((-4.0, 0.0), (4.0, 0.0))
    replanned = guidance.replan_from((-4.0, 0.0), reason="unsafe_transition")

    assert replanned is not None
    assert guidance.transition_replan_count == 1
    assert np.array_equal(guidance.last_safe_position, committed_before)
    assert all(
        planner.transition_is_clear(left, right)
        for left, right in zip(replanned, replanned[1:])
    )


def test_guidance_fails_closed_when_replanning_is_impossible():
    planner = _planner([], length=0.2, width=0.1)
    guidance = _VisibilityRoadmapGuidance.create(
        planner,
        start_position=np.array([-2.0, 0.0]),
        goal_position=np.array([2.0, 0.0]),
        allow_unroutable_fallback=False,
    )
    planner.plan = lambda *args, **kwargs: None

    assert guidance.replan_from((-1.0, 0.0), reason="unsafe_transition") is None
    planner.segment_is_clear = lambda *args, **kwargs: False
    with pytest.raises(ValueError, match="clearance-safe visibility route"):
        guidance.stage_target((-1.0, 0.0))
