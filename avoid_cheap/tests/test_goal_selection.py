from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from avoid_cheap.roadmap_inference import (
    MIN_AUTOMATIC_GOAL_DISTANCE,
    _goal_distance_ladder,
    select_open_ocean_far_goal,
)


class _StubPlanner:
    """Minimal planner double: no geometry, explicit reachability predicate."""

    def __init__(self, *, reachable_radius=None, start_clear=True,
                 effective_clearance=200.0):
        self.reachable_radius = reachable_radius
        self.start_clear = start_clear
        self.effective_clearance = effective_clearance
        self.plan_calls = []

    def point_is_clear(self, position):
        return self.start_clear

    def plan(self, start, goal):
        self.plan_calls.append((np.asarray(start, dtype=float), np.asarray(goal, dtype=float)))
        if not self.start_clear:
            return None
        if self.reachable_radius is None:
            return [start, goal]
        distance = float(np.hypot(*(np.asarray(goal, dtype=float) - np.asarray(start, dtype=float))))
        return [start, goal] if distance <= self.reachable_radius else None


class _Ego:
    obstacle_id = 1


def _scenario():
    return SimpleNamespace(dynamic_obstacles=[_Ego()], static_obstacles=[])


def test_goal_distance_ladder_is_strictly_decreasing():
    ladder = _goal_distance_ladder(6000.0)

    assert ladder[0] == 6000.0
    assert ladder[-1] == MIN_AUTOMATIC_GOAL_DISTANCE
    assert all(later < earlier for earlier, later in zip(ladder, ladder[1:]))


def test_goal_distance_ladder_deduplicates_default_floor():
    # A requested minimum already at the floor must not repeat the floor.
    assert _goal_distance_ladder(MIN_AUTOMATIC_GOAL_DISTANCE) == [MIN_AUTOMATIC_GOAL_DISTANCE]


def test_goal_distance_ladder_rejects_invalid_minimum():
    with pytest.raises(ValueError):
        _goal_distance_ladder(0.0)


def test_goal_selection_relaxes_to_reachable_short_goal():
    planner = _StubPlanner(reachable_radius=1500.0)
    start = np.array([0.0, 0.0])

    position, distance, source = select_open_ocean_far_goal(
        _scenario(), _Ego(), start, 0.0,
        min_dist=6000.0, target_dist=8000.0, planner=planner,
    )

    assert distance <= 1500.0
    assert distance > MIN_AUTOMATIC_GOAL_DISTANCE
    assert source == "forward_raycast_projection"
    assert np.allclose(np.asarray(position, dtype=float), np.array([distance, 0.0]))


def test_goal_selection_prefers_requested_distance_when_reachable():
    planner = _StubPlanner()
    start = np.array([0.0, 0.0])

    _, distance, _ = select_open_ocean_far_goal(
        _scenario(), _Ego(), start, 0.0,
        min_dist=6000.0, target_dist=8000.0, planner=planner,
    )

    assert distance == pytest.approx(8000.0)


def test_goal_selection_reports_unclear_start_without_planning():
    planner = _StubPlanner(start_clear=False)

    with pytest.raises(ValueError, match="Initial ego center"):
        select_open_ocean_far_goal(
            _scenario(), _Ego(), np.zeros(2), 0.0,
            min_dist=6000.0, target_dist=8000.0, planner=planner,
        )

    assert planner.plan_calls == []


def test_goal_selection_fails_closed_after_full_relaxation():
    planner = _StubPlanner(reachable_radius=0.0)

    with pytest.raises(ValueError, match="No reachable open-water goal"):
        select_open_ocean_far_goal(
            _scenario(), _Ego(), np.zeros(2), 0.0,
            min_dist=6000.0, target_dist=8000.0, planner=planner,
        )


def test_goal_selection_can_use_traffic_lane_candidates():
    planner = _StubPlanner(reachable_radius=7100.0)
    other = SimpleNamespace(
        obstacle_id=2,
        initial_state=SimpleNamespace(position=np.array([7000.0, 0.0])),
        obstacle_shape=SimpleNamespace(length=10.0, width=4.0),
        prediction=SimpleNamespace(
            trajectory=SimpleNamespace(
                state_list=[SimpleNamespace(position=np.array([7000.0, 0.0]))]
            )
        ),
    )
    scenario = SimpleNamespace(dynamic_obstacles=[_Ego(), other], static_obstacles=[])

    _, distance, source = select_open_ocean_far_goal(
        scenario, _Ego(), np.zeros(2), 0.0,
        min_dist=6000.0, target_dist=8000.0, planner=planner,
    )

    assert source == "open_water_traffic_lane"
    assert distance == pytest.approx(7000.0)
