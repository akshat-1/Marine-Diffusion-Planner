from __future__ import annotations

import numpy as np

from avoid_cheap.anchor_diagnostic import classify_anchor, select_scenario_files
from avoid_cheap.maritime_raster import RasterFieldSpec, geodesic_cost_to_goal, signed_distance_field


def _fields(land: np.ndarray, goal_xy: tuple[float, float]):
    spec = RasterFieldSpec(cell_size_m=1.0, half_extent_m=3.0)
    geodesic, goal_valid = geodesic_cost_to_goal(land, goal_xy, spec)
    sdf = signed_distance_field(land, spec.cell_size_m)
    return spec, geodesic, sdf, goal_valid


def _classify(land: np.ndarray, goal_xy=(2.0, 0.0), *, start_clear_exact=True):
    spec, geodesic, sdf, goal_valid = _fields(land, goal_xy)
    return classify_anchor(
        geodesic=geodesic,
        land_sdf=sdf,
        land_mask=land,
        origin_xy=spec.origin_xy,
        cell_m=spec.cell_size_m,
        goal_xy=goal_xy,
        goal_valid=goal_valid,
        start_clear_exact=start_clear_exact,
        dt=1.0,
        horizon=4,
        v_min=0.1,
        v_max=2.0,
    )


def test_goal_valid_does_not_imply_start_connectivity():
    land = np.zeros((7, 7), dtype=bool)
    land[:, 4] = True
    result = _classify(land, goal_xy=(2.0, 0.0))

    assert result["goal_valid"]
    assert not result["anchor_exists"]
    assert result["failure_stage"] == "start_disconnected"


def test_exact_buffered_land_is_reported_before_other_failure_stages():
    land = np.zeros((7, 7), dtype=bool)
    land[3, 3] = True
    result = _classify(land, start_clear_exact=False)

    assert result["goal_valid"]
    assert result["start_in_buffered_land_exact"]
    assert result["failure_stage"] == "start_in_buffered_land_exact"


def test_clear_connected_grid_produces_an_anchor():
    land = np.zeros((7, 7), dtype=bool)
    result = _classify(land)

    assert result["anchor_exists"]
    assert result["failure_stage"] is None
    assert result["raw_path_clear"]
    assert result["chosen_path_clear"]


def test_reachable_start_with_snapped_goal_is_not_called_disconnected():
    land = np.zeros((7, 7), dtype=bool)
    land[3, 5] = True
    result = _classify(land, goal_xy=(2.0, 0.0))

    assert result["goal_valid"]
    assert result["goal_raster_land"]
    assert result["start_component_reachable"]
    assert not result["anchor_exists"]
    assert result["failure_stage"] == "goal_snap_path_not_clear"


def test_file_selection_is_seeded_and_bounded(tmp_path):
    for index in range(10):
        (tmp_path / f"scenario_{index:02d}.xml").write_text("x", encoding="utf-8")

    first = select_scenario_files(tmp_path, max_files=4, seed=17, selection="random")
    repeated = select_scenario_files(tmp_path, max_files=4, seed=17, selection="random")
    changed = select_scenario_files(tmp_path, max_files=4, seed=18, selection="random")

    assert first == repeated
    assert len(first) == 4
    assert first != changed
