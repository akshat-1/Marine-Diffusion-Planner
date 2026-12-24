"""Clearance-map input parity (2026-12-23 perception audit, P8).

train_midtrain_v2 feeds the land-map branch the clear_sdf of its dataset, land within --sdf-visible (2 km).  eval_buffer
scores with all land (visible_radius None) and used to pass that scoring raster as the model input too.  It now builds
a second raster, ``land_in_sdf``, with the checkpoint's own training radius.  This checks that ``land_in_sdf`` is
bit-equal to the training raster on real scenes, and that load_model reads the radius from the checkpoint.

Data: SCENARIO_TEST_DIR (default: the scratchpad copy of rollout XMLs with an index cache); skipped if absent.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SCEN = os.environ.get("SCENARIO_TEST_DIR", "/tmp/claude-1000/s/649864577203/scratchpad/realx")


def _ds(visible, land_in=None):
    from avoid_fixed.preparedataset import AISScenarioDataset
    return AISScenarioDataset(SCEN, obs_frames=15, pred_frames=15, max_agents=10, max_polylines=20,
                              map_mode="local_tiles", map_crop_radius_m=2000.0, map_tile_m=300.0,
                              clearance_raster={"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": visible},
                              land_input_raster=land_in)


@pytest.mark.skipif(not os.path.isdir(SCEN), reason="no scenario dir")
def test_eval_input_raster_equals_training_raster():
    ev = _ds(None, {"cell_size_m": 25.0, "half_extent_m": 3000.0, "visible_radius_m": 2000.0})   # eval_buffer
    tr = _ds(2000.0)                                                                             # train_midtrain_v2
    assert len(ev) == len(tr) > 0
    idx = np.random.default_rng(0).choice(len(ev), size=min(40, len(ev)), replace=False)
    n_far = 0
    for i in idx.tolist():
        a, b = ev[i], tr[i]
        assert torch.equal(a["land_in_sdf"], b["clear_sdf"]), i            # model input == training input
        assert "land_in_sdf" not in b                                       # off by default (freeze / train unchanged)
        n_far += int(not torch.equal(a["clear_sdf"], b["clear_sdf"]))      # land 2-3 km away: scoring raster differs
    print(f"{len(idx)} windows: land_in_sdf == training clear_sdf; scoring raster differs in {n_far}")


def test_load_model_reads_training_radius(tmp_path):
    from avoid_fixed.eval_buffer import load_model
    from avoid_fixed.model import DpVlaConfig, DpVlaModel
    cfg = DpVlaConfig(with_encoder=False, hidden_size=512, depth=6, num_heads=8, num_actions=15, dim_action=4,
                      dim_y=12, dim_goal=2, model_type="x_start", kinematic_type="diff")
    m = DpVlaModel(cfg)
    m.add_land_map()
    sd = {k: v.half() for k, v in m.state_dict().items()}                  # smaller file; loaded back as float
    p = tmp_path / "land.pt"
    torch.save({"model": sd, "midtrain_v2": {"sdf_visible": 1500.0}}, p)
    got = load_model(str(p), "model", torch.device("cpu"))
    assert got.has_land_map and got.land_visible_m == 1500.0
    torch.save({"model": sd}, p)                                            # no training args: the 2 km default
    assert load_model(str(p), "model", torch.device("cpu")).land_visible_m == 2000.0
