"""Tests for anchor_visualize and the real diagnose_window on small fake scenarios.

The fake scenarios put a block of land between the start and the goal and run through the
REAL raster / SDF / geodesic / exact-geometry code (only the CommonOcean file reader is faked).
"""
import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    if exc.name != "torch":
        raise
    torch = None
try:
    import shapely  # noqa: F401
    import rasterio  # noqa: F401
    import matplotlib  # noqa: F401
    HAVE_GEO = True
except ModuleNotFoundError:  # pragma: no cover - environment-dependent
    HAVE_GEO = False

if torch is not None:
    try:
        import commonocean.common.file_reader  # noqa: F401
    except ModuleNotFoundError:
        for _name in ("commonocean", "commonocean.common", "commonocean.common.file_reader"):
            sys.modules.setdefault(_name, types.ModuleType(_name))
        sys.modules["commonocean.common.file_reader"].CommonOceanFileReader = object
    os.environ.setdefault("TRAIN_RL_LIVE_LOG", os.path.join(tempfile.gettempdir(), "t_viz.log"))
    from avoid_cheap import anchor_diagnostic as D
    from avoid_cheap import anchor_visualize as V
    from avoid_cheap.maritime_raster import RasterFieldSpec

OBS, PRED = 15, 15


def fake_scenario(path_xy, land_box, ego_id=7, length=25.0, width=6.0, dt=10.0):
    """Ship following ``path_xy`` (world metres, one point per step) heading +x; one land polygon."""
    states = [SimpleNamespace(time_step=i, position=np.asarray(p, dtype=float), orientation=0.0)
              for i, p in enumerate(path_xy)]
    ship = SimpleNamespace(
        obstacle_id=ego_id, initial_state=states[0],
        prediction=SimpleNamespace(trajectory=SimpleNamespace(state_list=states[1:])),
        obstacle_type=SimpleNamespace(name="MOTORVESSEL"),
        obstacle_shape=SimpleNamespace(length=length, width=width),
    )
    static = [SimpleNamespace(obstacle_shape=SimpleNamespace(shapely_object=land_box))]
    return SimpleNamespace(dt=dt, dynamic_obstacles=[ship], static_obstacles=static)


def straight_path():
    return [(50.0 * i, 0.0) for i in range(30)]               # local goal ends 750 m ahead of frame 14


def going_around_path():
    # past frame 14 (world x=700) the local x are 50..750; y bulges to +400 around a 300 m-half-height block
    ys_future = [0, 0, 100, 250, 400, 400, 400, 400, 400, 400, 400, 400, 400, 400, 0]
    return [(50.0 * i, 0.0) for i in range(15)] + [(700.0 + 50.0 * (k + 1), y) for k, y in enumerate(ys_future)]


def land_block():
    from shapely.geometry import box
    return box(1100.0, -300.0, 1300.0, 300.0)                 # local x in [400, 600], y in [-300, 300]


def run_window(scenario, with_debug=False):
    ship = scenario.dynamic_obstacles[0]
    found = V.find_window(scenario, ship.obstacle_id, 0, OBS, PRED)
    assert found is not None
    ship, frame, window = found
    dbg = {} if with_debug else None
    rec = D.diagnose_window(
        scenario, ship, frame, window, obs_frames=OBS, pred_frames=PRED, spec=RasterFieldSpec(50.0, 10000.0),
        land_margin_m=25.0, anchor_speed_max=10.0, anchor_jitter_m=0.0,
        rng=np.random.default_rng(0), debug=dbg,
    )
    rec["file"] = "fake.xml"
    return rec, dbg


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class CategoryTests(unittest.TestCase):
    def rec(self, **kw):
        base = dict(hardened_reason="ok", straight_blocked=False, start_in_buffered_land_exact=False,
                    expert_hits_buffered_exact=False, expert_hits_land_exact=False, file="a.xml")
        base.update(kw)
        return base

    def test_all_categories_and_priority(self):
        c = V.category_of
        self.assertEqual(c(self.rec()), "open")
        self.assertEqual(c(self.rec(hardened_reason="start_not_clear", start_in_buffered_land_exact=True,
                                    straight_blocked=True)), "start_inside")
        self.assertEqual(c(self.rec(hardened_reason="start_not_clear", straight_blocked=True)), "raster_artifact")
        self.assertEqual(c(self.rec(straight_blocked=True, hardened_reason="descent_failed",
                                    expert_hits_land_exact=True)), "no_route")       # no_route beats expert_land
        self.assertEqual(c(self.rec(straight_blocked=True, expert_hits_land_exact=True,
                                    expert_hits_buffered_exact=True)), "expert_land")
        self.assertEqual(c(self.rec(straight_blocked=True, expert_hits_buffered_exact=True)), "margin_only")
        self.assertEqual(c(self.rec(straight_blocked=True)), "went_around")
        self.assertEqual(set(V.CATEGORIES), {"raster_artifact", "start_inside", "no_route", "expert_land",
                                             "margin_only", "went_around", "open"})

    def test_select_is_deterministic_and_prefers_distinct_files(self):
        recs = [self.rec(file=f"f{i // 2}.xml", ego_id=i) for i in range(10)]        # 5 files x 2 windows, all "open"
        a = V.select_records(recs, "open", 4, seed=3)
        b = V.select_records(recs, "open", 4, seed=3)
        self.assertEqual([r["ego_id"] for r in a], [r["ego_id"] for r in b])
        self.assertEqual(len({r["file"] for r in a}), 4)                              # distinct files first
        self.assertEqual(len(V.select_records(recs, "open", 8, seed=0)), 8)           # then repeats fill up
        self.assertEqual(V.select_records(recs, "went_around", 3), [])


@unittest.skipUnless(torch is not None and HAVE_GEO, "torch/shapely/rasterio/matplotlib unavailable")
class IntegrationTests(unittest.TestCase):
    def test_expert_straight_through_land(self):
        rec, dbg = run_window(fake_scenario(straight_path(), land_block()), with_debug=True)
        self.assertTrue(rec["straight_blocked"])
        self.assertTrue(rec["expert_hits_land_exact"] and rec["expert_hits_buffered_exact"])
        self.assertEqual(rec["hardened_reason"], "ok")                                # a legal detour exists
        self.assertEqual(V.category_of(rec), "expert_land")
        self.assertAlmostEqual(rec["goal_distance_m"], 750.0, places=3)
        self.assertAlmostEqual(rec["hull_radius_m"], 37.5, places=3)                  # 0.5*25 + 25
        # debug payload: geometry + an anchor path that really goes around the block
        for key in ("local_land", "forbidden", "expert_path", "goal_xy", "anchor_path", "raster_land_mask"):
            self.assertIn(key, dbg)
        self.assertEqual(np.asarray(dbg["expert_path"]).shape, (PRED + 1, 2))
        self.assertGreater(np.abs(np.asarray(dbg["anchor_path"])[:, 1]).max(), 250.0)

    def test_expert_goes_around(self):
        rec, _ = run_window(fake_scenario(going_around_path(), land_block()))
        self.assertTrue(rec["straight_blocked"])
        self.assertFalse(rec["expert_hits_buffered_exact"])
        self.assertFalse(rec["expert_hits_land_exact"])
        self.assertEqual(V.category_of(rec), "went_around")

    def test_debug_hook_does_not_change_the_record(self):
        scen = fake_scenario(straight_path(), land_block())
        plain, _ = run_window(scen, with_debug=False)
        with_dbg, _ = run_window(scen, with_debug=True)
        self.assertEqual(json.dumps(plain, sort_keys=True, default=str),
                         json.dumps(with_dbg, sort_keys=True, default=str))

    def test_open_water_window(self):
        from shapely.geometry import box
        rec, _ = run_window(fake_scenario(straight_path(), box(5000.0, 5000.0, 5100.0, 5100.0)))
        self.assertFalse(rec["straight_blocked"])
        self.assertEqual(V.category_of(rec), "open")

    def test_render_sheet_writes_a_non_blank_png(self):
        items = []
        for path in (straight_path(), going_around_path()):
            rec, dbg = run_window(fake_scenario(path, land_block()), with_debug=True)
            items.append((dbg, rec))
        with tempfile.TemporaryDirectory() as d:
            out = V.render_sheet(items, os.path.join(d, "sheet.png"), cols=2, dpi=60, title="test")
            self.assertTrue(os.path.getsize(out) > 5000)
            import matplotlib.image as mpimg
            img = mpimg.imread(out)
            self.assertGreater(float(np.std(img[..., :3])), 0.05)                     # not a blank canvas
            self.assertEqual(img.shape[1] > img.shape[0] * 0.5, True)

    def test_cli_end_to_end_with_fake_reader(self):
        scenarios = {"a.xml": fake_scenario(straight_path(), land_block(), ego_id=7),
                     "b.xml": fake_scenario(going_around_path(), land_block(), ego_id=9)}
        records = []
        for name, scen in scenarios.items():
            rec, _ = run_window(scen)
            rec["file"] = name
            records.append(rec)

        class FakeReader:
            def __init__(self, path):
                self.name = os.path.basename(path)

            def open(self):
                return scenarios[self.name], None

        original = D.CommonOceanFileReader
        D.CommonOceanFileReader = FakeReader
        try:
            with tempfile.TemporaryDirectory() as d:
                rec_path = os.path.join(d, "records.jsonl")
                with open(rec_path, "w") as fh:
                    fh.write("\n".join(json.dumps(r, default=str) for r in records))
                rc = V.main(["--scenario-dir", d, "--records", rec_path, "--category", "expert_land",
                             "--n", "3", "--out", os.path.join(d, "viz"), "--individual", "--dpi", "50"])
                self.assertEqual(rc, 0)
                self.assertTrue(os.path.exists(os.path.join(d, "viz", "sheet_expert_land.png")))
                self.assertTrue(os.path.exists(os.path.join(d, "viz", "expert_land_01.png")))
                self.assertEqual(V.main(["--scenario-dir", d, "--records", rec_path, "--category", "margin_only",
                                         "--out", os.path.join(d, "v2")]), 1)         # empty category -> rc 1, no crash
        finally:
            D.CommonOceanFileReader = original


if __name__ == "__main__":
    unittest.main()
