"""Tests for anchor_inspect: each class mirrors a pattern seen in the rendered windows."""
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
    os.environ.setdefault("TRAIN_RL_LIVE_LOG", os.path.join(tempfile.gettempdir(), "t_inspect.log"))
    from avoid_cheap import anchor_diagnostic as D
    from avoid_cheap import anchor_inspect as I


def obstacle(geom, kind=None, oid=1):
    ns = SimpleNamespace(obstacle_id=oid, obstacle_shape=SimpleNamespace(shapely_object=geom))
    if kind is not None:
        ns.obstacle_type = SimpleNamespace(name=kind)
    return ns


EAST = np.array([[700.0 + 50.0 * i, 0.0] for i in range(16)])        # 750 m heading +x, 16 points


@unittest.skipUnless(torch is not None and HAVE_GEO, "torch/shapely unavailable")
class ClassificationTests(unittest.TestCase):
    def test_thin_strip_is_a_thin_crossing(self):
        from shapely.geometry import box
        strip = box(1000.0, -1000.0, 1040.0, 1000.0)                    # 40 m wide, 2 km long
        rows = I.crossed_obstacles([obstacle(strip, "PIER")], EAST)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["overlap_m"], 40.0, places=3)
        self.assertLess(rows[0]["thin_index_m"], 45.0)
        self.assertEqual(rows[0]["obstacle_type"], "PIER")
        cls, decisive = I.classify_window(rows)
        self.assertEqual(cls, "thin_crossing")
        self.assertEqual(decisive["obstacle_index"], 0)

    def test_path_ending_at_the_shore(self):
        from shapely.geometry import box
        shore = box(1440.0, -500.0, 2500.0, 500.0)                      # last waypoint (x=1450) is inside
        cls, d = I.classify_window(I.crossed_obstacles([obstacle(shore)], EAST))
        self.assertEqual(cls, "ends_on_land_edge")
        self.assertLessEqual(d["end_dist_m"], 1.0)
        self.assertEqual(d["obstacle_type"], "unknown")                 # no type attribute

    def test_sailing_inside_a_big_polygon(self):
        from shapely.geometry import box
        cls, d = I.classify_window(I.crossed_obstacles([obstacle(box(0.0, -900.0, 5000.0, 900.0))], EAST))
        self.assertEqual(cls, "inside_land")
        self.assertAlmostEqual(d["overlap_fraction"], 1.0, places=6)

    def test_wide_landmass_crossing_is_other(self):
        from shapely.geometry import box
        mass = box(1000.0, -1000.0, 1090.0, 1000.0)                     # 90 m overlap but not thin (index ~86 m)
        cls, _ = I.classify_window(I.crossed_obstacles([obstacle(mass)], EAST))
        self.assertEqual(cls, "other_crossing")

    def test_no_obstacle_touched(self):
        from shapely.geometry import box
        rows = I.crossed_obstacles([obstacle(box(0.0, 500.0, 100.0, 600.0))], EAST)
        self.assertEqual(rows, [])
        self.assertEqual(I.classify_window(rows), ("none", None))

    def test_stationary_expert_does_not_crash(self):
        from shapely.geometry import box
        still = np.tile(np.array([[10.0, 10.0]]), (16, 1))
        rows = I.crossed_obstacles([obstacle(box(0.0, 0.0, 50.0, 50.0))], still)
        self.assertEqual(len(rows), 1)                                   # a point inside the polygon
        self.assertEqual(rows[0]["end_dist_m"], 0.0)

    def test_hollow_ring_counts_holes_and_is_thin(self):
        from shapely.geometry import Polygon
        ring = Polygon([(1000, -300), (1400, -300), (1400, 300), (1000, 300)],
                       holes=[[(1030, -270), (1370, -270), (1370, 270), (1030, 270)]])
        rows = I.crossed_obstacles([obstacle(ring, "COASTLINE")], EAST)
        self.assertEqual(rows[0]["n_holes"], 1)
        self.assertLess(rows[0]["thin_index_m"], 40.0)                   # a 30 m outline, not a landmass

    def test_summary_counts(self):
        mk = lambda cat, cls, typ="X", thin=10.0, ov=20.0: dict(   # noqa: E731
            category=cat, **{"class": cls}, decisive=None if cls == "none" else
            dict(obstacle_type=typ, thin_index_m=thin, overlap_m=ov))
        s = I.summarize([mk("expert_land", "thin_crossing", "PIER"), mk("expert_land", "thin_crossing", "PIER"),
                         mk("expert_land", "ends_on_land_edge"), mk("start_inside", "inside_land", ov=500.0)])
        self.assertEqual(s["expert_land"]["classes"]["thin_crossing"], 2)
        self.assertAlmostEqual(s["expert_land"]["class_fractions"]["ends_on_land_edge"], 1 / 3)
        self.assertEqual(s["expert_land"]["decisive_obstacle_types"], {"PIER": 2, "X": 1})
        self.assertEqual(s["start_inside"]["decisive_overlap_m_median"], 500.0)
        self.assertIn("thin_crossing", I.format_summary(s))


@unittest.skipUnless(torch is not None and HAVE_GEO, "torch/shapely/rasterio unavailable")
class EndToEndTests(unittest.TestCase):
    def test_cli_with_fake_reader(self):
        from shapely.geometry import box
        from avoid_cheap import test_anchor_visualize as TV
        thin = TV.fake_scenario(TV.straight_path(), box(1100.0, -1000.0, 1140.0, 1000.0), ego_id=7)
        shore = TV.fake_scenario(TV.straight_path(), box(1440.0, -500.0, 2500.0, 500.0), ego_id=9)
        scenarios = {"thin.xml": thin, "shore.xml": shore}
        recs = []
        for name, scen in scenarios.items():
            rec, _ = TV.run_window(scen)
            rec["file"] = name
            recs.append(rec)

        class FakeReader:
            def __init__(self, path):
                self.name = os.path.basename(path)

            def open(self):
                return scenarios[self.name], None

        original = D.CommonOceanFileReader
        D.CommonOceanFileReader = FakeReader
        try:
            with tempfile.TemporaryDirectory() as d:
                rp = os.path.join(d, "records.jsonl")
                with open(rp, "w") as fh:
                    fh.write("\n".join(json.dumps(r, default=str) for r in recs))
                cats = sorted({I.category_of(r) for r in recs})
                rc = I.main(["--scenario-dir", d, "--records", rp, "--categories", " ".join(cats),
                             "--out", os.path.join(d, "out")])
                self.assertEqual(rc, 0)
                with open(os.path.join(d, "out", "inspect_windows.jsonl")) as fh:
                    rows = [json.loads(line) for line in fh]
                classes = {r["file"]: r["class"] for r in rows}
                self.assertEqual(classes["thin.xml"], "thin_crossing")
                self.assertEqual(classes["shore.xml"], "ends_on_land_edge")
                self.assertTrue(os.path.exists(os.path.join(d, "out", "inspect_summary.json")))
                self.assertEqual(I.main(["--scenario-dir", d, "--records", rp, "--categories", "bogus"]), 2)
        finally:
            D.CommonOceanFileReader = original


if __name__ == "__main__":
    unittest.main()
