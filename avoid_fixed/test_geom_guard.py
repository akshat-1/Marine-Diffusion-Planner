"""Land checks fail closed (geom_guard): shapely errors are counted and the raw outline is used instead of skipping.

    PYTHONPATH=<parent> python -m unittest avoid_fixed.test_geom_guard
"""
import contextlib
import io
import unittest
from unittest import mock

import numpy as np
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon

from avoid_fixed import buffer_rule, geom_guard


class _Broken:
    """A polygon whose shapely operations raise (as GEOS does on some bad coastlines) but whose raw outline reads."""

    def __init__(self, poly):
        self._p = poly
        self.geom_type = "Polygon"
        self.is_empty = poly.is_empty
        self.exterior = poly.exterior
        self.interiors = poly.interiors
        self.is_valid = True

    def _boom(self, *_a, **_k):
        raise RuntimeError("TopologyException: side location conflict")

    distance = intersects = intersection = buffer = _boom


class _Unreadable:
    geom_type = "Polygon"
    is_empty = False

    @property
    def exterior(self):
        raise RuntimeError("coordinates unavailable")

    def _boom(self, *_a, **_k):
        raise RuntimeError("GEOS error")

    distance = intersects = intersection = _boom


class _Obstacle:
    def __init__(self, geom):
        self.obstacle_shape = type("Shape", (), {"shapely_object": geom})()


def _quiet():
    return contextlib.redirect_stderr(io.StringIO())


class OutlineGeometry(unittest.TestCase):
    def setUp(self):
        geom_guard.reset()

    def test_rings_of_all_polygon_types(self):
        holed = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(4, 4), (6, 4), (6, 6), (4, 6)]])
        multi = MultiPolygon([holed, Polygon([(20, 0), (25, 0), (25, 5)])])
        coll = GeometryCollection([multi, LineString([(0, 0), (1, 1)]), Point(3, 3)])
        self.assertEqual([len(p) for p in geom_guard.polygon_rings(holed)], [2])
        self.assertEqual(len(geom_guard.polygon_rings(multi)), 2)
        self.assertEqual(len(geom_guard.polygon_rings(coll)), 2)
        bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])          # invalid, self-intersecting
        self.assertFalse(bowtie.is_valid)
        self.assertEqual(len(geom_guard.polygon_rings(bowtie)), 1)
        with self.assertRaises(TypeError):
            geom_guard.polygon_rings(object())

    def test_distance_matches_shapely_on_valid_polygons(self):
        rng = np.random.default_rng(0)
        holed = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)], [[(40, 40), (60, 40), (60, 60), (40, 60)]])
        shapes = [holed, MultiPolygon([holed, Polygon([(200, 0), (260, 30), (220, 90)])])]
        for _ in range(20):
            c = rng.uniform(-300, 300, 2)
            r = rng.uniform(20, 120)
            shapes.append(Point(c).buffer(r, 8))
        for shp in shapes:
            for x, y in rng.uniform(-400, 400, (60, 2)):
                self.assertAlmostEqual(geom_guard.outline_distance(shp, x, y), shp.distance(Point(x, y)), places=6)
        self.assertEqual(geom_guard.outline_distance(holed, 50, 50), 10.0)    # inside the hole: 10 m to land
        self.assertEqual(geom_guard.outline_distance(holed, 20, 20), 0.0)

    def test_intersects_matches_shapely_on_valid_polygons(self):
        rng = np.random.default_rng(1)
        land = [Polygon([(0, 0), (100, 0), (100, 100), (0, 100)], [[(40, 40), (60, 40), (60, 60), (40, 60)]]),
                Point(0, 0).buffer(80, 6), Polygon([(0, 0), (300, 0), (150, 5)])]
        agree = 0
        for shp in land:
            for _ in range(300):
                cx, cy = rng.uniform(-150, 350, 2)
                th = rng.uniform(0, np.pi)
                hl, hw = rng.uniform(3, 40), rng.uniform(1, 8)
                corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
                rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                hull = corners @ rot.T + [cx, cy]
                self.assertEqual(geom_guard.outline_intersects(shp, hull), Polygon(hull).intersects(shp))
                agree += 1
        self.assertEqual(agree, 900)
        # a small island entirely inside the hull is a contact
        self.assertTrue(geom_guard.outline_intersects(Point(0, 0).buffer(1, 4), [(-5, -5), (5, -5), (5, 5), (-5, 5)]))

    def test_note_counts_and_prints(self):
        # print, not stderr: the trainers route print into their live log (and other tests may have imported them)
        with mock.patch("avoid_fixed.geom_guard.print", create=True) as fake_print:
            for _ in range(7):
                geom_guard.note("site", RuntimeError("x"))
        self.assertEqual(geom_guard.counts(), {"site": 7})
        self.assertEqual(geom_guard.total(), 7)
        self.assertEqual(fake_print.call_count, geom_guard.PRINT_FIRST)
        self.assertIn("geometry error #1 at site", fake_print.call_args_list[0].args[0])


class LandClearanceRaster(unittest.TestCase):
    KW = dict(cell_size_m=25.0, half_extent_m=1000.0)

    def setUp(self):
        geom_guard.reset()
        self.island = Polygon([(200, -150), (500, -150), (500, 250), (200, 250)])

    def _land(self, obstacles, **kw):
        sdf = buffer_rule.land_clearance_raster(obstacles, (0.0, 0.0), 0.3, **{**self.KW, **kw})
        return sdf.astype(np.float32) < 0

    def _parts_raise_on_clip(self, factory=_Broken):
        """make_valid passes, then the part's own shapely calls raise (as GEOS does on some bad coastlines)."""
        return mock.patch("avoid_fixed.maritime_raster._polygon_parts", side_effect=lambda g: iter([factory(g)]))

    def test_clip_error_keeps_the_land(self):
        ref = self._land([_Obstacle(self.island)])
        with _quiet(), self._parts_raise_on_clip():
            got = self._land([_Obstacle(self.island)])
        self.assertGreater(ref.sum(), 100)
        self.assertGreaterEqual((ref == got).mean(), 0.995)       # same GDAL fill, float-level rotation differences
        self.assertEqual(geom_guard.counts(), {"buffer_rule.land_clearance_raster.clip": 1})

    def test_repair_error_keeps_the_land(self):
        ref = self._land([_Obstacle(self.island)])
        with _quiet(), mock.patch("avoid_fixed.maritime_raster._polygon_parts", side_effect=ValueError("make_valid")):
            got = self._land([_Obstacle(self.island)])
        self.assertGreaterEqual((ref == got).mean(), 0.995)
        self.assertEqual(geom_guard.counts(), {"buffer_rule.land_clearance_raster.repair": 1})

    def test_fallback_respects_the_visible_radius(self):
        ref = self._land([_Obstacle(self.island)], visible_radius_m=300.0)
        with _quiet(), self._parts_raise_on_clip():
            got = self._land([_Obstacle(self.island)], visible_radius_m=300.0)
        self.assertGreater(ref.sum(), 10)
        self.assertLess(got.sum(), self._land([_Obstacle(self.island)]).sum())
        self.assertGreaterEqual((ref == got).mean(), 0.995)

    def test_unreadable_outline_fails_closed(self):
        with _quiet(), self._parts_raise_on_clip(lambda g: _Unreadable()):
            got = self._land([_Obstacle(self.island)], visible_radius_m=300.0)
        self.assertTrue(got.any())
        self.assertIn("buffer_rule.land_clearance_raster.unreadable", geom_guard.counts())

    def test_no_error_no_count(self):
        self._land([_Obstacle(self.island), _Obstacle(Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]))])
        self.assertEqual(geom_guard.total(), 0)


class InferenceLandChecks(unittest.TestCase):
    def setUp(self):
        geom_guard.reset()
        from avoid_fixed import inference_direct
        self.inf = inference_direct
        self.land = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

    def test_point_clear_of_land_does_not_pass_on_error(self):
        with _quiet():
            self.assertFalse(self.inf._point_clear_of_land((50.0, 50.0), [_Obstacle(_Broken(self.land))]))
            self.assertFalse(self.inf._point_clear_of_land((150.0, 50.0), [_Obstacle(_Broken(self.land))]))  # 50 m < 70
            self.assertTrue(self.inf._point_clear_of_land((400.0, 50.0), [_Obstacle(_Broken(self.land))]))
            self.assertFalse(self.inf._point_clear_of_land((400.0, 50.0), [_Obstacle(_Unreadable())]))
        self.assertEqual(geom_guard.counts()["inference_direct._point_clear_of_land"], 4)

    def test_collision_counted_on_error(self):
        ego = self.inf.get_ship_polygon(50.0, -5.0, 0.0, length=40.0, width=10.0)        # overlaps the land edge
        clear = self.inf.get_ship_polygon(50.0, -200.0, 0.0, length=40.0, width=10.0)
        with _quiet():
            self.assertEqual(self.inf.check_collisions_at_step(ego, [_Obstacle(_Broken(self.land))], {}, 1), (1, 0))
            self.assertEqual(self.inf.check_collisions_at_step(clear, [_Obstacle(_Broken(self.land))], {}, 1), (0, 0))
            self.assertEqual(self.inf.check_collisions_at_step(clear, [_Obstacle(_Unreadable())], {}, 1), (1, 0))
        self.assertEqual(geom_guard.counts()["inference_direct.check_collisions_at_step.static"], 3)
        # the normal path is unchanged and counts nothing
        geom_guard.reset()
        self.assertEqual(self.inf.check_collisions_at_step(ego, [_Obstacle(self.land)], {}, 1), (1, 0))
        self.assertEqual(geom_guard.total(), 0)


if __name__ == "__main__":
    unittest.main()
