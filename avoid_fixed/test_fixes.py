"""Tests for the avoid_fixed RL / map fixes (no GPU, no scenario data)."""

import os
import tempfile
import types
import unittest

import numpy as np
import torch

os.environ.setdefault("TRAIN_RL_LIVE_LOG", os.path.join(tempfile.gettempdir(), "avoid_fixed_test.log"))

from avoid_fixed import train_rl as T                                      # noqa: E402
from avoid_fixed.scene_flags import SCENE_CATEGORIES, categorize           # noqa: E402

try:
    import shapely  # noqa: F401
    from avoid_fixed import preparedataset as P
    HAVE_SHAPELY = True
except Exception:                                                          # pragma: no cover
    HAVE_SHAPELY = False


def _obstacle(coords, oid):
    from shapely.geometry import Polygon
    poly = Polygon(coords)
    return types.SimpleNamespace(obstacle_id=oid, obstacle_shape=types.SimpleNamespace(shapely_object=poly))


class SceneMixTests(unittest.TestCase):
    def test_sampler_deterministic_and_weighted(self):
        pools = {"open": np.arange(0, 1000), "clean_detour": np.arange(5000, 5010), "start_inside": np.arange(9000, 9100)}
        weights = {"open": 0.5, "clean_detour": 0.5}
        a = list(T.SceneMixSampler(pools, weights, 4000, seed=1, rank=0))
        b = list(T.SceneMixSampler(pools, weights, 4000, seed=1, rank=0))
        c = list(T.SceneMixSampler(pools, weights, 4000, seed=1, rank=1))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        a = np.asarray(a)
        self.assertFalse(((a >= 9000) & (a < 9100)).any(), "unweighted pool must never be drawn")
        frac = ((a >= 5000) & (a < 5010)).mean()
        self.assertAlmostEqual(frac, 0.5, delta=0.05)
        s = T.SceneMixSampler(pools, weights, 100, seed=1, rank=0)
        s.set_epoch(3)
        self.assertNotEqual(list(s)[:20], a[:20].tolist())

    def test_parse_mix(self):
        self.assertEqual(T._parse_mix("open:1,clean_detour:2"), {"open": 1.0, "clean_detour": 2.0})
        with self.assertRaises(ValueError):
            T._parse_mix("bogus:1")
        with self.assertRaises(ValueError):
            T._parse_mix("open:0")

    def test_label_pools_holdout_is_file_level(self):
        n = 400
        files = [f"scenario_{i // 4:06d}.xml" for i in range(n)]           # 4 windows per file
        ds = types.SimpleNamespace(index_map=[{"file_path": "/x/" + f} for f in files])
        ds.__len__ = lambda: n
        cat = categorize(np.arange(n) % 3 == 0, np.arange(n) % 7 == 0, np.arange(n) % 2 == 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "l.npz")
            np.savez(path, index=np.arange(n), category=cat, categories=np.asarray(SCENE_CATEGORIES),
                     dataset_len=np.int64(n))

            class DS(list):
                pass
            dsl = DS(range(n))
            dsl.index_map = ds.index_map
            train, held, counts = T._load_label_pools(path, dsl, 0.3)
        train_files = {files[i] for p in train.values() for i in p}
        held_files = {files[i] for p in held.values() for i in p}
        self.assertFalse(train_files & held_files)
        self.assertEqual(sum(a + b for a, b in counts.values()), n)
        self.assertGreater(len(held_files), 0)

    def test_allreduce_passthrough_and_bc_loss_zero_at_target(self):
        d = {"a": 1.0}
        self.assertIs(T._allreduce_numeric(d, "cpu", False), d)
        norm = types.SimpleNamespace(mean=torch.tensor([0, 0, 3.5, 0, 0, 0, 0.0]),
                                     std=torch.tensor([100, 100, 3.0, 1, 1, 0.05, 0.5]), eps=1e-6)
        from avoid_fixed.utils import normalized_velocity_to_physical_waypoints
        act = torch.randn(3, 15, 4) * 0.3
        dt = torch.full((3,), 10.0)
        wpt = normalized_velocity_to_physical_waypoints(act, norm, dt, detach_window_size=3)
        loss = T._bc_per_sample_loss(act, act, norm, dt, wpt, wpt[:, -1])
        self.assertTrue(torch.allclose(loss, torch.zeros(3), atol=1e-6))
        self.assertGreater(float(T._bc_per_sample_loss(act + 0.1, act, norm, dt, wpt, wpt[:, -1]).min()), 0.0)


@unittest.skipUnless(HAVE_SHAPELY, "needs shapely")
class MapBuilderTests(unittest.TestCase):
    def setUp(self):
        # Long thin coastline stroke (8 km) 150 m north of the ship + a small far island.
        self.statics = [
            _obstacle([(-4000, 150), (4000, 150), (4000, 190), (-4000, 190)], 1),
            _obstacle([(3000, -3000), (3100, -3000), (3100, -2900), (3000, -2900)], 2),
        ]

    def test_ring_mode_matches_legacy_construction(self):
        lines, mask, pmask = P.build_map_polylines(self.statics, 10.0, -5.0, 0.3, mode="ring")
        legacy = []
        for ob in self.statics:
            for closed in P._shape_polygon_parts(ob.obstacle_shape):
                d = float(np.min(np.linalg.norm(closed - np.asarray([10.0, -5.0]), axis=1)))
                legacy.append((d, ob.obstacle_id, P.resample_closed_polygon(closed, 20)))
        legacy.sort(key=lambda x: (x[0], x[1]))
        ds = P.AISScenarioDataset.__new__(P.AISScenarioDataset)
        for k, (_, _, (sampled, smask)) in enumerate(legacy):
            ref = np.stack([ds._transform_to_egocentric(np.array([p[0], p[1], 0, 0, 0, 0], np.float32),
                                                        10.0, -5.0, 0.3)[:2] for p in sampled])
            np.testing.assert_allclose(lines[k], ref, atol=1e-3)
            np.testing.assert_array_equal(pmask[k], smask)
        self.assertEqual(int((~mask).sum()), len(legacy))

    def test_local_tiles_resolve_the_nearby_coast(self):
        ring, rmask, rpmask = P.build_map_polylines(self.statics, 0.0, 0.0, 0.0, mode="ring")
        tiles, tmask, tpmask = P.build_map_polylines(self.statics, 0.0, 0.0, 0.0, mode="local_tiles",
                                                     crop_radius_m=2000.0, tile_m=300.0)
        self.assertEqual(tiles.shape, (20, 20, 2))
        self.assertGreater(int((~tmask).sum()), 5)
        pts = tiles[~tmask][~tpmask[~tmask]]
        self.assertLessEqual(float(np.linalg.norm(pts, axis=1).max()), 2000.0 + 300.0 * 1.4143)
        # Points near the ship: the tile encoding has many within 500 m, the ring encoding ~none.
        near_tiles = (np.linalg.norm(pts, axis=1) <= 500).sum()
        ring_pts = ring[~rmask][~rpmask[~rmask]]
        near_ring = (np.linalg.norm(ring_pts, axis=1) <= 500).sum()
        self.assertGreater(near_tiles, 20)
        self.assertLess(near_ring, 5)
        # Far island (>2 km) is not in the tile encoding.
        self.assertFalse(((pts[:, 0] > 2900) & (pts[:, 1] < -2800)).any())

    def test_local_tiles_empty_without_land(self):
        tiles, tmask, _ = P.build_map_polylines([], 0.0, 0.0, 0.0, mode="local_tiles")
        self.assertTrue(tmask.all())
        with self.assertRaises(ValueError):
            P.build_map_polylines([], 0.0, 0.0, 0.0, mode="bogus")


if __name__ == "__main__":
    unittest.main()


class WeightSpaceTests(unittest.TestCase):
    def test_task_arithmetic(self):
        from avoid_fixed import weight_space as W
        base = {"decoder.a": torch.zeros(3), "enc.b": torch.ones(2), "step": torch.tensor(5)}
        src = {"decoder.a": torch.ones(3), "enc.b": torch.ones(2) * 3, "step": torch.tensor(9)}
        out, _ = W.combine(base, [src], [0.5])
        self.assertTrue(torch.allclose(out["decoder.a"], torch.full((3,), 0.5)))
        self.assertTrue(torch.allclose(out["enc.b"], torch.full((2,), 2.0)))
        self.assertEqual(int(out["step"]), 5)                       # integer buffers come from the base
        out, _ = W.combine(base, [src], [-1.0], only_prefix="decoder")
        self.assertTrue(torch.allclose(out["decoder.a"], torch.full((3,), -1.0)))
        self.assertTrue(torch.allclose(out["enc.b"], torch.ones(2)))  # outside the prefix: untouched
        soup, _ = W.combine(base, [src, base], [0.5, 0.5])
        self.assertTrue(torch.allclose(soup["decoder.a"], torch.full((3,), 0.5)))
        with self.assertRaises(ValueError):
            W.combine(base, [{"decoder.a": torch.ones(3)}], [1.0])


@unittest.skipUnless(HAVE_SHAPELY, "needs shapely")
class SafeDistanceTests(unittest.TestCase):
    def test_finite_and_nan_fallback(self):
        from shapely.geometry import Point, Polygon, GeometryCollection
        sq = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        self.assertAlmostEqual(P._safe_distance(sq, Point(20, 5)), 10.0)
        # a collection with an empty member: per-part fallback must still find the polygon
        gc = GeometryCollection([sq, Polygon()])
        d = P._safe_distance(gc, Point(20, 5))
        self.assertTrue(np.isfinite(d))
        self.assertAlmostEqual(d, 10.0)

    def test_expert_check_conservative_on_unknown(self):
        from unittest import mock
        st = [_obstacle([(65, 17), (70, 17), (70, 20), (65, 20)], 1)]   # inside the bbox, ~22.7 m away
        path = np.array([[0.0, 0.0], [50.0, 0.0]])
        self.assertTrue(P.expert_path_clear_exact(st, path, 20.0, 5.0, margin_m=10.0))      # 22.7 m > 20 m
        self.assertFalse(P.expert_path_clear_exact(st, np.array([[0.0, 0.0], [60.0, 10.0]]), 20.0, 5.0, margin_m=10.0))
        with mock.patch.object(P, "_safe_distance", return_value=float("nan")):
            self.assertFalse(P.expert_path_clear_exact(st, path, 20.0, 5.0, margin_m=10.0))


class StateSignTests(unittest.TestCase):
    """Contract 6: scenario sway (+starboard) and yaw rate (+clockwise) are read as +port / +CCW."""

    @staticmethod
    def _generator_state(hdg_nautical_deg, cog_nautical_deg, sog, yaw_nautical=0.0):
        # exactly scenerio_gen/aisdatageneratoroffline.py (lines ~194-202, 667)
        drift = np.deg2rad(cog_nautical_deg - hdg_nautical_deg)
        return types.SimpleNamespace(position=np.zeros(2), orientation=np.deg2rad((90.0 - hdg_nautical_deg) % 360.0),
                                     velocity=sog * np.cos(drift), velocity_y=sog * np.sin(drift), yaw_rate=yaw_nautical)

    @unittest.skipUnless(HAVE_SHAPELY, "preparedataset needs shapely")
    def test_velocity_points_along_course_over_ground(self):
        for hdg, cog in ((30.0, 40.0), (30.0, 18.0), (350.0, 5.0), (200.0, 170.0)):
            f = P.AISScenarioDataset._extract_state_features(None, self._generator_state(hdg, cog, 5.0))
            course_math = np.rad2deg(np.arctan2(f[3], f[2]))
            want = (90.0 - cog + 180.0) % 360.0 - 180.0
            self.assertAlmostEqual(((course_math - want + 180.0) % 360.0) - 180.0, 0.0, places=4, msg=(hdg, cog))
            self.assertAlmostEqual(float(np.hypot(f[2], f[3])), 5.0, places=4)

    @unittest.skipUnless(HAVE_SHAPELY, "preparedataset needs shapely")
    def test_yaw_rate_matches_orientation_change(self):
        # turning to starboard: nautical heading increases, math orientation decreases -> r < 0
        f = P.AISScenarioDataset._extract_state_features(None, self._generator_state(30.0, 30.0, 5.0, yaw_nautical=0.01))
        self.assertLess(f[5], 0.0)

    def test_contract_rejects_mirrored_checkpoint(self):
        from avoid_fixed import checkpoint_contract as C
        self.assertEqual(C.CONTRACT_VERSION, 6)
        self.assertIn("state_sign_convention", C.checkpoint_metadata())
        old = C.checkpoint_metadata(); old["contract_version"] = 5; old.pop("state_sign_convention")
        with self.assertRaisesRegex(ValueError, "MIRRORED"):
            C.validate_checkpoint({"checkpoint_contract": old})

    def test_legacy_switch(self):
        import subprocess, sys
        code = ("from avoid_fixed import checkpoint_contract as C;"
                "print(C.CONTRACT_VERSION, C.SCENARIO_SWAY_SIGN, C.SCENARIO_YAW_RATE_SIGN, 'state_sign_convention' in C.checkpoint_metadata())")
        env = dict(os.environ, AVOID_FIXED_STATE_SIGNS="legacy_mirrored")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.split(), ["5", "1.0", "1.0", "False"])
