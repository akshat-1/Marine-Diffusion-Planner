"""Tests for the anchor/diagnostic helpers added to the RL trainers (CPU, tiny tensors)."""
import os
import sys
import tempfile
import types
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    # The trainers import the dataset module, which imports commonocean at import
    # time.  None of the helpers under test touch it, so a stub is enough when the
    # real package is not installed.
    try:
        import commonocean.common.file_reader  # noqa: F401
    except ModuleNotFoundError:
        for _name in ("commonocean", "commonocean.common", "commonocean.common.file_reader"):
            sys.modules.setdefault(_name, types.ModuleType(_name))
        sys.modules["commonocean.common.file_reader"].CommonOceanFileReader = object
    os.environ.setdefault("TRAIN_RL_LIVE_LOG", os.path.join(tempfile.gettempdir(), "t_rl2.log"))
    os.environ.setdefault("TRAIN_RL_FIX_LIVE_LOG", os.path.join(tempfile.gettempdir(), "t_rlfix.log"))
    from avoid_cheap import test_anchor_planner as W
    from avoid_cheap import train_rl2, train_rl_fix
    from avoid_cheap import anchor_diagnostic


def _batch_tensors(lands, goals):
    sdfs, geos, valid = [], [], []
    for land, goal in zip(lands, goals):
        sdf, geo = W._world(land, goal)
        sdfs.append(sdf)
        geos.append(geo)
        valid.append(True)
    b = len(lands)
    return dict(
        sdf=torch.from_numpy(np.stack(sdfs)),
        geo=torch.from_numpy(np.stack(geos)),
        origin=torch.tensor(np.tile(W.ORIGIN, (b, 1)), dtype=torch.float32),
        cell=torch.full((b,), W.CELL),
        valid=torch.tensor(valid),
        goal=torch.tensor(np.asarray(goals), dtype=torch.float32),
        dt=torch.full((b,), W.DT),
        heading=torch.zeros(b),
    )


class _Norm:
    def __init__(self):
        self.mean = torch.tensor([0.0, 0.0, 2.0, 0.5, 0.0, 0.0, 0.0])
        self.std = torch.tensor([1.0, 1.0, 4.0, 3.0, 0.8, 0.02, 1.0])
        self.eps = 1e-6


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class TrainerHelperTests(unittest.TestCase):
    def setUp(self):
        wall = W._block(W._empty(), 350.0, 650.0, -400.0, 400.0)
        boxed = W._empty()
        for args in ((-400, 400, 350, 400), (-400, 400, -400, -350),
                     (-400, -350, -400, 400), (350, 400, -400, 400)):
            W._block(boxed, *map(float, args))
        inside = W._block(W._empty(), -100.0, 100.0, -100.0, 100.0)
        self.lands = [W._empty(), wall, boxed, inside]
        self.goals = [(1000.0, 200.0), (1100.0, 0.0), (2000.0, 0.0), (1000.0, 0.0)]
        self.t = _batch_tensors(self.lands, self.goals)

    def _flags(self, module):
        t = self.t
        return module._scene_geometry_flags(t["sdf"], t["origin"], t["cell"], t["goal"])

    def test_scene_flags_both_trainers(self):
        for module in (train_rl2, train_rl_fix):
            blocked, start_bad, goal_bad = self._flags(module)
            self.assertEqual(blocked.tolist(), [False, True, True, True], module.__name__)
            self.assertEqual(start_bad.tolist(), [False, False, False, True], module.__name__)
            self.assertEqual(goal_bad.tolist(), [False, False, False, False], module.__name__)

    def test_build_anchor_batch_returns_reasons_and_normalised_actions(self):
        t, norm = self.t, _Norm()
        for module in (train_rl2, train_rl_fix):
            out, exists, reasons = module._build_anchor_batch(
                t["geo"], t["sdf"], t["origin"], t["cell"], t["valid"], t["goal"], t["dt"],
                t["heading"], norm, horizon=15, jitter_m=0.0, v_max=10.0,
                rng=np.random.default_rng(0))
            self.assertEqual(reasons, ["ok", "ok", "descent_failed", "start_not_clear"])
            self.assertEqual(exists.tolist(), [True, True, False, False])
            self.assertEqual(tuple(out.shape), (4, 15, 4))
            # unnormalising must give physical actions that respect the speed cap
            phys = out[0] * (norm.std[2:6] + norm.eps) + norm.mean[2:6]
            self.assertLessEqual(float(phys[:, :2].norm(dim=-1).max()), 10.0 + 1e-3)

    def test_invalid_goal_reason(self):
        t, norm = self.t, _Norm()
        valid = torch.tensor([False, True, True, True])
        _, exists, reasons = train_rl2._build_anchor_batch(
            t["geo"], t["sdf"], t["origin"], t["cell"], valid, t["goal"], t["dt"],
            t["heading"], norm, horizon=15, jitter_m=0.0, v_max=10.0,
            rng=np.random.default_rng(0))
        self.assertEqual(reasons[0], "goal_invalid")
        self.assertFalse(bool(exists[0]))

    def test_cli_default_blocked_prob(self):
        import inspect
        for module in (train_rl2, train_rl_fix):
            self.assertIn("--anchor-blocked-prob", inspect.getsource(module))


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class ExpertAwareHelperTests(unittest.TestCase):
    """_expert_clear_flags / _anchor_detour_ratio / _filter_anchors and the new diagnostic keys."""

    def setUp(self):
        wall = W._block(W._empty(), 350.0, 450.0, -400.0, 400.0)                      # 100 m thick, +-400 m tall
        inside = W._block(W._empty(), -100.0, 100.0, -100.0, 100.0)
        self.lands = [W._empty(), wall, wall, inside]
        self.goals = [(1000.0, 0.0), (1100.0, 0.0), (1100.0, 0.0), (1000.0, 0.0)]
        self.t = _batch_tensors(self.lands, self.goals)
        east = lambda n: torch.tensor([[50.0 * (k + 1), 0.0] for k in range(n)])      # noqa: E731
        ys = [0, 0, 0, 250, 500, 500, 500, 500, 500, 500, 500, 300, 100, 0, 0]       # up and over the wall, then back
        around = torch.tensor([[50.0 * (k + 1), float(y)] for k, y in enumerate(ys)])
        # scene 0 open water, scene 1 expert goes THROUGH the wall, scene 2 expert goes AROUND, scene 3 starts inside land
        self.expert = torch.stack([east(15), east(15), around, east(15)])

    def test_expert_clear_flags_both_trainers(self):
        for module in (train_rl2, train_rl_fix):
            clear = module._expert_clear_flags(self.t["sdf"], self.t["origin"], self.t["cell"], self.expert)
            self.assertEqual(clear.tolist(), [True, False, True, False], module.__name__)

    def test_expert_clear_rejects_nan_paths(self):
        bad = self.expert.clone()
        bad[0, 3, 0] = float("nan")
        clear = train_rl2._expert_clear_flags(self.t["sdf"], self.t["origin"], self.t["cell"], bad)
        self.assertFalse(bool(clear[0]))

    def test_detour_ratio(self):
        ratio = train_rl2._anchor_detour_ratio(self.t["geo"], self.t["origin"], self.t["cell"], self.t["goal"])
        self.assertAlmostEqual(float(ratio[0]), 1.0, delta=0.1)                      # open water: ~straight
        self.assertGreater(float(ratio[1]), 1.15)                                   # wall: a real detour
        self.assertLess(float(ratio[1]), 3.0)
        # start inside land: the start cell has no route -> NaN
        self.assertTrue(bool(torch.isnan(ratio[3])) or float(ratio[3]) > 0)

    def test_filter_anchors(self):
        exists = torch.tensor([True, True, True, False])
        reasons = ["ok", "ok", "ok", "start_not_clear"]
        clear = torch.tensor([True, False, True, False])
        ratio = torch.tensor([1.0, 1.2, 8.0, float("nan")])
        for module in (train_rl2, train_rl_fix):
            keep, rs = module._filter_anchors(exists, reasons, expert_clear=clear, detour_ratio=ratio,
                                              skip_expert_infeasible=False, max_detour_ratio=3.0)
            self.assertEqual(keep.tolist(), [True, True, False, False])
            self.assertEqual(rs, ["ok", "ok", "detour_too_long", "start_not_clear"])
            keep, rs = module._filter_anchors(exists, reasons, expert_clear=clear, detour_ratio=ratio,
                                              skip_expert_infeasible=True, max_detour_ratio=3.0)
            self.assertEqual(keep.tolist(), [True, False, False, False])
            self.assertEqual(rs, ["ok", "expert_infeasible", "detour_too_long", "start_not_clear"])
            keep, rs = module._filter_anchors(exists, reasons, expert_clear=clear, detour_ratio=ratio,
                                              skip_expert_infeasible=False, max_detour_ratio=0.0)   # both off
            self.assertEqual(keep.tolist(), exists.tolist())
            self.assertEqual(rs, reasons)
        self.assertEqual(exists.tolist(), [True, True, True, False])                # input not mutated

    def test_diagnostics_with_expert_clear_and_new_reasons(self):
        import collections
        T = lambda x, dt=torch.bool: torch.tensor(x, dtype=dt)  # noqa: E731
        for module in (train_rl2, train_rl_fix):
            stats = collections.defaultdict(float)
            rc, rb, rd = (collections.defaultdict(float) for _ in range(3))
            module._update_scene_diagnostics(
                stats, rc, rb, rd,
                blocked=T([False, True, True, True]), start_unclear=T([False, False, False, True]),
                goal_unclear=T([False, False, False, False]), anchor_exists=T([True, True, False, False]),
                anchor_safe=T([True, True, False, False]), policy_safe_count=T([4, 0, 0, 0], torch.long),
                anchor_inject=T([False, True, False, False]),
                policy_crossing=torch.tensor([0.0, 1.0, 0.5, 1.0]),
                anchor_reasons=["ok", "ok", "expert_infeasible", "detour_too_long"],
                expert_clear=T([True, True, False, False]),
            )
            self.assertEqual(stats["sc_expert_clear"], 2.0)
            self.assertEqual(stats["sc_detour_ec"], 1.0)                              # scene 1: blocked, start clear, expert clear
            self.assertAlmostEqual(stats["sc_cross_detour_ec"], 1.0)                 # its policy crossing
            self.assertEqual(stats["sc_anchor_detour_ec"], 1.0)
            self.assertEqual(rd["expert_infeasible"], 1.0)                            # new reason keys accepted
            self.assertEqual(rb["detour_too_long"], 1.0)

    def test_dict_stats_without_preinitialised_keys(self):
        """The trainer's epoch dict predates the new keys: the function must create them itself."""
        T = lambda x, dt=torch.bool: torch.tensor(x, dtype=dt)  # noqa: E731
        base = {k: 0.0 for k in ("sc_total", "sc_blocked", "sc_start_unclear", "sc_goal_unclear", "sc_detour",
                                 "sc_anchor_blocked", "sc_anchor_safe_blocked", "sc_polsafe_blocked",
                                 "sc_rescued_blocked", "sc_anchor_detour", "sc_anchor_safe_detour",
                                 "sc_polsafe_detour", "sc_rescued_detour", "sc_cross_blocked", "sc_cross_open",
                                 "sc_cross_start_unclear", "sc_cross_detour")}
        stats = dict(base)
        rc = {k: 0.0 for k in ("goal_invalid", "ok")}
        rb, rd = dict(rc), dict(rc)
        train_rl2._update_scene_diagnostics(
            stats, rc, rb, rd, blocked=T([True]), start_unclear=T([False]), goal_unclear=T([False]),
            anchor_exists=T([False]), anchor_safe=T([False]), policy_safe_count=T([0], torch.long),
            anchor_inject=T([False]), policy_crossing=torch.tensor([1.0]), anchor_reasons=["detour_too_long"],
            expert_clear=T([True]))
        self.assertEqual(stats["sc_detour_ec"], 1.0)
        self.assertEqual(rc["detour_too_long"], 1.0)


try:
    import shapely  # noqa: F401
except ModuleNotFoundError:
    shapely = None


@unittest.skipUnless(torch is not None and shapely is not None, "PyTorch/shapely unavailable")
class ExactGeometryTests(unittest.TestCase):
    """_exact_geometry_flags: buffered-vs-real-land distinction without any raster."""

    def setUp(self):
        from shapely.geometry import box
        self.land = box(100.0, -50.0, 200.0, 50.0)
        self.radius = 20.0
        self.forbidden = self.land.buffer(self.radius, join_style=2)

    def flags(self, expert, straight=((0, 0), (300, 0))):
        return anchor_diagnostic._exact_geometry_flags(self.land, self.forbidden, expert, straight)

    def test_path_through_land_hits_both(self):
        f = self.flags([(0, 0), (300, 0)])
        self.assertTrue(f["expert_hits_land_exact"] and f["expert_hits_buffered_exact"])
        self.assertTrue(f["straight_hits_land_exact"])
        self.assertEqual(f["expert_min_land_distance_m"], 0.0)

    def test_margin_only_violation(self):
        f = self.flags([(0, 60), (300, 60)])                      # 10 m off the coast, buffer is 20 m
        self.assertTrue(f["expert_hits_buffered_exact"])
        self.assertFalse(f["expert_hits_land_exact"])
        self.assertAlmostEqual(f["expert_min_land_distance_m"], 10.0, places=6)

    def test_far_path_hits_nothing(self):
        f = self.flags([(0, 150), (300, 150)])
        self.assertFalse(f["expert_hits_buffered_exact"] or f["expert_hits_land_exact"])
        self.assertAlmostEqual(f["expert_min_land_distance_m"], 100.0, places=6)

    def test_stationary_expert_and_missing_geometry(self):
        f = self.flags([(0, 0)] * 16)                              # moored ship: a point, not a line
        self.assertFalse(f["expert_hits_buffered_exact"])
        none = anchor_diagnostic._exact_geometry_flags(None, None, [(0, 0), (1, 1)], [(0, 0), (1, 1)])
        self.assertTrue(all(v is None for v in none.values()))
        nan = anchor_diagnostic._exact_geometry_flags(self.land, self.forbidden,
                                                       [(0, 0), (float("nan"), 1)], [(0, 0), (1, 1)])
        self.assertIsNone(nan["expert_hits_land_exact"])

    def test_start_inside_buffer_always_hits(self):
        f = self.flags([(90, 0), (0, 0)])                          # starts 10 m from land, inside the 20 m buffer
        self.assertTrue(f["expert_hits_buffered_exact"])
        self.assertFalse(f["expert_hits_land_exact"])


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class DiagnosticSummaryTests(unittest.TestCase):
    def test_hardened_summary_blocked_breakdown(self):
        base = dict(anchor_exists=False, goal_in_buffered_land_exact=True,
                    start_in_buffered_land_exact=False)
        records = [
            dict(base, hardened_anchor_exists=True, hardened_reason="ok", straight_blocked=True),
            dict(base, anchor_exists=True, hardened_anchor_exists=True, hardened_reason="ok",
                 straight_blocked=False),
            dict(base, hardened_anchor_exists=False, hardened_reason="start_not_clear",
                 straight_blocked=True, start_in_buffered_land_exact=True),
        ]
        out = anchor_diagnostic._hardened_summary(records)
        self.assertEqual(out["all"]["windows"], 3)
        self.assertEqual(out["straight_blocked"]["windows"], 2)
        self.assertAlmostEqual(out["straight_blocked"]["legacy_anchor_exists_fraction"], 0.0)
        self.assertAlmostEqual(out["straight_blocked"]["hardened_anchor_exists_fraction"], 0.5)
        self.assertEqual(out["straight_blocked"]["hardened_reasons"]["start_not_clear"], 1)
        self.assertAlmostEqual(out["start_in_buffered_land_exact_fraction"], 1 / 3)
        # detour = blocked AND start clear: only the first record here
        self.assertEqual(out["detour"]["windows"], 1)
        self.assertAlmostEqual(out["detour"]["hardened_anchor_exists_fraction"], 1.0)
        self.assertAlmostEqual(out["detour_fraction"], 1 / 3)


@unittest.skipUnless(torch is not None, "PyTorch is unavailable")
class SceneDiagnosticTests(unittest.TestCase):
    """_update_scene_diagnostics: blocked = start-in-land + detour; detour is the routing set."""

    def _run(self, module, policy_crossing):
        import collections
        stats = collections.defaultdict(float)
        rc, rb, rd = (collections.defaultdict(float) for _ in range(3))
        T = lambda x, dt=torch.bool: torch.tensor(x, dtype=dt)  # noqa: E731
        module._update_scene_diagnostics(
            stats, rc, rb, rd,
            blocked=T([False, True, True, True]),
            start_unclear=T([False, False, False, True]),       # scene 3 starts inside land
            goal_unclear=T([False, False, True, False]),
            anchor_exists=T([True, True, False, False]),
            anchor_safe=T([True, True, False, False]),
            policy_safe_count=T([4, 0, 0, 0], torch.long),
            anchor_inject=T([False, True, False, False]),
            policy_crossing=policy_crossing,
            anchor_reasons=["ok", "ok", "descent_failed", "start_not_clear"],
        )
        return stats, rc, rb, rd

    def test_detour_split_both_trainers(self):
        pc = torch.tensor([0.0, 1.0, 0.5, 1.0])
        for module in (train_rl2, train_rl_fix):
            s, rc, rb, rd = self._run(module, pc)
            self.assertEqual(s["sc_total"], 4.0)
            self.assertEqual(s["sc_blocked"], 3.0)
            self.assertEqual(s["sc_start_unclear"], 1.0)
            self.assertEqual(s["sc_detour"], 2.0)                    # scenes 1 and 2
            self.assertEqual(s["sc_anchor_detour"], 1.0)             # only scene 1 has an anchor
            self.assertEqual(s["sc_rescued_detour"], 1.0)            # scene 1: injected, no safe policy sample
            self.assertEqual(s["sc_polsafe_detour"], 0.0)
            self.assertAlmostEqual(s["sc_cross_detour"], 1.5)        # 1.0 + 0.5
            self.assertAlmostEqual(s["sc_cross_start_unclear"], 1.0)
            self.assertAlmostEqual(s["sc_cross_blocked"], 2.5)       # detour 1.5 + start-in-land 1.0
            self.assertAlmostEqual(s["sc_cross_open"], 0.0)
            self.assertEqual(dict(rd), {"ok": 1.0, "descent_failed": 1.0})
            self.assertEqual(dict(rb), {"ok": 1.0, "descent_failed": 1.0, "start_not_clear": 1.0})
            self.assertEqual(rc["ok"], 2.0)
            # invariant the summarizer relies on: blocked = start_unclear + detour here
            self.assertEqual(s["sc_blocked"], s["sc_start_unclear"] + s["sc_detour"])

    def test_no_reward_leaves_crossing_untouched(self):
        s, *_ = self._run(train_rl2, None)
        self.assertEqual(s["sc_cross_detour"], 0.0)
        self.assertEqual(s["sc_detour"], 2.0)


if __name__ == "__main__":
    unittest.main()
